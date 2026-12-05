#!/usr/bin/env python3
"""English SVA diagnostic: No-SIPAR vs Full CAFT (SIPAR-only, compact backbone).

Fixes (cumulative):
  - Subword-level i_dist alignment
  - Offline EngMorphTokenizer (##s/##es/##ed/##ing as independent tokens)
  - Training pool relaxed to d<=max_train_d so SIPAR has non-empty i_dist
  - len(valid)==1 handled via [UNK] replacement
  - len(valid)>=2 uses cyclic shift (guaranteed non-identity permutation)
  - Sentence-level leakage prevention via sent_id filtering
  - [MASK]-position hidden state extraction
  - Class-balance printout in tr_pool
"""
import json, random, argparse, os
from collections import Counter
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from meta_pretrain_no_noise import NeuralTransformerStudent


class EngMorphTokenizer:
    def __init__(self):
        self.word2id = {'[PAD]': 0, '[UNK]': 1, '[MASK]': 2,
                        '##s': 3, '##es': 4, '##ed': 5, '##ing': 6}
        self.pad_id, self.unk_id, self.mask_id = 0, 1, 2

    def tokenize_word(self, w):
        if w == '[MASK]':
            return ['[MASK]']
        wl = w.lower()
        if len(wl) > 3 and wl.endswith('es') and wl not in ('does', 'goes', 'yes'):
            return [wl[:-2], '##es']
        if len(wl) > 2 and wl.endswith('s') and not wl.endswith('ss') \
                and wl not in ('is', 'was', 'has', 'this', 'his', 'as', 'us'):
            return [wl[:-1], '##s']
        if len(wl) > 4 and wl.endswith('ing'):
            return [wl[:-3], '##ing']
        if len(wl) > 3 and wl.endswith('ed'):
            return [wl[:-2], '##ed']
        return [wl]

    def build(self, samples, min_freq=1):
        c = Counter()
        for s in samples:
            for w in s['masked_sentence'].split():
                c.update(self.tokenize_word(w))
        for tok, f in c.items():
            if f >= min_freq and tok not in self.word2id:
                self.word2id[tok] = len(self.word2id)

    def encode_with_align(self, masked_sentence, word_i_dist, max_len=64):
        words = masked_sentence.split()
        ids, sub_i_dist = [], []
        mask_idx = 0
        dist_set = set(word_i_dist)
        for w_idx, w in enumerate(words):
            for st in self.tokenize_word(w):
                if len(ids) >= max_len:
                    break
                cur = len(ids)
                if st == '[MASK]':
                    mask_idx = cur
                if w_idx in dist_set:
                    sub_i_dist.append(cur)
                ids.append(self.word2id.get(st, self.unk_id))
        return ids, mask_idx, sub_i_dist

    def __len__(self):
        return len(self.word2id)


class SVADataset(Dataset):
    def __init__(self, samples, tokenizer, max_len=64):
        self.samples = samples
        self.enc = [tokenizer.encode_with_align(s['masked_sentence'], s['i_dist'], max_len)
                    for s in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ids, mi, sub_dist = self.enc[i]
        return {'input_ids': torch.tensor(ids, dtype=torch.long),
                'mask_idx': torch.tensor(mi, dtype=torch.long),
                'label': torch.tensor(self.samples[i]['label'], dtype=torch.long),
                'i_dist': sub_dist}


def collate(batch):
    max_l = max(len(b['input_ids']) for b in batch)
    ids = torch.zeros(len(batch), max_l, dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b['input_ids'])] = b['input_ids']
    return {'input_ids': ids,
            'mask_idx': torch.stack([b['mask_idx'] for b in batch]),
            'label': torch.stack([b['label'] for b in batch]),
            'i_dist': [b['i_dist'] for b in batch]}


def get_mask_logits(model, ids, mask_idx):
    e = model.emb_norm(model.pos_encoder(model.embedding(ids) * (model.d_model ** 0.5)))
    out = model.transformer(e)
    bi = torch.arange(ids.size(0), device=ids.device)
    return out, model.fc(out[bi, mask_idx])


def sipar_loss(model, ids, mask_idx, i_dist_list, out_clean):
    B, L = ids.shape
    device = ids.device
    pert = ids.clone()
    has_pert = False
    for b in range(B):
        valid = [i for i in i_dist_list[b]
                 if i < L and ids[b, i] != 0 and i != mask_idx[b].item()]
        if len(valid) == 0:
            continue
        has_pert = True
        if len(valid) == 1:
            # Single modifier: replace with [UNK] to test invariance to its removal
            pert[b, valid[0]] = 1
        else:
            # Multiple modifiers: cyclic shift guarantees a non-identity permutation
            shift = random.randint(1, len(valid) - 1)
            for i, pos in enumerate(valid):
                pert[b, pos] = ids[b, valid[(i + shift) % len(valid)]]
    if not has_pert:
        return torch.tensor(0.0, device=device)

    e_p = model.emb_norm(model.pos_encoder(model.embedding(pert) * (model.d_model ** 0.5)))
    out_p = model.transformer(e_p)
    bi = torch.arange(B, device=device)
    zc = F.normalize(out_clean[bi, mask_idx], dim=-1)
    zp = F.normalize(out_p[bi, mask_idx], dim=-1)
    return (1.0 - (zc * zp).sum(-1)).mean()


def train(cond, tr, te, tok, device, epochs=50, bs=8, lr=1e-3, lam=0.3, seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tl = DataLoader(SVADataset(tr, tok), bs, shuffle=True, collate_fn=collate)
    vl = DataLoader(SVADataset(te, tok), 16, shuffle=False, collate_fn=collate)
    model = NeuralTransformerStudent(len(tok), 2, d_model=128, nhead=4, num_layers=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    ce = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for b in tl:
            ids, mi, y = b['input_ids'].to(device), b['mask_idx'].to(device), b['label'].to(device)
            opt.zero_grad()
            out_c, logits = get_mask_logits(model, ids, mi)
            loss = ce(logits, y)
            if cond == 'full_caft' and lam > 0:
                loss = loss + lam * sipar_loss(model, ids, mi, b['i_dist'], out_c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    preds, labels, confs = [], [], []
    with torch.no_grad():
        for b in vl:
            ids, mi = b['input_ids'].to(device), b['mask_idx'].to(device)
            _, logits = get_mask_logits(model, ids, mi)
            p = torch.softmax(logits, -1)
            c, pr = p.max(-1)
            preds.append(pr.cpu()); labels.append(b['label']); confs.append(c.cpu())

    preds, labels, confs = torch.cat(preds), torch.cat(labels), torch.cat(confs)
    acc = (preds == labels).float().mean().item() * 100
    ece = 0.0
    bins = np.linspace(0, 1, 11)
    for i in range(10):
        m = (confs >= bins[i]) & (confs < bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.sum().item() / len(labels) * abs(
            (preds[m] == labels[m]).float().mean().item() - confs[m].mean().item())
    return acc, ece


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/english_sva.json')
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--k_shot', type=int, default=10)
    p.add_argument('--max_train_d', type=int, default=3)
    p.add_argument('--output', default='results/english_sva_ablation.json')
    a = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = json.load(open(a.data, encoding='utf-8'))

    tr_pool = [s for s in data
               if 1 <= s['d'] <= a.max_train_d and not s['has_attractor']
               and len(s['i_dist']) >= 1]
    if len(tr_pool) < 40:
        print(f"[WARN] only {len(tr_pool)} training samples at d<={a.max_train_d}; "
              f"falling back to d<=4")
        tr_pool = [s for s in data
                   if 1 <= s['d'] <= 4 and not s['has_attractor']
                   and len(s['i_dist']) >= 1]

    ood = [s for s in data if s['has_attractor']]
    if len(ood) < 50:
        print(f"[WARN] only {len(ood)} attractors, fallback to d>2")
        ood = [s for s in data if s['d'] > 2]

    # Class-balance printout (Gemini guardrail)
    n0 = sum(1 for s in tr_pool if s['label'] == 0)
    n1 = sum(1 for s in tr_pool if s['label'] == 1)
    print(f"train_pool (d<={a.max_train_d}, i_dist>=1) = {len(tr_pool)} "
          f"[Sing(0)={n0}, Plur(1)={n1}] | ood_pool = {len(ood)}")
    if min(n0, n1) < a.k_shot:
        print(f"[WARN] minority class has only {min(n0, n1)} samples < k_shot={a.k_shot}. "
              f"Class imbalance may bias training; consider reducing k_shot or "
              f"increasing max_train_d.")

    tok = EngMorphTokenizer()
    tok.build(data)
    print(f"Vocab size (morphological): {len(tok)}")

    res = {'no_sipar': [], 'full_caft': []}
    for seed in range(a.seeds):
        print(f"--- seed {seed+1}/{a.seeds} ---")
        rng = random.Random(seed)
        by = {0: [], 1: []}
        for s in tr_pool:
            by[s['label']].append(s)
        tr = []
        for lab in [0, 1]:
            pool = by[lab]
            tr.extend(rng.sample(pool, min(a.k_shot, len(pool))))

        tr_sids = {s['sent_id'] for s in tr}
        ood_clean = [s for s in ood if s['sent_id'] not in tr_sids]
        rng.shuffle(ood_clean)
        te = ood_clean[:min(400, len(ood_clean))]

        for cond in ['no_sipar', 'full_caft']:
            acc, ece = train(cond, tr, te, tok, device,
                             lam=0.3 if cond == 'full_caft' else 0.0, seed=seed)
            res[cond].append({'seed': seed, 'acc': acc, 'ece': ece})
            print(f"  {cond}: Acc={acc:.2f}% ECE={ece:.4f}")

    summ = {}
    for cond in ['no_sipar', 'full_caft']:
        accs = [r['acc'] for r in res[cond]]
        eces = [r['ece'] for r in res[cond]]
        summ[cond] = {
            'acc_mean': float(np.mean(accs)), 'acc_std': float(np.std(accs)),
            'ece_mean': float(np.mean(eces)), 'ece_std': float(np.std(eces)),
        }
    print(f"\n{'='*50}")
    for c in ['no_sipar', 'full_caft']:
        s = summ[c]
        print(f"{c:12s} Acc={s['acc_mean']:.2f}±{s['acc_std']:.2f}% "
              f"ECE={s['ece_mean']:.4f}±{s['ece_std']:.4f}")
    os.makedirs(os.path.dirname(a.output) or '.', exist_ok=True)
    json.dump({'summary': summ, 'per_seed': res},
              open(a.output, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"Saved {a.output}")