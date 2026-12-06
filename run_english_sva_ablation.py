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

Audit additions (2026-12):
  - Per-sample prediction records (sent_id, label, pred, conf) written to
    results/english_sva_pred_seed{seed}_{cond}.json for post-hoc verification.
  - SVADataset/collate now carry sent_id end-to-end.
  - ECE factored into compute_ece() shared by training and audit.
  - --audit_only mode recomputes means/ECE from prediction files and asserts
    that No-SIPAR and Full CAFT were evaluated on identical sent_id sets.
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
        # === AUDIT PATCH: cache sent_id for end-to-end sample-level tracking ===
        self.sent_ids = [s.get('sent_id', f"unknown_{i}") for i, s in enumerate(samples)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ids, mi, sub_dist = self.enc[i]
        return {'input_ids': torch.tensor(ids, dtype=torch.long),
                'mask_idx': torch.tensor(mi, dtype=torch.long),
                'label': torch.tensor(self.samples[i]['label'], dtype=torch.long),
                'i_dist': sub_dist,
                # === AUDIT PATCH ===
                'sent_id': self.sent_ids[i]}


def collate(batch):
    max_l = max(len(b['input_ids']) for b in batch)
    ids = torch.zeros(len(batch), max_l, dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b['input_ids'])] = b['input_ids']
    return {'input_ids': ids,
            'mask_idx': torch.stack([b['mask_idx'] for b in batch]),
            'label': torch.stack([b['label'] for b in batch]),
            'i_dist': [b['i_dist'] for b in batch],
            # === AUDIT PATCH ===
            'sent_id': [b['sent_id'] for b in batch]}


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


# =============================================================================
# AUDIT PATCH: shared ECE implementation (training and audit use the same bins)
# =============================================================================
def compute_ece(confs, correct, n_bins=10):
    """Expected Calibration Error with equal-width bins; empty bins skipped.

    Args:
        confs:  np.ndarray [N] of max softmax probabilities
        correct: np.ndarray [N] of {0,1} correctness flags
    """
    confs = np.asarray(confs, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if confs.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        # match original semantics: [lo, hi) except last bin includes hi
        if i < n_bins - 1:
            m = (confs >= lo) & (confs < hi)
        else:
            m = (confs >= lo) & (confs <= hi)
        if m.sum() == 0:
            continue
        bin_acc = correct[m].mean()
        bin_conf = confs[m].mean()
        ece += m.sum() / n * abs(bin_acc - bin_conf)
    return float(ece)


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
    preds, labels, confs, sent_ids = [], [], [], []
    with torch.no_grad():
        for b in vl:
            ids, mi = b['input_ids'].to(device), b['mask_idx'].to(device)
            _, logits = get_mask_logits(model, ids, mi)
            p = torch.softmax(logits, -1)
            c, pr = p.max(-1)
            preds.append(pr.cpu()); labels.append(b['label']); confs.append(c.cpu())
            # === AUDIT PATCH ===
            sent_ids.extend(b['sent_id'])

    preds = torch.cat(preds); labels = torch.cat(labels); confs = torch.cat(confs)
    acc = (preds == labels).float().mean().item() * 100
    correct = (preds == labels).cpu().numpy().astype(int)
    # === AUDIT PATCH: shared ECE ===
    ece = compute_ece(confs.cpu().numpy(), correct, n_bins=10)

    # === AUDIT PATCH: per-sample records (order preserved; shuffled=False) ===
    per_sample = [
        {'sent_id': sid,
         'label': int(labels[i].item()),
         'pred': int(preds[i].item()),
         'conf': float(confs[i].item())}
        for i, sid in enumerate(sent_ids)
    ]
    return acc, ece, per_sample


# =============================================================================
# AUDIT PATCH: post-hoc verification from prediction files
# =============================================================================
def audit_english_sva(pred_dir="results", seeds=5, out_json=None):
    """Recompute means/ECE from per-sample prediction files and verify that
    No-SIPAR and Full CAFT were evaluated on identical sent_id sets."""
    report = []
    for seed in range(seeds):
        paths = {
            'no_sipar': os.path.join(pred_dir, f"english_sva_pred_seed{seed}_no_sipar.json"),
            'full_caft': os.path.join(pred_dir, f"english_sva_pred_seed{seed}_full_caft.json"),
        }
        if not all(os.path.exists(p) for p in paths.values()):
            report.append({'seed': seed, 'status': 'MISSING_PRED_FILES'})
            continue

        recs = {c: json.load(open(p, encoding='utf-8')) for c, p in paths.items()}
        ids_no = [r['sent_id'] for r in recs['no_sipar']['per_sample']]
        ids_caft = [r['sent_id'] for r in recs['full_caft']['per_sample']]
        same_samples = (ids_no == ids_caft)

        row = {'seed': seed, 'n_te': len(ids_no),
               'same_sent_id_order': same_samples,
               'same_sent_id_set': set(ids_no) == set(ids_caft)}
        for cond in ['no_sipar', 'full_caft']:
            ps = recs[cond]['per_sample']
            correct = np.array([r['pred'] == r['label'] for r in ps], dtype=int)
            confs = np.array([r['conf'] for r in ps], dtype=np.float64)
            row[f'{cond}_acc'] = float(correct.mean() * 100)
            row[f'{cond}_ece'] = compute_ece(confs, correct, n_bins=10)
        report.append(row)

    # aggregate
    valid = [r for r in report if r.get('status') != 'MISSING_PRED_FILES'
             and 'no_sipar_acc' in r]
    agg = {}
    for cond in ['no_sipar', 'full_caft']:
        accs = [r[f'{cond}_acc'] for r in valid]
        eces = [r[f'{cond}_ece'] for r in valid]
        agg[cond] = {
            'acc_mean': float(np.mean(accs)) if accs else None,
            'acc_std': float(np.std(accs)) if accs else None,
            'ece_mean': float(np.mean(eces)) if eces else None,
            'ece_std': float(np.std(eces)) if eces else None,
        }

    out = {'per_seed': report, 'summary': agg,
           'all_same_samples': all(r.get('same_sent_id_order', False) for r in valid) if valid else False}

    print("\n" + "=" * 70)
    print("ENGLISH SVA AUDIT")
    print("=" * 70)
    for r in report:
        if r.get('status') == 'MISSING_PRED_FILES':
            print(f"seed {r['seed']}: MISSING prediction files")
            continue
        print(f"seed {r['seed']}: N_te={r['n_te']} | same_order={r['same_sent_id_order']} "
              f"| same_set={r['same_sent_id_set']} | "
              f"Acc(no_sipar)={r['no_sipar_acc']:.2f} Acc(caft)={r['full_caft_acc']:.2f} | "
              f"ECE(no_sipar)={r['no_sipar_ece']:.4f} ECE(caft)={r['full_caft_ece']:.4f}")
    if agg:
        print("-" * 70)
        for c in ['no_sipar', 'full_caft']:
            s = agg[c]
            print(f"{c:12s} Acc={s['acc_mean']:.2f}±{s['acc_std']:.2f}% "
                  f"ECE={s['ece_mean']:.4f}±{s['ece_std']:.4f}")
        print(f"ALL SAME SAMPLES (order): {out['all_same_samples']}")
    print("=" * 70)

    if out_json:
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"[AUDIT] Saved {out_json}")
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/english_sva.json')
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--k_shot', type=int, default=10)
    p.add_argument('--max_train_d', type=int, default=3)
    p.add_argument('--output', default='results/english_sva_ablation.json')
    # === AUDIT PATCH ===
    p.add_argument('--audit_only', action='store_true',
                   help='Skip training; recompute metrics from prediction files.')
    p.add_argument('--pred_dir', default='results',
                   help='Directory containing english_sva_pred_seed*_{cond}.json')
    p.add_argument('--audit_output', default='results/english_sva_audit.json')
    a = p.parse_args()

    # === AUDIT PATCH: audit-only branch ===
    if a.audit_only:
        audit_english_sva(pred_dir=a.pred_dir, seeds=a.seeds, out_json=a.audit_output)
        raise SystemExit(0)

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

    os.makedirs(a.pred_dir, exist_ok=True)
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
        print(f"  N_te = {len(te)} (extracted {len(ood)}, after sent_id dedup {len(ood_clean)})")

        for cond in ['no_sipar', 'full_caft']:
            # === AUDIT PATCH: train() now returns per-sample records ===
            acc, ece, per_sample = train(cond, tr, te, tok, device,
                                         lam=0.3 if cond == 'full_caft' else 0.0, seed=seed)
            res[cond].append({'seed': seed, 'acc': acc, 'ece': ece})
            print(f"  {cond}: Acc={acc:.2f}% ECE={ece:.4f} N_te={len(per_sample)}")

            # === AUDIT PATCH: dump per-sample predictions ===
            pred_path = os.path.join(a.pred_dir, f"english_sva_pred_seed{seed}_{cond}.json")
            with open(pred_path, 'w', encoding='utf-8') as f:
                json.dump({'cond': cond, 'seed': seed, 'n_te': len(per_sample),
                           'acc': acc, 'ece': ece, 'per_sample': per_sample},
                          f, indent=2, ensure_ascii=False)
            print(f"  [AUDIT] Saved {pred_path}")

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

    # === AUDIT PATCH: auto-run verification after training ===
    audit_english_sva(pred_dir=a.pred_dir, seeds=a.seeds, out_json=a.audit_output)