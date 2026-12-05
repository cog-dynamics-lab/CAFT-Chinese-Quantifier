#!/usr/bin/env python3
"""
Module: run_roberta_reference.py
Description:
    Chinese RoBERTa-wwm-ext reference baseline for CAFT paper (P0-2).
    Standard full fine-tuning under the identical 10-split, K=10 protocol.
    NO SIPAR, NO LLRD, NO soft prior interpolation.

    Uses [MASK] position hidden state for classification (aligned with main
    experiment's slot-prediction mechanism).

Usage:
    python run_roberta_reference.py \
        --train_corpus UD_Chinese-GSDSimp-master/zh_gsdsimp-ud-train.conllu \
        --num_splits 10 --k_shot 10 --num_classes 6 \
        --output results/roberta_reference_10split.json
"""

import os
import json
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from typing import List, Dict, Tuple, Optional

from run_rigorous_aligned_ablationTJ import BulletproofUDProcessor

# Local path to the downloaded chinese-roberta-wwm-ext checkpoint.
# Server cannot reach huggingface.co; all model files live here.
ROBERTA_MODEL_PATH = "/mnt/proj/NLP/chinese-roberta-wwm-ext"


# =============================================================================
# 0. RAW CACHE HELPERS (must match extract_tasks side-channel format)
# =============================================================================

def load_raw_cache(cache_path: str = "raw_texts_cache.json") -> Dict[int, Dict]:
    """Load raw_texts_cache.json, indexed by task_idx."""
    with open(cache_path, 'r', encoding='utf-8') as f:
        cache = json.load(f)
    return {item['task_idx']: item for item in cache}


def split_to_raw_texts(split_tasks: List[Dict], cache_map: Dict[int, Dict]):
    """
    Convert a split's task list (from split_three_way) to (texts, label_strs, metas)
    using the raw_texts_cache side channel.
    """
    texts, labels, metas = [], [], []
    for task in split_tasks:
        raw = cache_map[task['task_idx']]
        tokens = list(raw['tokens'])
        tokens[raw['mask_idx']] = "[MASK]"
        texts.append("".join(tokens))          # Chinese: no space
        labels.append(raw['quantifier'])
        metas.append({
            'task_idx': task['task_idx'],
            'mask_idx': raw['mask_idx'],
            'quantifier': raw['quantifier'],
            'linear_dist': raw['linear_dist'],
            'sent_id': raw['sent_id'],
        })
    return texts, labels, metas


def build_label_map_from_processor(processor: BulletproofUDProcessor) -> Dict[str, int]:
    """Must be called AFTER split_three_way (which sets quantifier_to_id)."""
    return dict(processor.quantifier_to_id)


# =============================================================================
# 1. DATASET
# =============================================================================

class RoBERTaClassifierDataset(Dataset):
    """Dataset that encodes texts with [MASK] and returns (input_ids, attention_mask, mask_idx, label)."""

    def __init__(self, texts: List[str], labels: List[int], tokenizer: BertTokenizer, max_len: int = 128):
        self.encodings = []
        self.labels = labels
        self.mask_token_id = tokenizer.mask_token_id  # 103 for Chinese BERT

        for text in texts:
            enc = tokenizer(
                text,
                max_length=max_len,
                padding='max_length',
                truncation=True,
                return_tensors='pt',
            )
            input_ids = enc['input_ids'].squeeze(0)
            attention_mask = enc['attention_mask'].squeeze(0)

            mask_positions = (input_ids == self.mask_token_id).nonzero(as_tuple=True)[0]
            if len(mask_positions) == 0:
                raise ValueError(f"[MASK] not found in tokenized text: {text[:80]}...")
            mask_idx = mask_positions[0].item()

            assert input_ids[mask_idx].item() == self.mask_token_id, \
                f"mask_idx {mask_idx} does not point to [MASK] (id={self.mask_token_id})"

            self.encodings.append({
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'mask_idx': mask_idx,
            })

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.encodings[idx]
        return {
            'input_ids': enc['input_ids'],
            'attention_mask': enc['attention_mask'],
            'mask_idx': torch.tensor(enc['mask_idx'], dtype=torch.long),
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
        }


# =============================================================================
# 2. MODEL
# =============================================================================

class RoBERTaSlotClassifier(nn.Module):
    """BertModel encoder + linear head on [MASK] position."""

    def __init__(self, model_name: str = ROBERTA_MODEL_PATH, num_classes: int = 6):
        super().__init__()
        self.encoder = BertModel.from_pretrained(model_name)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask, mask_indices):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state  # [B, seq_len, 768]
        batch_size = input_ids.size(0)
        batch_indices = torch.arange(batch_size, device=input_ids.device)
        mask_hidden = last_hidden[batch_indices, mask_indices]  # [B, 768]
        return self.classifier(mask_hidden)


# =============================================================================
# 3. TEMPERATURE SCALING & EVALUATION
# =============================================================================

def fit_temperature_on_val(model, val_loader, device):
    """Grid search for optimal temperature T* on validation set."""
    model.eval()
    all_logits, all_labels = [], []

    with torch.no_grad():
        for batch in val_loader:
            logits = model(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device),
                batch['mask_idx'].to(device),
            )
            all_logits.append(logits.cpu())
            all_labels.append(batch['label'].cpu())

    all_logits = torch.cat(all_logits, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    best_T, best_ece = 1.0, float('inf')
    for T in np.arange(0.5, 3.05, 0.05):
        probs = torch.softmax(all_logits / T, dim=-1)
        confidences = probs.max(dim=-1)[0]
        preds = probs.argmax(dim=-1)

        bins = np.linspace(0, 1, 11)
        ece = 0.0
        for i in range(10):
            lo, hi = bins[i], bins[i+1]
            mask = (confidences >= lo) & (confidences < hi)
            if mask.sum() == 0:
                continue
            bin_acc = (preds[mask] == all_labels[mask]).float().mean().item()
            bin_conf = confidences[mask].mean().item()
            ece += mask.sum().item() / len(all_labels) * abs(bin_acc - bin_conf)

        if ece < best_ece:
            best_ece = ece
            best_T = T

    return best_T, best_ece


def evaluate(model, loader, device, temperature=1.0):
    """Returns (accuracy, ece)."""
    model.eval()
    all_preds, all_labels, all_confs = [], [], []

    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device),
                batch['mask_idx'].to(device),
            )
            probs = torch.softmax(logits / temperature, dim=-1)
            confs, preds = probs.max(dim=-1)
            all_preds.append(preds.cpu())
            all_labels.append(batch['label'].cpu())
            all_confs.append(confs.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_confs = torch.cat(all_confs)

    acc = (all_preds == all_labels).float().mean().item() * 100

    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i+1]
        mask = (all_confs >= lo) & (all_confs < hi)
        if mask.sum() == 0:
            continue
        bin_acc = (all_preds[mask] == all_labels[mask]).float().mean().item()
        bin_conf = all_confs[mask].mean().item()
        ece += mask.sum().item() / len(all_labels) * abs(bin_acc - bin_conf)

    return acc, ece


# =============================================================================
# 4. SINGLE SPLIT TRAINING (CORRECTED SIGNATURE)
# =============================================================================

def train_single_split(
    train_t: List[Dict],
    val_t: List[Dict],
    test_t: List[Dict],
    cache_map: Dict[int, Dict],
    label_map: Dict[str, int],
    split_seed: int,
    device: torch.device,
    num_classes: int = 6,
    lr: float = 2e-5,
    epochs: int = 12,
    batch_size: int = 8,
    max_len: int = 128,
):
    """Train and evaluate RoBERTa reference for one split."""
    random.seed(split_seed)
    np.random.seed(split_seed)
    torch.manual_seed(split_seed)

    # Convert task lists -> raw texts via cache
    train_texts, train_labels_str, _ = split_to_raw_texts(train_t, cache_map)
    val_texts, val_labels_str, _ = split_to_raw_texts(val_t, cache_map)
    test_texts, test_labels_str, _ = split_to_raw_texts(test_t, cache_map)

    train_labels = [label_map[q] for q in train_labels_str]
    val_labels = [label_map[q] for q in val_labels_str]
    test_labels = [label_map[q] for q in test_labels_str]

    tokenizer = BertTokenizer.from_pretrained(ROBERTA_MODEL_PATH)

    train_ds = RoBERTaClassifierDataset(train_texts, train_labels, tokenizer, max_len)
    val_ds = RoBERTaClassifierDataset(val_texts, val_labels, tokenizer, max_len)
    test_ds = RoBERTaClassifierDataset(test_texts, test_labels, tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    model = RoBERTaSlotClassifier(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                batch['input_ids'].to(device),
                batch['attention_mask'].to(device),
                batch['mask_idx'].to(device),
            )
            loss = criterion(logits, batch['label'].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

    T_star, _ = fit_temperature_on_val(model, val_loader, device)
    test_acc, test_ece = evaluate(model, test_loader, device, temperature=T_star)

    return {
        'split_seed': split_seed,
        'test_acc': test_acc,
        'test_ece': test_ece,
        'T_star': T_star,
        'n_train': len(train_texts),
        'n_val': len(val_texts),
        'n_test': len(test_texts),
    }


# =============================================================================
# 5. MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_corpus", type=str,
                        default="UD_Chinese-GSDSimp-master/zh_gsdsimp-ud-train.conllu")
    parser.add_argument("--num_splits", type=int, default=10)
    parser.add_argument("--k_shot", type=int, default=10)
    parser.add_argument("--num_classes", type=int, default=6)
    parser.add_argument("--output", type=str, default="results/roberta_reference_10split.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # CORRECTED: no-arg constructor, then extract_tasks
    processor = BulletproofUDProcessor()
    all_tasks = processor.extract_tasks(args.train_corpus)
    if not all_tasks:
        print("[ERROR] No tasks extracted.")
        return
    print(f"[INFO] Total tasks: {len(all_tasks)}")

    cache_map = load_raw_cache()
    print(f"[INFO] Loaded raw cache: {len(cache_map)} entries")

    all_results = []
    for split_idx in range(args.num_splits):
        split_seed = 42 + split_idx
        print(f"\n{'='*60}")
        print(f"Split {split_idx + 1}/{args.num_splits} (seed={split_seed})")
        print(f"{'='*60}")

        # CORRECTED: split_three_way receives all_tasks, no seed arg
        # Seed is controlled by random.seed(...) inside train_single_split
        random.seed(split_seed)
        np.random.seed(split_seed)
        torch.manual_seed(split_seed)

        train_t, val_t, test_t, num_classes = processor.split_three_way(
            all_tasks, top_k=args.num_classes, k_shot=args.k_shot,
            k_calib=args.k_shot, max_train_linear_dist=2,
        )
        label_map = build_label_map_from_processor(processor)
        print(f"  train={len(train_t)} val={len(val_t)} test={len(test_t)} "
              f"classes={num_classes} label_map={label_map}")

        result = train_single_split(
            train_t=train_t, val_t=val_t, test_t=test_t,
            cache_map=cache_map, label_map=label_map,
            split_seed=split_seed, device=device,
            num_classes=num_classes,
        )
        all_results.append(result)
        print(f"  Acc: {result['test_acc']:.2f}% | ECE: {result['test_ece']:.4f} | "
              f"T*={result['T_star']:.2f}")

    accs = [r['test_acc'] for r in all_results]
    eces = [r['test_ece'] for r in all_results]

    summary = {
        'model': 'chinese-roberta-wwm-ext (Standard FT, [MASK] head)',
        'protocol': f'{args.num_splits}-split, K={args.k_shot}',
        'acc_mean': float(np.mean(accs)),
        'acc_std': float(np.std(accs)),
        'ece_mean': float(np.mean(eces)),
        'ece_std': float(np.std(eces)),
        'per_split': all_results,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("FINAL: chinese-roberta-wwm-ext Reference")
    print(f"{'='*60}")
    print(f"OOD Acc: {summary['acc_mean']:.2f} ± {summary['acc_std']:.2f}%")
    print(f"ECE:     {summary['ece_mean']:.4f} ± {summary['ece_std']:.4f}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()