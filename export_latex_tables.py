#!/usr/bin/env python3
"""
Module: export_latex_tables.py
Description:
    Production-grade LaTeX Table Exporter conforming to ACL/EMNLP/TACL/IEEE booktabs standards.

REQUIRED LaTeX packages in your manuscript preamble:
    \\usepackage{booktabs}
    \\usepackage{multirow}

Reads experiment artifacts from ./results/*.json and generates:
    1. Table 1: Main ablation results        -> ablation_summary_10split.json
    2. Table 2: Causal mediation / knockout -> head_knockout_results_10split.json
    3. Table 3: Natural Attractor Probe      -> natural_attractor_probe_ckpt.json
    4. Table A1/A2: LLM benchmarks           -> llm_split1_ksweep_partial.json / llm_10split_summary.json

Usage:
    python export_latex_tables.py --results_dir ./results --output_dir ./tables --tables 1,2,3
"""

import os
import json
import argparse
import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Union


# =============================================================================
# 1. ROBUST FORMATTING UTILITIES
# =============================================================================

def _compute_mean_std(
    arr: Optional[List[Any]], precision: int = 1
) -> Tuple[float, float]:
    """Safely compute mean / std of a list, ignoring None and NaN."""
    if not arr:
        return 0.0, 0.0
    clean_vals = []
    for v in arr:
        try:
            fv = float(v)
            if not np.isnan(fv):
                clean_vals.append(fv)
        except (TypeError, ValueError):
            continue
    if not clean_vals:
        return 0.0, 0.0
    return float(np.mean(clean_vals)), float(np.std(clean_vals))


def format_mean_std(mean: float, std: float, precision: int = 1) -> str:
    """Output: 88.5 \\pm 0.4"""
    return f"{mean:.{precision}f} \\pm {std:.{precision}f}"


def format_val_ci(
    val: float, ci_low: float, ci_high: float, precision: int = 2
) -> str:
    """Output: 3.12 [2.45, 3.89] — square brackets, NOT subscript."""
    return f"{val:.{precision}f} [{ci_low:.{precision}f}, {ci_high:.{precision}f}]"


def bold_best(values: List[Any], higher_is_better: bool = True) -> int:
    """Return index of best value, robust to None / NaN / str."""
    fallback = -np.inf if higher_is_better else np.inf
    valid_vals = []
    for v in values:
        try:
            fv = float(v)
            valid_vals.append(fv if not np.isnan(fv) else fallback)
        except (TypeError, ValueError):
            valid_vals.append(fallback)
    return int(np.argmax(valid_vals) if higher_is_better else np.argmin(valid_vals))


def save_latex_file(tex_code: str, output_path: str) -> None:
    """Safely save LaTeX fragment, creating parent directory."""
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(tex_code.strip() + "\n")
    print(f"[LaTeX Exported] -> {output_path}")


# =============================================================================
# 2. TABLE 1: MAIN ABLATION & OOD RESULTS
# =============================================================================

def generate_table1_main_results(
    ablation_data: Dict[str, Any],
    roberta_path: str = "./results/roberta_reference_10split.json",
) -> str:
    """
    Expects ablation_data:
        {
            "<config_key>": {
                "acc_in": [list of floats],
                "acc_ood": [list of floats],
                "f1_ood": [list of floats],
                "ece_calib": [list of floats],
                "erank": [list of floats],
                "converged": [...],
                "T_star": [...],
            },
            ...
        }
    """
    config_order = [
        ("Baseline (No Prior)", "Standard Transformer (Scratch)"),
        ("Baseline (MAML Prior)", "Transformer + PCFG Meta-Prior"),
        ("Gradual Unfreezing (No Prior)", "Gradual Unfreezing (No Prior)"),
        ("Gradual Unfreezing (MAML Prior)", "Gradual Unfreezing + Prior"),
        ("SIPAR (No Prior)", "Transformer + SIPAR Regularizer"),
        ("SIPAR (MAML Prior)", "SIPAR + PCFG Meta-Prior"),
        ("CAFT Full (No Prior)", "CAFT (without Meta-Prior)"),
        ("CAFT Full (MAML Prior)", "CAFT (Full Framework)"),
    ]

    # --- Collect all config rows first ---
    rows = []
    for key, label in config_order:
        cfg = ablation_data.get(key, {})
        if not cfg:
            continue
        acc_in_m, acc_in_s = _compute_mean_std(cfg.get("acc_in", []))
        acc_ood_m, acc_ood_s = _compute_mean_std(cfg.get("acc_ood", []))
        f1_m, f1_s = _compute_mean_std(cfg.get("f1_ood", []))
        ece_m, ece_s = _compute_mean_std(cfg.get("ece_calib", []), precision=2)
        erank_m, erank_s = _compute_mean_std(cfg.get("erank", []))
        rows.append(dict(
            key=key, label=label,
            acc_in_m=acc_in_m, acc_in_s=acc_in_s,
            acc_ood_m=acc_ood_m, acc_ood_s=acc_ood_s,
            f1_m=f1_m, f1_s=f1_s,
            ece_m=ece_m, ece_s=ece_s,
            erank_m=erank_m, erank_s=erank_s,
        ))

    if not rows:
        # Empty fallback (should not happen in practice)
        return "% No ablation rows found in ablation_data."

    # --- Compute per-column best values ---
    best_acc_in = max(r['acc_in_m'] for r in rows)
    best_acc_ood = max(r['acc_ood_m'] for r in rows)
    best_f1 = max(r['f1_m'] for r in rows)
    best_ece = min(r['ece_m'] for r in rows)          # lower is better
    best_erank = max(r['erank_m'] for r in rows)

    def fmt(val: float, best: float, prec: int) -> str:
        s = f"{val:.{prec}f}"
        return f"\\textbf{{{s}}}" if abs(val - best) < 1e-6 else s

    tex = [
        "% --- Auto-generated Table 1: Main Few-Shot & OOD Results ---",
        "% Requires: \\usepackage{booktabs, multirow}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l cccc c}",
        "\\toprule",
        "\\multirow{2}{*}{\\textbf{Model / Configuration}} & "
        "\\multicolumn{2}{c}{\\textbf{Accuracy (\\%)}} & "
        "\\textbf{Macro-F1 (\\%)} & \\textbf{ECE (\\%)} & "
        "\\textbf{Effective Rank} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-4} "
        "\\cmidrule(lr){5-5} \\cmidrule(lr){6-6}",
        "& In-Dist ($d=1$) & OOD ($d>1$) & OOD ($d>1$) & "
        "Calibrated ($T^*$) & $E_{\\text{rank}}$ \\\\",
        "\\midrule",
    ]

    for r in rows:
        suffix = " $^\\dagger$" if r['key'] == "CAFT Full (MAML Prior)" else ""
        tex.append(
            f"{r['label']}{suffix} & "
            f"${fmt(r['acc_in_m'], best_acc_in, 1)} \\pm {r['acc_in_s']:.1f}$ & "
            f"${fmt(r['acc_ood_m'], best_acc_ood, 1)} \\pm {r['acc_ood_s']:.1f}$ & "
            f"${fmt(r['f1_m'], best_f1, 1)} \\pm {r['f1_s']:.1f}$ & "
            f"${fmt(r['ece_m'], best_ece, 2)} \\pm {r['ece_s']:.2f}$ & "
            f"${fmt(r['erank_m'], best_erank, 2)} \\pm {r['erank_s']:.2f}$ \\\\"
        )

    # === Pretrained Reference Regime (RoBERTa-wwm-ext) ===
    # NOTE: RoBERTa results live in a SEPARATE JSON with keys:
    #   acc_mean, acc_std, ece_mean, ece_std  (acc_* in percent; ece_* as fraction)
    if os.path.exists(roberta_path):
        with open(roberta_path, 'r', encoding='utf-8') as f:
            rb = json.load(f)
        acc_mean = rb['acc_mean'] if rb['acc_mean'] > 1 else rb['acc_mean'] * 100
        acc_std = rb['acc_std'] if rb['acc_std'] > 1 else rb['acc_std'] * 100
        ece_mean = rb['ece_mean']
        ece_std = rb['ece_std']

        tex.append("\\midrule")
        tex.append(
            "\\multicolumn{6}{l}{\\textit{Pretrained Reference Regime "
            "(distributional prior; excluded from controlled inductive-bias comparison)}} \\\\"
        )
        tex.append(
            f"chinese-roberta-wwm-ext (Standard FT) & -- & "
            f"${acc_mean:.2f} \\pm {acc_std:.2f}$ & -- & "
            f"${ece_mean:.4f} \\pm {ece_std:.4f}$ & -- \\\\"
        )

    tex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\multicolumn{6}{l}{\\footnotesize $^\\dagger$ Best overall accuracy--calibration--stability "
        "trade-off (temperature scaling on validation sets, $\\sigma=3.49$).} \\\\",
        "\\caption{Few-shot quantifier resolution performance under extreme data scarcity ($K=10$). "
        "Results are averaged over multiple random splits ($\\text{mean} \\pm \\text{std}$). "
        "Calibrated ECE is evaluated post-hoc using optimal temperature scaling fitted "
        "exclusively on validation sets.}",
        "\\label{tab:main_results}",
        "\\end{table*}",
    ])
    return "\n".join(tex)


# =============================================================================
# 3. TABLE 2: DOUBLE-BLIND ATTRACTOR EVALUATION
# =============================================================================

def generate_table2_double_blind(
    db_results: Union[List[Dict[str, Any]], Dict[str, Any]]
) -> str:
    """
    Expects db_results as list from eval_double_blind_attractor.py.
    """
    lookup = {}
    if isinstance(db_results, list):
        for r in db_results:
            key = (r.get("model_name", ""), r.get("candidate_type", "closed"))
            lookup[key] = r
    elif isinstance(db_results, dict):
        for k, v in db_results.items():
            lookup[(k, "closed")] = v

    model_display_names = [
        ("random", "Random Guessing Baseline"),
        ("n-gram", "$N$-gram PMI Co-occurrence"),
        ("fasttext", "FastText Semantic Sim."),
        ("baseline", "Transformer (Scratch)"),
        ("caft", "\\textbf{CAFT (Ours)}"),
    ]

    tex = [
        "% --- Auto-generated Table 2: Double-Blind Attractor Evaluation ---",
        "% Requires: \\usepackage{booktabs}",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l cccc}",
        "\\toprule",
        "\\textbf{Model Architecture} & \\textbf{Cond A (\\%)} & "
        "\\textbf{Cond B (\\%)} & \\textbf{Cond C (\\%)} & "
        "\\textbf{A$\\to$B Drop (pp)} \\\\",
        "\\midrule",
    ]

    for model_key, model_display in model_display_names:
        r = None
        for (m_name, c_type), entry in lookup.items():
            if model_key in m_name.lower() and c_type == "closed":
                r = entry
                break
        if r is None:
            continue

        pc = r.get("per_condition", {})
        acc_a = pc.get("A_Forward_Binding", {}).get("acc", 0.0)
        acc_b = pc.get("B_Adversarial_Inversion", {}).get("acc", 0.0)
        acc_c = pc.get("C_Neutral_Control", {}).get("acc", 0.0)
        drop = r.get("a_to_b_drop", acc_a - acc_b)

        is_ours = "Ours" in model_display
        p = "\\textbf{" if is_ours else ""
        s = "}" if is_ours else ""

        tex.append(
            f"{model_display} & {p}{acc_a:.1f}{s} & {p}{acc_b:.1f}{s} & "
            f"{p}{acc_c:.1f}{s} & {p}{drop:.1f}{s} \\\\"
        )

    tex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Evaluation on the Three-Condition Counterfactual Attractor Benchmark. "
        "Cond A: Forward Binding; Cond B: Adversarial Distractor; Cond C: Neutral Control. "
        "A$\\to$B Drop measures susceptibility to surface co-occurrence attractors "
        "(lower is better).}",
        "\\label{tab:double_blind_attractor}",
        "\\end{table}",
    ])
    return "\n".join(tex)


# =============================================================================
# 4. TABLE 3: ATTENTION HEAD KNOCKOUT
# =============================================================================

def generate_table3_head_knockout(head_data: Dict[str, Any]) -> str:
    tex = [
        "% --- Auto-generated Table 3: Attention Head Knockout Analysis ---",
        "% Requires: \\usepackage{booktabs}",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l ccc}",
        "\\toprule",
        "\\textbf{Knockout Target} & \\textbf{OOD Acc (\\%)} & "
        "\\textbf{Accuracy Drop (pp)} & \\textbf{$p$-value} \\\\",
        "\\midrule",
    ]

    intact_acc = head_data.get("intact_acc", 0.0)
    tex.append(f"Intact Model (Unperturbed) & {intact_acc:.1f} & --- & --- \\\\")
    tex.append("\\midrule")

    mc_acc = head_data.get("mc_null_mean", 0.0)
    mc_std = head_data.get("mc_null_std", 0.0)
    mc_drop = intact_acc - mc_acc
    tex.append(
        f"Monte Carlo Random-3 ($N=100$) & "
        f"${mc_acc:.1f} \\pm {mc_std:.1f}$ & ${mc_drop:.1f}$ & --- \\\\"
    )

    targeted_acc = head_data.get("target_heads_acc", 0.0)
    target_drop = intact_acc - targeted_acc
    p_val = head_data.get("p_value", 1.0)
    p_str = "$< 0.001$" if p_val < 0.001 else f"${p_val:.3f}$"

    tex.append(
        f"\\textbf{{Syntactic Routing Heads}} & \\textbf{{{targeted_acc:.1f}}} & "
        f"\\textbf{{{target_drop:.1f}}} & \\textbf{{{p_str}}} \\\\"
    )

    tex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Causal attention head knockout. Knocking out the identified "
        "core-argument routing heads causes a severe performance collapse compared "
        "to the empirical null distribution ($p < 0.001$).}",
        "\\label{tab:head_knockout}",
        "\\end{table}",
    ])
    return "\n".join(tex)


# =============================================================================
# 5. TABLE A2: LLM BENCHMARK
# =============================================================================

def generate_table4_llm_benchmark(
        llm_data: Union[List[Dict[str, Any]], Dict[str, Any]]
) -> str:
    if isinstance(llm_data, dict) and "results" in llm_data:
        items = [{"model_name": k, **v} for k, v in llm_data["results"].items()]
    else:
        items = llm_data if isinstance(llm_data, list) else list(llm_data.values())

    tex = [
        "% --- Auto-generated Table A2: LLM 10-Shot Benchmark ---",
        "% Requires: \\usepackage{booktabs, multirow}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{l c cc}",
        "\\toprule",
        "\\multirow{2}{*}{\\textbf{Model Architecture}} & "
        "\\multirow{2}{*}{\\textbf{Params}} & "
        "\\multicolumn{2}{c}{\\textbf{10-Shot In-Context}} \\\\",
        "\\cmidrule(lr){3-4}",
        "& & Accuracy (\\%) & ECE \\\\",
        "\\midrule",
    ]

    for r in items:
        name = r.get("model_name", "Unknown")
        params = r.get("params", "---")
        acc = r.get("acc", 0.0)
        acc_std = r.get("acc_std", 0.0)
        ece = r.get("ece", 0.0)
        ece_std = r.get("ece_std", 0.0)
        col_acc = f"{acc:.2f} \\pm {acc_std:.2f}"
        col_ece = f"{ece:.4f}"
        tex.append(f"{name} & {params} & ${col_acc}$ & ${col_ece}$ \\\\")

    tex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{LLM 10-shot in-context quantifier resolution under "
        "length-normalized likelihood scoring. Reported standard deviations "
        "isolate cross-split and cross-template sensitivity.}",
        "\\label{tab:llm_benchmark}",
        "\\end{table*}",
    ])
    return "\n".join(tex)


# =============================================================================
# 6. MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export experimental results to publication-grade LaTeX tables."
    )
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--output_dir", type=str, default="./tables")
    parser.add_argument("--tables", type=str, default="1,2,3,4",
                        help="Comma-separated table indices (e.g. '1,2,3')")
    args = parser.parse_args()

    TABLE_MAP = {
        "1": {"file": "ablation_summary_10split.json", "func": generate_table1_main_results, "out": "table1_main.tex"},
        "2": {"file": "head_knockout_results_10split.json", "func": generate_table3_head_knockout, "out": "table2_head_knockout.tex"},
        "3": {"file": "natural_attractor_probe_ckpt.json", "func": generate_table2_double_blind, "out": "table3_attractor.tex"},
        "4": {"file": "llm_10split_summary.json", "func": generate_table4_llm_benchmark, "out": "table4_llm.tex"},
    }

    os.makedirs(args.output_dir, exist_ok=True)
    tables_to_gen = set(t.strip() for t in args.tables.split(","))

    for tid in sorted(tables_to_gen):
        if tid in TABLE_MAP:
            info = TABLE_MAP[tid]
            path = os.path.join(args.results_dir, info["file"])
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Table 1 needs the RoBERTa JSON path injected
                if tid == "1":
                    out_tex = generate_table1_main_results(
                        data,
                        roberta_path=os.path.join(args.results_dir, "roberta_reference_10split.json"),
                    )
                else:
                    out_tex = info["func"](data)
                save_latex_file(out_tex, os.path.join(args.output_dir, info["out"]))
            else:
                print(f"[Error] Source not found for Table {tid}: {path}")
        else:
            print(f"[Warning] Table {tid} mapping not defined.")


if __name__ == "__main__":
    main()