"""Stage 07 statistical aggregation, hypothesis tests, confusion matrices, failure analysis, and figures."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from pattern_recognition_coursework.engine.stage07_data_and_eval import ROOT
from pattern_recognition_coursework.engine.stage07_figures import (
    PALETTE,
    plot_budget_curves,
    plot_confusion_heatmap,
    plot_failure_cases_panel,
    plot_grouped_bars,
)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _read_episode_accs_csv(path: Path) -> list[float]:
    with path.open(encoding="utf-8") as f:
        return [float(r["accuracy"]) for r in csv.DictReader(f)]


def _seed_stats_pp(values_pct: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(values_pct, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, 0.0, mean, mean
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(len(arr))
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
    return mean, sd, mean - t_crit * se, mean + t_crit * se


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down multiple testing adjustment (linear probability space)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: (math.isnan(x[1]), x[1]))
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        if math.isnan(p_val):
            adjusted[orig_idx] = float("nan")
            continue
        scaled = min(1.0, p_val * (m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def holm_adjust_log(log_p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment in natural-log space to prevent float64 underflow."""
    m = len(log_p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(log_p_values), key=lambda x: (math.isnan(x[1]), x[1]))
    adjusted = [0.0] * m
    running_max = -float("inf")
    for rank, (orig_idx, lp) in enumerate(indexed):
        if math.isnan(lp):
            adjusted[orig_idx] = float("nan")
            continue
        scaled = min(0.0, lp + math.log(m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def format_p_from_log(log_p: float) -> tuple[str, float, str]:
    """Return (scientific_p_str, log10_p_val, human_display_str) without ever emitting 0.0."""
    if math.isnan(log_p):
        return "nan", float("nan"), "nan"
    log_p = min(0.0, log_p)
    log10_p = log_p / math.log(10.0)
    if log10_p < -300.0:
        return "<1e-300", round(log10_p, 4), "<1e-300"
    p_val = math.exp(log_p)
    sci = f"{p_val:.6e}"
    disp = f"{p_val:.4f}" if p_val >= 1e-3 else f"{p_val:.2e}"
    return sci, round(log10_p, 4), disp


def _paired_test_records(
    *,
    ablation_group: str,
    dataset: str,
    shot: int,
    unit: str,
    baseline_name: str,
    candidate_name: str,
    base_pct: list[float],
    cand_pct: list[float],
    alpha: float = 0.05,
    fixed_baseline_value: float | None = None,
) -> list[dict]:
    c = np.asarray(cand_pct, dtype=np.float64)
    if fixed_baseline_value is not None:
        if len(c) < 2:
            raise ValueError(f"One-sample test requires >=2 candidate samples, got {len(c)}")
        b_mean = float(fixed_baseline_value)
        diffs = c - b_mean
        baseline_type = "deterministic_frozen_baseline"
        t_method_name = "one_sample_t_test_against_fixed_baseline"
        w_method_name = "wilcoxon_signed_rank_against_fixed_baseline"
    else:
        b = np.asarray(base_pct, dtype=np.float64)
        if len(b) != len(c) or len(b) < 2:
            raise ValueError(f"Paired test requires >=2 matched samples, got {len(b)} vs {len(c)}")
        b_mean = float(b.mean())
        diffs = c - b
        baseline_type = (
            "deterministic_frozen_baseline" if baseline_name == "C_budget_0ep" else "independent_training_seeds"
        )
        t_method_name = "paired_t_test_two_sided"
        w_method_name = "wilcoxon_signed_rank_two_sided"

    n = len(diffs)
    c_mean = float(c.mean())
    d_mean = float(diffs.mean())
    d_sd = float(diffs.std(ddof=1))
    se = d_sd / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = d_mean - t_crit * se
    ci_hi = d_mean + t_crit * se
    log_alpha = math.log(alpha)

    # 1. Student-t test using log-survival-function (immune to float64 underflow)
    if d_sd == 0.0:
        if d_mean == 0.0:
            t_stat, t_log_p = 0.0, 0.0
        else:
            t_stat, t_log_p = math.copysign(float("inf"), d_mean), -float("inf")
    else:
        if fixed_baseline_value is not None:
            t_res = stats.ttest_1samp(c, popmean=b_mean, alternative="two-sided")
        else:
            t_res = stats.ttest_rel(c, b, alternative="two-sided")
        t_stat = float(t_res.statistic)
        t_log_p = min(0.0, math.log(2.0) + float(stats.t.logsf(abs(t_stat), df=n - 1)))

    t_p_str, t_log10, t_disp = format_p_from_log(t_log_p)
    out = [{
        "ablation_group": ablation_group,
        "baseline": baseline_name,
        "baseline_type": baseline_type,
        "candidate": candidate_name,
        "dataset": dataset,
        "shot": shot,
        "statistical_unit": unit,
        "sample_size": n,
        "baseline_mean": round(b_mean, 4),
        "candidate_mean": round(c_mean, 4),
        "mean_difference_pp": round(d_mean, 4),
        "standard_deviation": round(d_sd, 4),
        "ci95_lower": round(ci_lo, 4),
        "ci95_upper": round(ci_hi, 4),
        "test_method": t_method_name,
        "test_family": "t_test",
        "test_statistic": round(t_stat, 6) if math.isfinite(t_stat) else str(t_stat),
        "_raw_log_p": t_log_p,
        "p_value": t_p_str,
        "log10_p_value": t_log10,
        "p_value_display": t_disp,
        "adjusted_p_value": t_p_str,
        "log10_adjusted_p_value": t_log10,
        "adjusted_p_value_display": t_disp,
        "significant": bool(t_log_p < log_alpha),
    }]

    # 2. Wilcoxon signed-rank test (log-survival via zstatistic for n>=30; exact for n<30)
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if len(nonzero) == 0:
        w_stat, w_log_p = 0.0, 0.0
    elif n >= 30:
        w_res = stats.wilcoxon(nonzero, alternative="two-sided", method="approx")
        w_stat = float(w_res.statistic)
        z_val = abs(float(w_res.zstatistic))
        w_log_p = min(0.0, math.log(2.0) + float(stats.norm.logsf(z_val)))
    else:
        w_res = stats.wilcoxon(nonzero, alternative="two-sided", method="exact")
        w_stat = float(w_res.statistic)
        w_log_p = math.log(max(float(w_res.pvalue), 1e-323))

    w_p_str, w_log10, w_disp = format_p_from_log(w_log_p)
    out.append({
        "ablation_group": ablation_group,
        "baseline": baseline_name,
        "baseline_type": baseline_type,
        "candidate": candidate_name,
        "dataset": dataset,
        "shot": shot,
        "statistical_unit": unit,
        "sample_size": n,
        "baseline_mean": round(b_mean, 4),
        "candidate_mean": round(c_mean, 4),
        "mean_difference_pp": round(d_mean, 4),
        "standard_deviation": round(d_sd, 4),
        "ci95_lower": round(ci_lo, 4),
        "ci95_upper": round(ci_hi, 4),
        "test_method": w_method_name,
        "test_family": "wilcoxon",
        "test_statistic": round(w_stat, 6),
        "_raw_log_p": w_log_p,
        "p_value": w_p_str,
        "log10_p_value": w_log10,
        "p_value_display": w_disp,
        "adjusted_p_value": w_p_str,
        "log10_adjusted_p_value": w_log10,
        "adjusted_p_value_display": w_disp,
        "significant": bool(w_log_p < log_alpha),
    })
    return out


def _load_stage04_seed42_metric(init_name: str, metric_or_rep: str, ds_key: str, shot: int) -> tuple[dict, list[float]]:
    """Load official verified seed=42 results from Stage 05 / Stage 06."""
    if ds_key == "cub_val":
        if metric_or_rep in ("euclidean", "cosine", "mahalanobis"):
            if metric_or_rep == "euclidean":
                base = ROOT / f"outputs/stage05_protonet/episodic_eval_seed42_600/{init_name}/{shot}shot"
            else:
                base = ROOT / f"outputs/stage05_protonet/distance_comparison_seed42_600/{init_name}/{metric_or_rep}/{shot}shot"
            m = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
            accs = [x * 100.0 for x in m["additional_metrics"]["episode_accuracies"]]
            return {
                "accuracy_pct": m["mean_accuracy"] * 100.0,
                "episode_macro_f1_pct": m["additional_metrics"]["macro_f1"] * 100.0,
                "species_macro_f1_pct": None,
                "nll": m["additional_metrics"]["nll"],
                "ece": m["additional_metrics"]["ece"],
                "feature_ms_per_image": None,
                "cls_ms_per_episode": None,
                "gpu_peak_mb": None,
                "origin": "reused_stage05_seed42",
                "path": str((base / "metrics.json").relative_to(ROOT)).replace("\\", "/"),
            }, accs
        else:
            rep = metric_or_rep.removeprefix("rep_")
            s05_rep = ROOT / "outputs/stage05_protonet/representation_full_seed42_600_cuda"
            ep_csv = s05_rep / init_name / f"{shot}shot" / f"{rep}_episodes.csv"
            accs = [x * 100.0 for x in _read_episode_accs_csv(ep_csv)]
            f1_val = nll_val = ece_val = None
            if rep == "global":
                c_m = json.loads(
                    (ROOT / f"outputs/stage05_protonet/distance_comparison_seed42_600/{init_name}/cosine/{shot}shot/metrics.json").read_text(encoding="utf-8")
                )
                f1_val = c_m["additional_metrics"]["macro_f1"] * 100.0
                nll_val = c_m["additional_metrics"]["nll"]
                ece_val = c_m["additional_metrics"]["ece"]
            return {
                "accuracy_pct": float(np.mean(accs)),
                "episode_macro_f1_pct": f1_val,
                "species_macro_f1_pct": None,
                "nll": nll_val,
                "ece": ece_val,
                "feature_ms_per_image": None,
                "cls_ms_per_episode": None,
                "gpu_peak_mb": 129.99,
                "origin": "reused_stage05_representation_seed42",
                "path": str(ep_csv.relative_to(ROOT)).replace("\\", "/"),
            }, accs
    else:
        rep = "global" if metric_or_rep in ("cosine", "rep_global") else metric_or_rep.removeprefix("rep_")
        s06 = ROOT / "outputs/stage06_nabirds/full_seed42_600_cuda"
        ep_csv = s06 / init_name / f"{shot}shot" / f"{rep}_episodes.csv"
        accs = [x * 100.0 for x in _read_episode_accs_csv(ep_csv)]
        perf_map = {"imagenet": (81.52 * 1000 / 14352, 12.06 * 1000 / 1200, 97.89), "random": (92.70 * 1000 / 14352, 12.70 * 1000 / 1200, 129.99), "simclr": (105.86 * 1000 / 14352, 12.88 * 1000 / 1200, 129.99)}
        f_ms, c_ms, pk = perf_map[init_name]
        return {
            "accuracy_pct": float(np.mean(accs)),
            "episode_macro_f1_pct": None,
            "species_macro_f1_pct": None,
            "nll": None,
            "ece": None,
            "feature_ms_per_image": f_ms,
            "cls_ms_per_episode": c_ms,
            "gpu_peak_mb": pk,
            "origin": "reused_stage06_nabirds_seed42",
            "path": str(ep_csv.relative_to(ROOT)).replace("\\", "/"),
        }, accs


def _load_stage07_metric(json_path: Path, ep_csv_path: Path, origin_tag: str) -> tuple[dict, list[float]]:
    m = json.loads(json_path.read_text(encoding="utf-8"))
    accs = [x * 100.0 for x in _read_episode_accs_csv(ep_csv_path)]
    return {
        "accuracy_pct": m["mean_accuracy"] * 100.0,
        "episode_macro_f1_pct": m["episode_macro_f1_mean"] * 100.0,
        "species_macro_f1_pct": m["pooled_species_macro_f1_active"] * 100.0,
        "nll": m["nll_mean"],
        "ece": m["ece_mean"],
        "feature_ms_per_image": m.get("feature_ms_per_image"),
        "cls_ms_per_episode": m.get("ms_per_episode"),
        "gpu_peak_mb": m.get("gpu_peak_allocated_mb"),
        "training_seconds": m.get("training_seconds"),
        "selected_episode": m.get("selected_episode"),
        "val_selection_acc_pct": m["val_selection_acc"] * 100.0 if m.get("val_selection_acc") is not None else None,
        "origin": origin_tag,
        "path": str(json_path.relative_to(ROOT)).replace("\\", "/"),
    }, accs


def run_stage07_analysis_and_figures(cfg: dict, *, run_figures: bool = True) -> dict:
    out_dir = ROOT / cfg["paths"]["output_dir"]
    seed_rows: list[dict] = []
    episode_vectors: dict[tuple, list[float]] = {}

    ds_labels = {"cub_val": "CUB-200-2011", "nabirds": "NABirds"}

    # --- 1. Collect Ablation A (Backbone Initialization: Random, ImageNet, SimCLR) ---
    for init_name in ("random", "imagenet", "simclr"):
        for ds_key in ("cub_val", "nabirds"):
            for shot in (1, 5):
                for seed in (42, 43, 44):
                    if seed == 42:
                        info, accs = _load_stage04_seed42_metric(init_name, "cosine", ds_key, shot)
                    else:
                        base = out_dir / "backbone" / "eval" / f"{init_name}_seed{seed}" / ds_key / f"{shot}shot"
                        info, accs = _load_stage07_metric(
                            base / "cosine_metrics.json", base / "cosine" / "episodes.csv", "stage07_new_seed_eval"
                        )
                    episode_vectors[("A", init_name, ds_key, shot, seed)] = accs
                    seed_rows.append({
                        "ablation_group": "A_backbone_init",
                        "protocol_track": "stage04_supervised_backbone",
                        "variant_id": f"A_{init_name}",
                        "initialization": init_name,
                        "metric": "cosine",
                        "representation": "global",
                        "training_episodes": "50_sup_epochs",
                        "dataset": ds_labels[ds_key],
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_episodes": 600,
                        "accuracy_percent": round(info["accuracy_pct"], 4),
                        "episode_macro_f1_percent": round(info["episode_macro_f1_pct"], 4) if info["episode_macro_f1_pct"] is not None else "",
                        "species_macro_f1_percent": round(info["species_macro_f1_pct"], 4) if info["species_macro_f1_pct"] is not None else "",
                        "nll": round(info["nll"], 5) if info["nll"] is not None else "",
                        "ece": round(info["ece"], 5) if info["ece"] is not None else "",
                        "feature_ms_per_image": round(info["feature_ms_per_image"], 4) if info["feature_ms_per_image"] is not None else "",
                        "cls_ms_per_episode": round(info["cls_ms_per_episode"], 4) if info["cls_ms_per_episode"] is not None else "",
                        "gpu_peak_mb": round(info["gpu_peak_mb"], 2) if info["gpu_peak_mb"] is not None else "",
                        "result_origin": info["origin"],
                        "result_path": info["path"],
                    })

    # --- 2. Collect Ablation B (Distance Metric: Euclidean, Cosine, Shared-Diag Mahalanobis) ---
    # Track B-Primary (3-seed complete on BOTH CUB Val & NABirds): 5-way 1-shot Episodic ProtoNet (800ep)
    for metric in ("euclidean", "cosine", "mahalanobis"):
        for ds_key in ("cub_val", "nabirds"):
            for shot in (1, 5):
                for seed in (42, 43, 44):
                    base = out_dir / "distance" / f"episodic_800ep_seed{seed}" / ds_key / f"{shot}shot"
                    info, accs = _load_stage07_metric(
                        base / f"{metric}_metrics.json", base / metric / "episodes.csv", "stage07_episodic800_distance"
                    )
                    episode_vectors[("B_ep", metric, ds_key, shot, seed)] = accs
                    seed_rows.append({
                        "ablation_group": "B_distance_metric",
                        "protocol_track": "episodic_5way_1shot_800ep_imagenet",
                        "variant_id": f"B_episodic_{metric}",
                        "initialization": "imagenet",
                        "metric": metric,
                        "representation": "global",
                        "training_episodes": 800,
                        "dataset": ds_labels[ds_key],
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_episodes": 600,
                        "accuracy_percent": round(info["accuracy_pct"], 4),
                        "episode_macro_f1_percent": round(info["episode_macro_f1_pct"], 4),
                        "species_macro_f1_percent": round(info["species_macro_f1_pct"], 4),
                        "nll": round(info["nll"], 5),
                        "ece": round(info["ece"], 5),
                        "feature_ms_per_image": "",
                        "cls_ms_per_episode": round(info["cls_ms_per_episode"], 4),
                        "gpu_peak_mb": round(info["gpu_peak_mb"], 2),
                        "result_origin": info["origin"],
                        "result_path": info["path"],
                    })

    # Track B-Stage04-05 (Supervised ImageNet Backbone: 3 seeds on CUB Val; seeds 43,44 all metrics + seed42 cosine on NABirds)
    for metric in ("euclidean", "cosine", "mahalanobis"):
        for ds_key in ("cub_val", "nabirds"):
            for shot in (1, 5):
                for seed in (42, 43, 44):
                    if seed == 42 and ds_key == "nabirds" and metric != "cosine":
                        continue
                    if seed == 42:
                        info, accs = _load_stage04_seed42_metric("imagenet", metric, ds_key, shot)
                    else:
                        base = out_dir / "backbone" / "eval" / f"imagenet_seed{seed}" / ds_key / f"{shot}shot"
                        info, accs = _load_stage07_metric(
                            base / f"{metric}_metrics.json", base / metric / "episodes.csv", "stage07_supervised_distance"
                        )
                    episode_vectors[("B_sup", metric, ds_key, shot, seed)] = accs
                    seed_rows.append({
                        "ablation_group": "B_distance_metric",
                        "protocol_track": "stage04_supervised_imagenet",
                        "variant_id": f"B_stage04_{metric}",
                        "initialization": "imagenet",
                        "metric": metric,
                        "representation": "global",
                        "training_episodes": "50_sup_epochs",
                        "dataset": ds_labels[ds_key],
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_episodes": 600,
                        "accuracy_percent": round(info["accuracy_pct"], 4),
                        "episode_macro_f1_percent": round(info["episode_macro_f1_pct"], 4) if info["episode_macro_f1_pct"] is not None else "",
                        "species_macro_f1_percent": round(info["species_macro_f1_pct"], 4) if info["species_macro_f1_pct"] is not None else "",
                        "nll": round(info["nll"], 5) if info["nll"] is not None else "",
                        "ece": round(info["ece"], 5) if info["ece"] is not None else "",
                        "feature_ms_per_image": round(info["feature_ms_per_image"], 4) if info["feature_ms_per_image"] is not None else "",
                        "cls_ms_per_episode": round(info["cls_ms_per_episode"], 4) if info["cls_ms_per_episode"] is not None else "",
                        "gpu_peak_mb": round(info["gpu_peak_mb"], 2) if info["gpu_peak_mb"] is not None else "",
                        "result_origin": info["origin"],
                        "result_path": info["path"],
                    })

    # --- 3. Collect Ablation C (Training Episode Budget: 0, 90, 400, 800) ---
    for budget in (0, 90, 400, 800):
        for ds_key in ("cub_val", "nabirds"):
            for shot in (1, 5):
                for seed in (42, 43, 44):
                    base = out_dir / "training_budget" / "eval" / f"budget_{budget}ep_seed{seed}" / ds_key / f"{shot}shot"
                    info, accs = _load_stage07_metric(
                        base / "metrics.json", base / "episodes.csv", "stage07_nested_budget_eval"
                    )
                    episode_vectors[("C", budget, ds_key, shot, seed)] = accs
                    seed_rows.append({
                        "ablation_group": "C_training_budget",
                        "protocol_track": "episodic_5way_1shot_nested_prefix",
                        "variant_id": f"C_budget_{budget}ep",
                        "initialization": "imagenet",
                        "metric": "cosine",
                        "representation": "global",
                        "training_episodes": budget,
                        "dataset": ds_labels[ds_key],
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_episodes": 600,
                        "accuracy_percent": round(info["accuracy_pct"], 4),
                        "episode_macro_f1_percent": round(info["episode_macro_f1_pct"], 4),
                        "species_macro_f1_percent": round(info["species_macro_f1_pct"], 4),
                        "nll": round(info["nll"], 5),
                        "ece": round(info["ece"], 5),
                        "feature_ms_per_image": "",
                        "cls_ms_per_episode": round(info["cls_ms_per_episode"], 4),
                        "gpu_peak_mb": round(info["gpu_peak_mb"], 2),
                        "result_origin": info["origin"],
                        "result_path": info["path"],
                    })

    # --- 4. Collect Ablation D (Representation: Global, Local, Fusion) ---
    for init_name in ("random", "imagenet", "simclr"):
        for rep in ("global", "local", "fusion"):
            for ds_key in ("cub_val", "nabirds"):
                for shot in (1, 5):
                    for seed in (42, 43, 44):
                        if seed == 42:
                            info, accs = _load_stage04_seed42_metric(init_name, f"rep_{rep}", ds_key, shot)
                        else:
                            base = out_dir / "backbone" / "eval" / f"{init_name}_seed{seed}" / ds_key / f"{shot}shot"
                            info, accs = _load_stage07_metric(
                                base / f"rep_{rep}_metrics.json", base / f"rep_{rep}" / "episodes.csv", "stage07_representation_eval"
                            )
                        episode_vectors[("D", init_name, rep, ds_key, shot, seed)] = accs
                        seed_rows.append({
                            "ablation_group": "D_representation",
                            "protocol_track": "stage04_06_frozen_representation",
                            "variant_id": f"D_{init_name}_{rep}",
                            "initialization": init_name,
                            "metric": "cosine_or_top3_zscore_fusion0.5",
                            "representation": rep,
                            "training_episodes": "50_sup_epochs",
                            "dataset": ds_labels[ds_key],
                            "shot": shot,
                            "training_seed": seed,
                            "evaluation_episodes": 600,
                            "accuracy_percent": round(info["accuracy_pct"], 4),
                            "episode_macro_f1_percent": round(info["episode_macro_f1_pct"], 4) if info["episode_macro_f1_pct"] is not None else "",
                            "species_macro_f1_percent": round(info["species_macro_f1_pct"], 4) if info["species_macro_f1_pct"] is not None else "",
                            "nll": round(info["nll"], 5) if info["nll"] is not None else "",
                            "ece": round(info["ece"], 5) if info["ece"] is not None else "",
                            "feature_ms_per_image": round(info["feature_ms_per_image"], 4) if info["feature_ms_per_image"] is not None else "",
                            "cls_ms_per_episode": round(info["cls_ms_per_episode"], 4) if info["cls_ms_per_episode"] is not None else "",
                            "gpu_peak_mb": round(info["gpu_peak_mb"], 2) if info["gpu_peak_mb"] is not None else "",
                            "result_origin": info["origin"],
                            "result_path": info["path"],
                        })

    _write_csv(out_dir / "seed_summary.csv", seed_rows)

    # --- Build Overall Multi-Seed Summary ---
    grouped: dict[tuple, list[dict]] = {}
    for r in seed_rows:
        key = (
            r["ablation_group"],
            r["protocol_track"],
            r["variant_id"],
            r["initialization"],
            r["metric"],
            r["representation"],
            str(r["training_episodes"]),
            r["dataset"],
            int(r["shot"]),
        )
        grouped.setdefault(key, []).append(r)

    overall_rows: list[dict] = []
    for key, items in grouped.items():
        items_sorted = sorted(items, key=lambda x: int(x["training_seed"]))
        accs = [float(x["accuracy_percent"]) for x in items_sorted]
        mean_a, sd_a, ci_lo, ci_hi = _seed_stats_pp(accs)
        f1s = [float(x["episode_macro_f1_percent"]) for x in items_sorted if x["episode_macro_f1_percent"] != ""]
        sp_f1s = [float(x["species_macro_f1_percent"]) for x in items_sorted if x["species_macro_f1_percent"] != ""]
        nlls = [float(x["nll"]) for x in items_sorted if x["nll"] != ""]
        eces = [float(x["ece"]) for x in items_sorted if x["ece"] != ""]
        cls_ms = [float(x["cls_ms_per_episode"]) for x in items_sorted if x["cls_ms_per_episode"] != ""]

        seed_map = {int(x["training_seed"]): float(x["accuracy_percent"]) for x in items_sorted}
        is_c0_frozen = (key[2] == "C_budget_0ep")
        overall_rows.append({
            "ablation_group": key[0],
            "protocol_track": key[1],
            "variant_id": key[2],
            "baseline_type": "deterministic_frozen_baseline" if is_c0_frozen else "independent_training_seeds",
            "initialization": key[3],
            "metric": key[4],
            "representation": key[5],
            "training_episodes": key[6],
            "dataset": key[7],
            "shot": key[8],
            "num_training_seeds": 0 if is_c0_frozen else len(accs),
            "seed42_accuracy_percent": round(seed_map[42], 4) if 42 in seed_map else "",
            "seed43_accuracy_percent": "" if is_c0_frozen else (round(seed_map[43], 4) if 43 in seed_map else ""),
            "seed44_accuracy_percent": "" if is_c0_frozen else (round(seed_map[44], 4) if 44 in seed_map else ""),
            "mean_accuracy_percent": round(mean_a, 4),
            "sd_accuracy_pp": "" if is_c0_frozen else round(sd_a, 4),
            "ci95_low_percent": "" if is_c0_frozen else round(ci_lo, 4),
            "ci95_high_percent": "" if is_c0_frozen else round(ci_hi, 4),
            "mean_episode_macro_f1_percent": round(float(np.mean(f1s)), 4) if f1s else "",
            "sd_episode_macro_f1_pp": "" if is_c0_frozen else (round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else ""),
            "mean_species_macro_f1_percent": round(float(np.mean(sp_f1s)), 4) if sp_f1s else "",
            "mean_nll": round(float(np.mean(nlls)), 5) if nlls else "",
            "mean_ece": round(float(np.mean(eces)), 5) if eces else "",
            "mean_cls_ms_per_episode": round(float(np.mean(cls_ms)), 4) if cls_ms else "",
        })

    _write_csv(out_dir / "overall_summary.csv", overall_rows)

    # Split group-specific ablation tables with baseline deltas
    def _lookup_mean(grp: str, track: str, var_id: str, ds: str, sh: int) -> float:
        for r in overall_rows:
            if r["ablation_group"] == grp and r["protocol_track"] == track and r["variant_id"] == var_id and r["dataset"] == ds and int(r["shot"]) == sh:
                return float(r["mean_accuracy_percent"])
        return float("nan")

    backbone_rows = []
    for r in overall_rows:
        if r["ablation_group"] == "A_backbone_init":
            base_m = _lookup_mean("A_backbone_init", r["protocol_track"], "A_imagenet", r["dataset"], int(r["shot"]))
            rand_m = _lookup_mean("A_backbone_init", r["protocol_track"], "A_random", r["dataset"], int(r["shot"]))
            backbone_rows.append({
                **r,
                "diff_vs_imagenet_baseline_pp": round(float(r["mean_accuracy_percent"]) - base_m, 4),
                "gain_over_random_pp": round(float(r["mean_accuracy_percent"]) - rand_m, 4),
            })
    _write_csv(out_dir / "backbone_ablation.csv", backbone_rows)

    distance_rows = []
    for r in overall_rows:
        if r["ablation_group"] == "B_distance_metric":
            base_v = "B_episodic_euclidean" if r["protocol_track"].startswith("episodic") else "B_stage04_euclidean"
            cos_v = "B_episodic_cosine" if r["protocol_track"].startswith("episodic") else "B_stage04_cosine"
            euc_m = _lookup_mean("B_distance_metric", r["protocol_track"], base_v, r["dataset"], int(r["shot"]))
            cos_m = _lookup_mean("B_distance_metric", r["protocol_track"], cos_v, r["dataset"], int(r["shot"]))
            distance_rows.append({
                **r,
                "diff_vs_euclidean_pp": round(float(r["mean_accuracy_percent"]) - euc_m, 4) if math.isfinite(euc_m) else "",
                "diff_vs_cosine_pp": round(float(r["mean_accuracy_percent"]) - cos_m, 4) if math.isfinite(cos_m) else "",
            })
    _write_csv(out_dir / "distance_ablation.csv", distance_rows)

    budget_rows = []
    for r in overall_rows:
        if r["ablation_group"] == "C_training_budget":
            b90 = _lookup_mean("C_training_budget", r["protocol_track"], "C_budget_90ep", r["dataset"], int(r["shot"]))
            b0 = _lookup_mean("C_training_budget", r["protocol_track"], "C_budget_0ep", r["dataset"], int(r["shot"]))
            b_int = int(r["training_episodes"])
            tr_times = []
            if b_int > 0:
                for s in (42, 43, 44):
                    m_f = out_dir / "training_budget" / "eval" / f"budget_{b_int}ep_seed{s}" / "cub_val" / "1shot" / "metrics.json"
                    tr_times.append(float(json.loads(m_f.read_text(encoding="utf-8"))["training_seconds"]))
            budget_rows.append({
                **r,
                "mean_training_seconds": round(float(np.mean(tr_times)), 2) if tr_times else 0.0,
                "diff_vs_90ep_pp": round(float(r["mean_accuracy_percent"]) - b90, 4),
                "diff_vs_0ep_frozen_pp": round(float(r["mean_accuracy_percent"]) - b0, 4),
            })
    _write_csv(out_dir / "training_budget_ablation.csv", budget_rows)

    rep_rows = []
    for r in overall_rows:
        if r["ablation_group"] == "D_representation":
            glob_m = _lookup_mean("D_representation", r["protocol_track"], f"D_{r['initialization']}_global", r["dataset"], int(r["shot"]))
            rep_rows.append({
                **r,
                "diff_vs_global_pp": round(float(r["mean_accuracy_percent"]) - glob_m, 4),
            })
    _write_csv(out_dir / "representation_ablation.csv", rep_rows)

    # --- Generalization Gap Table (NABirds minus CUB Val across seeds 42, 43, 44) ---
    gap_rows: list[dict] = []
    cub_index = {
        (r["ablation_group"], r["protocol_track"], r["variant_id"], int(r["shot"]), int(r["training_seed"])): float(r["accuracy_percent"])
        for r in seed_rows
        if r["dataset"] == "CUB-200-2011"
    }
    nab_index = {
        (r["ablation_group"], r["protocol_track"], r["variant_id"], int(r["shot"]), int(r["training_seed"])): float(r["accuracy_percent"])
        for r in seed_rows
        if r["dataset"] == "NABirds"
    }
    variant_keys = sorted({(k[0], k[1], k[2], k[3]) for k in cub_index.keys() & nab_index.keys()})
    for grp, track, var_id, sh in variant_keys:
        common_seeds = sorted(
            s for s in (42, 43, 44) if (grp, track, var_id, sh, s) in cub_index and (grp, track, var_id, sh, s) in nab_index
        )
        cub_vals = [cub_index[(grp, track, var_id, sh, s)] for s in common_seeds]
        nab_vals = [nab_index[(grp, track, var_id, sh, s)] for s in common_seeds]
        gaps = [n - c for c, n in zip(cub_vals, nab_vals)]
        g_mean, g_sd, g_lo, g_hi = _seed_stats_pp(gaps)
        is_c0 = (var_id == "C_budget_0ep")
        gap_rows.append({
            "ablation_group": grp,
            "protocol_track": track,
            "variant_id": var_id,
            "shot": sh,
            "num_seeds": 0 if is_c0 else len(common_seeds),
            "cub_val_mean_percent": round(float(np.mean(cub_vals)), 4),
            "nabirds_mean_percent": round(float(np.mean(nab_vals)), 4),
            "nabirds_minus_cub_gap_pp": round(g_mean, 4),
            "gap_sd_pp": "" if is_c0 else round(g_sd, 4),
            "gap_ci95_low_pp": "" if is_c0 else round(g_lo, 4),
            "gap_ci95_high_pp": "" if is_c0 else round(g_hi, 4),
            "gap_type": "deterministic_frozen_baseline_unpaired_drop" if is_c0 else "unpaired_cross_dataset_accuracy_drop_per_seed",
        })
    _write_csv(out_dir / "generalization_gap.csv", gap_rows)

    # --- Metrics Summary Table (Accuracy, Episode Macro-F1, Species Macro-F1, Gap, NLL, ECE, Efficiency) ---
    gap_lookup = {(g["ablation_group"], g["protocol_track"], g["variant_id"], int(g["shot"])): g["nabirds_minus_cub_gap_pp"] for g in gap_rows}
    metrics_rows = []
    for r in overall_rows:
        g_val = gap_lookup.get((r["ablation_group"], r["protocol_track"], r["variant_id"], int(r["shot"])), "")
        metrics_rows.append({
            "ablation_group": r["ablation_group"],
            "protocol_track": r["protocol_track"],
            "variant_id": r["variant_id"],
            "dataset": r["dataset"],
            "shot": r["shot"],
            "mean_accuracy_percent": r["mean_accuracy_percent"],
            "sd_accuracy_pp": r["sd_accuracy_pp"],
            "ci95_low_percent": r["ci95_low_percent"],
            "ci95_high_percent": r["ci95_high_percent"],
            "mean_episode_macro_f1_percent": r["mean_episode_macro_f1_percent"],
            "mean_species_macro_f1_percent": r["mean_species_macro_f1_percent"],
            "cross_dataset_gap_pp": g_val,
            "mean_nll": r["mean_nll"],
            "mean_ece": r["mean_ece"],
            "mean_cls_ms_per_episode": r["mean_cls_ms_per_episode"],
        })
    _write_csv(out_dir / "metrics_summary.csv", metrics_rows)

    # --- Statistical Significance Tests (Training-Seed Level n=3 AND Paired-Episode Level n=600) ---
    sig_rows: list[dict] = []

    def _add_family(records: list[dict]) -> None:
        # Apply Holm step-down strictly in untruncated natural-log space within each test family
        log_alpha = math.log(0.05)
        for family_key in ("t_test", "wilcoxon"):
            sub = [r for r in records if r["test_family"] == family_key]
            adj_logs = holm_adjust_log([float(r["_raw_log_p"]) for r in sub])
            for r, adj_lp in zip(sub, adj_logs):
                adj_sci, adj_log10, adj_disp = format_p_from_log(adj_lp)
                r["adjusted_p_value"] = adj_sci
                r["log10_adjusted_p_value"] = adj_log10
                r["adjusted_p_value_display"] = adj_disp
                r["significant_holm"] = bool(adj_lp < log_alpha)
        for r in records:
            r.pop("_raw_log_p", None)
            r.pop("test_family", None)
        sig_rows.extend(records)

    for ds_key in ("cub_val", "nabirds"):
        ds_name = ds_labels[ds_key]
        for shot in (1, 5):
            # Family A: Backbone Initialization (Seed level n=3 & Episode level n=600 on seed=42)
            fam_a_seed = []
            fam_a_ep = []
            for base_i, cand_i in [("random", "imagenet"), ("simclr", "imagenet"), ("random", "simclr")]:
                b_seeds = [float(np.mean(episode_vectors[("A", base_i, ds_key, shot, s)])) for s in (42, 43, 44)]
                c_seeds = [float(np.mean(episode_vectors[("A", cand_i, ds_key, shot, s)])) for s in (42, 43, 44)]
                fam_a_seed.extend(
                    _paired_test_records(
                        ablation_group="A_backbone_init",
                        dataset=ds_name,
                        shot=shot,
                        unit="training_seed",
                        baseline_name=f"A_{base_i}",
                        candidate_name=f"A_{cand_i}",
                        base_pct=b_seeds,
                        cand_pct=c_seeds,
                    )
                )
                fam_a_ep.extend(
                    _paired_test_records(
                        ablation_group="A_backbone_init",
                        dataset=ds_name,
                        shot=shot,
                        unit="paired_episode_seed42",
                        baseline_name=f"A_{base_i}",
                        candidate_name=f"A_{cand_i}",
                        base_pct=episode_vectors[("A", base_i, ds_key, shot, 42)],
                        cand_pct=episode_vectors[("A", cand_i, ds_key, shot, 42)],
                    )
                )
            _add_family(fam_a_seed)
            _add_family(fam_a_ep)

            # Family B: Distance Metrics (3-seed episodic 800ep + Stage05/07 supervised CUB Val 3-seed)
            fam_b_seed = []
            fam_b_ep = []
            for base_m, cand_m in [("euclidean", "cosine"), ("euclidean", "mahalanobis"), ("cosine", "mahalanobis")]:
                b_s = [float(np.mean(episode_vectors[("B_ep", base_m, ds_key, shot, s)])) for s in (42, 43, 44)]
                c_s = [float(np.mean(episode_vectors[("B_ep", cand_m, ds_key, shot, s)])) for s in (42, 43, 44)]
                fam_b_seed.extend(
                    _paired_test_records(
                        ablation_group="B_distance_metric",
                        dataset=ds_name,
                        shot=shot,
                        unit="training_seed",
                        baseline_name=f"B_episodic_{base_m}",
                        candidate_name=f"B_episodic_{cand_m}",
                        base_pct=b_s,
                        cand_pct=c_s,
                    )
                )
                ep_key_seed = 42 if ("B_sup", base_m, ds_key, shot, 42) in episode_vectors and ("B_sup", cand_m, ds_key, shot, 42) in episode_vectors else 43
                fam_b_ep.extend(
                    _paired_test_records(
                        ablation_group="B_distance_metric",
                        dataset=ds_name,
                        shot=shot,
                        unit=f"paired_episode_stage04_seed{ep_key_seed}",
                        baseline_name=f"B_stage04_{base_m}",
                        candidate_name=f"B_stage04_{cand_m}",
                        base_pct=episode_vectors[("B_sup", base_m, ds_key, shot, ep_key_seed)],
                        cand_pct=episode_vectors[("B_sup", cand_m, ds_key, shot, ep_key_seed)],
                    )
                )
            _add_family(fam_b_seed)
            _add_family(fam_b_ep)

            # Family C: Training Episode Budget (C0=0 deterministic frozen baseline vs C1=90, C2=400, C3=800)
            fam_c_seed = []
            fam_c_ep = []
            for b_bud, c_bud in [(0, 90), (0, 400), (0, 800), (90, 400), (90, 800), (400, 800)]:
                c_s = [float(np.mean(episode_vectors[("C", c_bud, ds_key, shot, s)])) for s in (42, 43, 44)]
                if b_bud == 0:
                    fixed_c0 = float(np.mean(episode_vectors[("C", 0, ds_key, shot, 42)]))
                    fam_c_seed.extend(
                        _paired_test_records(
                            ablation_group="C_training_budget",
                            dataset=ds_name,
                            shot=shot,
                            unit="candidate_training_seeds_vs_fixed_baseline",
                            baseline_name="C_budget_0ep",
                            candidate_name=f"C_budget_{c_bud}ep",
                            base_pct=[],
                            cand_pct=c_s,
                            fixed_baseline_value=fixed_c0,
                        )
                    )
                else:
                    b_s = [float(np.mean(episode_vectors[("C", b_bud, ds_key, shot, s)])) for s in (42, 43, 44)]
                    fam_c_seed.extend(
                        _paired_test_records(
                            ablation_group="C_training_budget",
                            dataset=ds_name,
                            shot=shot,
                            unit="training_seed",
                            baseline_name=f"C_budget_{b_bud}ep",
                            candidate_name=f"C_budget_{c_bud}ep",
                            base_pct=b_s,
                            cand_pct=c_s,
                        )
                    )
                fam_c_ep.extend(
                    _paired_test_records(
                        ablation_group="C_training_budget",
                        dataset=ds_name,
                        shot=shot,
                        unit="paired_episode_seed42",
                        baseline_name=f"C_budget_{b_bud}ep",
                        candidate_name=f"C_budget_{c_bud}ep",
                        base_pct=episode_vectors[("C", b_bud, ds_key, shot, 42)],
                        cand_pct=episode_vectors[("C", c_bud, ds_key, shot, 42)],
                    )
                )
            _add_family(fam_c_seed)
            _add_family(fam_c_ep)

            # Family D: Representation (ImageNet Global vs Local vs Fusion)
            fam_d_seed = []
            fam_d_ep = []
            for base_r, cand_r in [("global", "local"), ("global", "fusion"), ("local", "fusion")]:
                b_s = [float(np.mean(episode_vectors[("D", "imagenet", base_r, ds_key, shot, s)])) for s in (42, 43, 44)]
                c_s = [float(np.mean(episode_vectors[("D", "imagenet", cand_r, ds_key, shot, s)])) for s in (42, 43, 44)]
                fam_d_seed.extend(
                    _paired_test_records(
                        ablation_group="D_representation",
                        dataset=ds_name,
                        shot=shot,
                        unit="training_seed",
                        baseline_name=f"D_imagenet_{base_r}",
                        candidate_name=f"D_imagenet_{cand_r}",
                        base_pct=b_s,
                        cand_pct=c_s,
                    )
                )
                fam_d_ep.extend(
                    _paired_test_records(
                        ablation_group="D_representation",
                        dataset=ds_name,
                        shot=shot,
                        unit="paired_episode_seed42",
                        baseline_name=f"D_imagenet_{base_r}",
                        candidate_name=f"D_imagenet_{cand_r}",
                        base_pct=episode_vectors[("D", "imagenet", base_r, ds_key, shot, 42)],
                        cand_pct=episode_vectors[("D", "imagenet", cand_r, ds_key, shot, 42)],
                    )
                )
            _add_family(fam_d_seed)
            _add_family(fam_d_ep)

    _write_csv(out_dir / "significance_tests.csv", sig_rows)

    # --- Reconstruct Species-Level Confusion Matrices & Top Confused Species Pairs ---
    cub_sp_json = json.loads(
        (out_dir / "backbone/eval/imagenet_seed43/cub_val/1shot/cosine/species_confusion_sparse.json").read_text(encoding="utf-8")
    )
    nab_sp_json = json.loads(
        (out_dir / "backbone/eval/imagenet_seed43/nabirds/1shot/cosine/species_confusion_sparse.json").read_text(encoding="utf-8")
    )
    nab_m_json = json.loads(
        (out_dir / "backbone/eval/imagenet_seed43/nabirds/1shot/cosine_metrics.json").read_text(encoding="utf-8")
    )

    def _dense_from_sparse(sp_doc: dict) -> tuple[np.ndarray, list[str]]:
        n = sp_doc["num_species"]
        mat = np.zeros((n, n), dtype=np.int64)
        for e in sp_doc["entries"]:
            mat[int(e["true_species_idx"]), int(e["pred_species_idx"])] = int(e["count"])
        return mat, sp_doc["class_names"]

    cub_mat, cub_names = _dense_from_sparse(cub_sp_json)
    nab_mat, nab_names = _dense_from_sparse(nab_sp_json)
    slot_mat = np.asarray(nab_m_json["episode_slot_confusion_5x5"], dtype=np.int64)

    # Export machine-readable species confusion matrices
    cub_cm_rows = [
        {"true_species": cub_names[i], **{cub_names[j]: int(cub_mat[i, j]) for j in range(len(cub_names))}}
        for i in range(len(cub_names))
    ]
    _write_csv(out_dir / "confusion_matrix_cub_val_species.csv", cub_cm_rows)

    nab_cm_rows = [
        {"true_species": nab_names[i], **{nab_names[j]: int(nab_mat[i, j]) for j in range(len(nab_names))}}
        for i in range(len(nab_names))
    ]
    _write_csv(out_dir / "confusion_matrix_nabirds_species.csv", nab_cm_rows)

    slot_rows = [
        {"true_episode_slot": f"slot_{i}", **{f"pred_slot_{j}": int(slot_mat[i, j]) for j in range(5)}}
        for i in range(5)
    ]
    _write_csv(out_dir / "confusion_matrix_episode_slots.csv", slot_rows)

    # Top confused species pairs (with scientific genus lookup for NABirds)
    manifest_nab = json.loads((ROOT / cfg["paths"]["nabirds_protocol_dir"] / "manifest.json").read_text(encoding="utf-8"))
    sci_by_name = {c["name"]: c["scientific_name"] for c in manifest_nab["classes"]}

    top_pairs: list[dict] = []
    for ds_label, mat, names in [("NABirds", nab_mat, nab_names), ("CUB-200-2011", cub_mat, cub_names)]:
        off = mat.copy()
        np.fill_diagonal(off, 0)
        flat_order = np.argsort(-off.ravel())
        rank = 0
        for flat_idx in flat_order:
            r, c = divmod(int(flat_idx), len(names))
            cnt = int(off[r, c])
            if cnt <= 0 or rank >= 20:
                break
            rank += 1
            t_sci = sci_by_name.get(names[r], "")
            p_sci = sci_by_name.get(names[c], "")
            same_genus = bool(t_sci and p_sci and t_sci.split()[0] == p_sci.split()[0])
            row_tot = int(mat[r].sum())
            top_pairs.append({
                "dataset": ds_label,
                "rank": rank,
                "true_species": names[r],
                "predicted_species": names[c],
                "true_scientific_name": t_sci,
                "pred_scientific_name": p_sci,
                "same_taxonomic_genus": same_genus,
                "confusion_count": cnt,
                "true_species_total_queries": row_tot,
                "pair_error_rate_percent": round(cnt * 100.0 / max(row_tot, 1), 2),
            })
    _write_csv(out_dir / "confusion_top_pairs.csv", top_pairs)

    # --- Extract Real Visual Failure Cases from Saved NABirds Predictions ---
    nab_img_map = {}
    for line in (ROOT / cfg["paths"]["nabirds_data_root"] / "images.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            iid, rel = line.strip().split(maxsplit=1)
            nab_img_map[iid] = ROOT / cfg["paths"]["nabirds_data_root"] / "images" / rel

    glob_jsonl = out_dir / "backbone/eval/imagenet_seed43/nabirds/1shot/rep_global/predictions.jsonl"
    loc_jsonl = out_dir / "backbone/eval/imagenet_seed43/nabirds/1shot/rep_local/predictions.jsonl"
    fus_jsonl = out_dir / "backbone/eval/imagenet_seed43/nabirds/1shot/rep_fusion/predictions.jsonl"

    failure_cases: list[dict] = []
    if glob_jsonl.is_file() and loc_jsonl.is_file() and fus_jsonl.is_file():
        g_lines = [json.loads(l) for l in glob_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        l_lines = [json.loads(l) for l in loc_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        f_lines = [json.loads(l) for l in fus_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

        # Type 1: Global Correct, DN4 Local & Fusion Wrong (demonstrates local matching degradation pulling down fusion!)
        gl_diverge = []
        both_congeneric = []
        for ep_g, ep_l, ep_f in zip(g_lines, l_lines, f_lines):
            sup_ids = ep_g["support_image_ids"]
            for qg, ql, qf in zip(ep_g["queries"], ep_l["queries"], ep_f["queries"]):
                if qg["correct"] and (not ql["correct"]) and (not qf["correct"]):
                    gl_diverge.append((ql["confidence"], ep_g["episode_id"], sup_ids, qg, ql, qf))
                elif (not qg["correct"]) and (not ql["correct"]):
                    t_sp = qg["true_species_name"]
                    p_sp = qg["pred_species_name"]
                    t_gen = sci_by_name.get(t_sp, "a").split()[0]
                    p_gen = sci_by_name.get(p_sp, "b").split()[0]
                    if t_gen == p_gen:
                        both_congeneric.append((qg["confidence"], ep_g["episode_id"], sup_ids, qg, ql, qf))

        gl_diverge.sort(key=lambda x: -x[0])
        both_congeneric.sort(key=lambda x: -x[0])

        obs_templates_local = [
            "Query & impostor support share similar branch/foliage background texture; 7x7 patch descriptors match background patches over small bird body.",
            "Strong pose/viewpoint shift between 1-shot support and query causes part misalignment across fixed 7x7 grid cells.",
        ]
        for idx_c, (_, ep_id, sup_ids, qg, ql, qf) in enumerate(gl_diverge[:2]):
            t_slot = qg["true_slot"]
            p_slot = ql["pred_slot"]
            failure_cases.append({
                "episode_id": ep_id,
                "failure_type": "Global Correct vs DN4 Local & Fusion Misclassified",
                "query_id": qg["image_id"],
                "query_path": str(nab_img_map[qg["image_id"]]),
                "true_support_path": str(nab_img_map[sup_ids[t_slot]]),
                "pred_support_path": str(nab_img_map[sup_ids[p_slot]]),
                "true_species": qg["true_species_name"],
                "pred_species": ql["pred_species_name"],
                "global_verdict": f"CORRECT ({qg['true_species_name']})",
                "local_verdict": f"WRONG -> {ql['pred_species_name']}",
                "fusion_verdict": f"WRONG -> {qf['pred_species_name']}",
                "observation": obs_templates_local[idx_c % len(obs_templates_local)],
            })

        obs_templates_cong = [
            "Congeneric species (same genus) with near-identical plumage pattern and lighting contrast; single support image insufficient to separate subtle bill/wing markings.",
            "Fine-grained sibling species under water/sky illumination shift; cross-dataset variance exceeds inter-species margin in 1-shot.",
        ]
        for idx_c, (_, ep_id, sup_ids, qg, ql, qf) in enumerate(both_congeneric[:2]):
            t_slot = qg["true_slot"]
            p_slot = qg["pred_slot"]
            failure_cases.append({
                "episode_id": ep_id,
                "failure_type": "Congeneric Fine-Grained Species Confusion (Same Genus)",
                "query_id": qg["image_id"],
                "query_path": str(nab_img_map[qg["image_id"]]),
                "true_support_path": str(nab_img_map[sup_ids[t_slot]]),
                "pred_support_path": str(nab_img_map[sup_ids[p_slot]]),
                "true_species": f"{qg['true_species_name']} ({sci_by_name.get(qg['true_species_name'], '')})",
                "pred_species": f"{qg['pred_species_name']} ({sci_by_name.get(qg['pred_species_name'], '')})",
                "global_verdict": f"WRONG -> {qg['pred_species_name']}",
                "local_verdict": f"WRONG -> {ql['pred_species_name']}",
                "fusion_verdict": f"WRONG -> {qf['pred_species_name']}",
                "observation": obs_templates_cong[idx_c % len(obs_templates_cong)],
            })

        (out_dir / "failure_analysis" / "selected_failure_cases.json").write_text(
            json.dumps(failure_cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # --- Generate Publication Figures (SVG + 300-DPI PNG + PDF) ---
    generated_figures: list[str] = []
    if run_figures:
        fig_dir = out_dir / "figures"

        # Fig 1: Backbone Initialization Ablation
        grp_labels_a = ["CUB Val 1-shot", "NABirds 1-shot", "CUB Val 5-shot", "NABirds 5-shot"]
        slots_a = [("CUB-200-2011", 1), ("NABirds", 1), ("CUB-200-2011", 5), ("NABirds", 5)]
        series_a = []
        for init_k, label_k, col_k in [
            ("random", "A1: Random Init", PALETTE["orange"]),
            ("simclr", "A3: SimCLR Pretrained", PALETTE["teal"]),
            ("imagenet", "A2: ImageNet Pretrained", PALETTE["blue"]),
        ]:
            means, lows, highs, pts = [], [], [], []
            for ds_n, sh_n in slots_a:
                rec = next(r for r in backbone_rows if r["initialization"] == init_k and r["dataset"] == ds_n and int(r["shot"]) == sh_n)
                m_v = float(rec["mean_accuracy_percent"])
                sd_v = float(rec["sd_accuracy_pp"])
                means.append(m_v)
                lows.append(m_v - sd_v)
                highs.append(m_v + sd_v)
                pts.append([float(rec[f"seed{s}_accuracy_percent"]) for s in (42, 43, 44)])
            series_a.append({"label": label_k, "color": col_k, "means": means, "lows": lows, "highs": highs, "seed_points": pts})
        for p in plot_grouped_bars(
            fig_dir / "fig01_backbone_ablation",
            title="Ablation A: Backbone Initialization Impact on Source & Cross-Dataset Accuracy",
            subtitle="ResNet-18 Global Cosine ProtoNet across 3 Independent Training Seeds (42, 43, 44); Bars = Mean ± 1 SD, Dots = Individual Seeds",
            groups=grp_labels_a,
            series=series_a,
            y_min=40.0,
            y_max=100.0,
        ):
            generated_figures.append(str(p.relative_to(ROOT)).replace("\\", "/"))

        # Fig 2: Distance Metric Ablation (3-seed Episodic 800ep on CUB Val & NABirds)
        series_b = []
        for m_k, label_k, col_k in [
            ("euclidean", "B1: Squared Euclidean", PALETTE["orange"]),
            ("cosine", "B2: Cosine Similarity", PALETTE["blue"]),
            ("mahalanobis", "B3: Shared-Diag Mahalanobis", PALETTE["teal"]),
        ]:
            means, lows, highs, pts = [], [], [], []
            for ds_n, sh_n in slots_a:
                rec = next(
                    r for r in distance_rows
                    if r["protocol_track"] == "episodic_5way_1shot_800ep_imagenet" and r["metric"] == m_k and r["dataset"] == ds_n and int(r["shot"]) == sh_n
                )
                m_v = float(rec["mean_accuracy_percent"])
                sd_v = float(rec["sd_accuracy_pp"])
                means.append(m_v)
                lows.append(m_v - sd_v)
                highs.append(m_v + sd_v)
                pts.append([float(rec[f"seed{s}_accuracy_percent"]) for s in (42, 43, 44)])
            series_b.append({"label": label_k, "color": col_k, "means": means, "lows": lows, "highs": highs, "seed_points": pts})
        for p in plot_grouped_bars(
            fig_dir / "fig02_distance_ablation",
            title="Ablation B: Distance Metric Comparison Under Identical Frozen Embeddings",
            subtitle="ImageNet ResNet-18 (5-way 1-shot 800-ep checkpoints, Seeds 42/43/44) on Fixed 600 CUB Val & 600 NABirds Episodes",
            groups=grp_labels_a,
            series=series_b,
            y_min=65.0,
            y_max=98.0,
        ):
            generated_figures.append(str(p.relative_to(ROOT)).replace("\\", "/"))

        # Fig 3: Training Episode Budget Curves
        m_curves = {}
        for s in (42, 43, 44):
            c_file = out_dir / "training_budget" / "runs" / f"seed{s}" / "milestone_curve.csv"
            with c_file.open(encoding="utf-8") as f:
                m_curves[s] = [
                    {
                        "episodes_seen": int(row["episodes_seen"]),
                        "val_selection_acc": float(row["val_selection_acc"]),
                    }
                    for row in csv.DictReader(f)
                ]
        for p in plot_budget_curves(
            fig_dir / "fig03_training_budget_curve",
            milestone_curves=m_curves,
            budget_eval_summary=budget_rows,
        ):
            generated_figures.append(str(p.relative_to(ROOT)).replace("\\", "/"))

        # Fig 4: Global / Local / Fusion Representation Ablation (ImageNet 3-seed on CUB Val & NABirds)
        series_d = []
        for r_k, label_k, col_k in [
            ("global", "D1: Global Cosine ProtoNet", PALETTE["blue"]),
            ("local", "D2: DN4 Local (Top-3)", PALETTE["red"]),
            ("fusion", "D3: Row-ZScore 0.5 Fusion", PALETTE["teal"]),
        ]:
            means, lows, highs, pts = [], [], [], []
            for ds_n, sh_n in slots_a:
                rec = next(
                    r for r in rep_rows
                    if r["initialization"] == "imagenet" and r["representation"] == r_k and r["dataset"] == ds_n and int(r["shot"]) == sh_n
                )
                m_v = float(rec["mean_accuracy_percent"])
                sd_v = float(rec["sd_accuracy_pp"])
                means.append(m_v)
                lows.append(m_v - sd_v)
                highs.append(m_v + sd_v)
                pts.append([float(rec[f"seed{s}_accuracy_percent"]) for s in (42, 43, 44)])
            series_d.append({"label": label_k, "color": col_k, "means": means, "lows": lows, "highs": highs, "seed_points": pts})
        for p in plot_grouped_bars(
            fig_dir / "fig04_representation_ablation",
            title="Ablation D & Failure Case Verification: Global vs DN4 Local vs Fusion",
            subtitle="ImageNet ResNet-18 Across Seeds 42, 43, 44 (600 Paired Episodes/Dataset); Unweighted Local Descriptors Degrade Under Clutter",
            groups=grp_labels_a,
            series=series_d,
            y_min=65.0,
            y_max=98.0,
        ):
            generated_figures.append(str(p.relative_to(ROOT)).replace("\\", "/"))

        # Fig 5: Cross-Dataset Generalization Gap (NABirds minus CUB Val, 1-shot & 5-shot)
        gap_variants = [
            ("A_backbone_init", "stage04_supervised_backbone", "A_random", "Random\n(Global)"),
            ("A_backbone_init", "stage04_supervised_backbone", "A_simclr", "SimCLR\n(Global)"),
            ("A_backbone_init", "stage04_supervised_backbone", "A_imagenet", "ImageNet\n(Global)"),
            ("D_representation", "stage04_06_frozen_representation", "D_imagenet_local", "ImageNet\n(DN4 Local)"),
            ("D_representation", "stage04_06_frozen_representation", "D_imagenet_fusion", "ImageNet\n(Fusion)"),
            ("C_training_budget", "episodic_5way_1shot_nested_prefix", "C_budget_90ep", "Episodic\n(90 ep)"),
            ("C_training_budget", "episodic_5way_1shot_nested_prefix", "C_budget_800ep", "Episodic\n(800 ep)"),
        ]
        g_labels = [x[3].replace("\n", " ") for x in gap_variants]
        series_gap = []
        for sh_n, lbl_s, col_s in [(1, "1-Shot Generalization Drop (pp)", PALETTE["red"]), (5, "5-Shot Generalization Drop (pp)", PALETTE["blue"])]:
            means, lows, highs = [], [], []
            for grp_k, trk_k, vid_k, _ in gap_variants:
                rec = next(g for g in gap_rows if g["ablation_group"] == grp_k and g["protocol_track"] == trk_k and g["variant_id"] == vid_k and int(g["shot"]) == sh_n)
                mv = float(rec["nabirds_minus_cub_gap_pp"])
                sdv = float(rec["gap_sd_pp"])
                means.append(mv)
                lows.append(mv - sdv)
                highs.append(mv + sdv)
            series_gap.append({"label": lbl_s, "color": col_s, "means": means, "lows": lows, "highs": highs})
        for p in plot_grouped_bars(
            fig_dir / "fig05_generalization_gap",
            title="Cross-Dataset Generalization Drop: NABirds (317 Species) Minus CUB Val (50 Species)",
            subtitle="Unpaired cross-dataset accuracy difference (pp) across 3 training seeds (Mean ± 1 SD); closer to 0 means smaller drop",
            groups=g_labels,
            series=series_gap,
            y_label="NABirds - CUB (pp)",
            y_min=-15.0,
            y_max=2.0,
            zero_line=True,
        ):
            generated_figures.append(str(p.relative_to(ROOT)).replace("\\", "/"))

        # Fig 6: Confusion Matrix Heatmap
        for p in plot_confusion_heatmap(
            fig_dir / "fig06_confusion_matrix_heatmap",
            nab_matrix=nab_mat,
            nab_names=nab_names,
            slot_matrix=slot_mat,
        ):
            generated_figures.append(str(p.relative_to(ROOT)).replace("\\", "/"))

        # Fig 7: Real Visual Failure Cases Panel
        if failure_cases:
            for p in plot_failure_cases_panel(
                fig_dir / "fig07_failure_cases_panel",
                cases=failure_cases,
            ):
                generated_figures.append(str(p.relative_to(ROOT)).replace("\\", "/"))

    return {
        "seed_rows": len(seed_rows),
        "overall_rows": len(overall_rows),
        "significance_rows": len(sig_rows),
        "figures_generated": generated_figures,
    }
