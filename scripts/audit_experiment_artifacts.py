"""Audit script for experimental artifacts, checkpoints, and statistical consistency.

Strict constraints:
1. NEVER touches CUB test or NABirds.
2. Audits all output directories: cub_dn4_fusion_v1, cub_dn4_diagnostics_v2, cub_dn4_unified_v2.
3. Checks checkpoint integrity (all 48 best.pt weights).
4. Re-computes metrics directly from episode CSVs to verify summary tables.
5. Re-evaluates model rankings, paired differences, and confidence intervals.
6. Emits structured JSON audit report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch


def recompute_statistics(episode_csv_path: Path) -> dict:
    """Recomputes mean, std, 95% CI, and paired differences directly from episode rows."""
    with open(episode_csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Group by (plan_split, shot, model_id, seed)
    grouped = defaultdict(list)
    for r in rows:
        key = (r["plan_split"], int(r["shot"]), r["model_id"], int(r["seed"]))
        grouped[key].append(float(r["accuracy"]))

    # Seed-level accuracy
    seed_accs = {}
    for (plan_split, shot, model_id, seed), acc_list in grouped.items():
        seed_accs[(plan_split, shot, model_id, seed)] = float(np.mean(acc_list))

    # Overall model level across seeds
    model_keys = sorted(list(set((k[0], k[1], k[2]) for k in seed_accs.keys())))
    model_summary = {}

    for plan_split, shot, model_id in model_keys:
        accs = [seed_accs[(plan_split, shot, model_id, s)] for s in (42, 43, 44)]
        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs, ddof=1))
        # Student-t for n=3 (df=2), t_crit = 4.3027
        t_crit = 4.3027
        ci_half = t_crit * (std_acc / math.sqrt(3))

        model_summary[(plan_split, shot, model_id)] = {
            "seed_accs": accs,
            "mean_acc": mean_acc,
            "std_acc": std_acc,
            "ci95_low": mean_acc - ci_half,
            "ci95_high": mean_acc + ci_half
        }

    # Compute paired differences vs M1_global_cosine_protonet and vs M2a_dn4_local_baseline
    comparisons = {}
    for plan_split, shot, model_id in model_keys:
        m1_key = (plan_split, shot, "M1_global_cosine_protonet")
        m2a_key = (plan_split, shot, "M2a_dn4_local_baseline")

        res = dict(model_summary[(plan_split, shot, model_id)])
        # Paired vs M1
        if m1_key in model_summary:
            m1_accs = model_summary[m1_key]["seed_accs"]
            paired_diff_m1 = [res["seed_accs"][i] - m1_accs[i] for i in range(3)]
            mean_diff_m1 = float(np.mean(paired_diff_m1))
            std_diff_m1 = float(np.std(paired_diff_m1, ddof=1)) if len(paired_diff_m1) > 1 else 0.0
            ci_diff_m1 = 4.3027 * (std_diff_m1 / math.sqrt(3))
            res["paired_vs_m1"] = {
                "diffs_per_seed": paired_diff_m1,
                "mean_diff": mean_diff_m1,
                "ci95_low": mean_diff_m1 - ci_diff_m1,
                "ci95_high": mean_diff_m1 + ci_diff_m1,
                "ci_contains_zero": (mean_diff_m1 - ci_diff_m1) <= 0 <= (mean_diff_m1 + ci_diff_m1)
            }

        # Paired vs M2a
        if m2a_key in model_summary:
            m2a_accs = model_summary[m2a_key]["seed_accs"]
            paired_diff_m2a = [res["seed_accs"][i] - m2a_accs[i] for i in range(3)]
            mean_diff_m2a = float(np.mean(paired_diff_m2a))
            std_diff_m2a = float(np.std(paired_diff_m2a, ddof=1)) if len(paired_diff_m2a) > 1 else 0.0
            ci_diff_m2a = 4.3027 * (std_diff_m2a / math.sqrt(3))
            res["paired_vs_m2a"] = {
                "diffs_per_seed": paired_diff_m2a,
                "mean_diff": mean_diff_m2a,
                "ci95_low": mean_diff_m2a - ci_diff_m2a,
                "ci95_high": mean_diff_m2a + ci_diff_m2a,
                "ci_contains_zero": (mean_diff_m2a - ci_diff_m2a) <= 0 <= (mean_diff_m2a + ci_diff_m2a)
            }

        comparisons[f"{plan_split}_{shot}shot_{model_id}"] = res

    # Compute rankings per (plan_split, shot)
    rankings = {}
    for plan_split in ("val_selection", "val_confirmation"):
        for shot in (1, 5):
            shot_models = [(m, model_summary[(plan_split, shot, m)]["mean_acc"]) for m in [
                "M1_global_cosine_protonet",
                "M2a_dn4_local_baseline",
                "M2b_dn4_local_norm_weighted",
                "M2c_dn4_local_support_centered",
                "M2d_dn4_local_support_norm_gate",
                "M3a_fusion_baseline_dn4",
                "M3b_fusion_norm_weighted",
                "M3c_fusion_support_norm_gate"
            ] if (plan_split, shot, m) in model_summary]

            shot_models.sort(key=lambda x: x[1], reverse=True)
            rankings[f"{plan_split}_{shot}shot"] = [{"rank": i+1, "model_id": m, "mean_acc": acc} for i, (m, acc) in enumerate(shot_models)]

    return {
        "comparisons": comparisons,
        "rankings": rankings
    }


def audit_artifacts(project_root: Path, output_json: Path) -> dict:
    outputs_dir = project_root / "outputs"

    audit_res = {
        "project_root": str(project_root.as_posix()),
        "phase1_cub_dn4_fusion_v1": {},
        "phase2_cub_dn4_diagnostics_v2": {},
        "phase3_cub_dn4_unified_v2": {},
        "checkpoint_integrity": {},
        "statistical_recheck": {}
    }

    # 1. Phase 1 audit
    p1_dir = outputs_dir / "cub_dn4_fusion_v1"
    if p1_dir.exists():
        p1_files = {f.name: f.stat().st_size for f in p1_dir.iterdir() if f.is_file()}
        audit_res["phase1_cub_dn4_fusion_v1"] = {
            "exists": True,
            "files": p1_files
        }

    # 2. Phase 2 audit
    p2_dir = outputs_dir / "cub_dn4_diagnostics_v2"
    if p2_dir.exists():
        p2_files = {f.name: f.stat().st_size for f in p2_dir.iterdir() if f.is_file()}
        p2_figures = [f.name for f in (p2_dir / "figures").iterdir()] if (p2_dir / "figures").exists() else []
        audit_res["phase2_cub_dn4_diagnostics_v2"] = {
            "exists": True,
            "core_csv_files": p2_files,
            "figures": p2_figures
        }

    # 3. Phase 3 audit & Checkpoint verification
    p3_dir = outputs_dir / "cub_dn4_unified_v2"
    if p3_dir.exists():
        p3_files = {f.name: f.stat().st_size for f in p3_dir.iterdir() if f.is_file()}
        runs_dir = p3_dir / "runs"
        checkpoints = {}
        missing_or_corrupt = []

        if runs_dir.exists():
            for run_dir in runs_dir.iterdir():
                if run_dir.is_dir():
                    pt_file = run_dir / "best.pt"
                    history_file = run_dir / "history.json"
                    metrics_file = run_dir / "metrics.json"

                    if not pt_file.exists():
                        missing_or_corrupt.append(f"{run_dir.name}/best.pt missing")
                        continue

                    # Verify torch load
                    try:
                        state = torch.load(pt_file, map_location="cpu", weights_only=True)
                        keys = list(state.keys()) if isinstance(state, dict) else []
                        checkpoints[run_dir.name] = {
                            "size_bytes": pt_file.stat().st_size,
                            "has_history": history_file.exists(),
                            "has_metrics": metrics_file.exists(),
                            "top_level_keys": keys[:4]
                        }
                    except Exception as e:
                        missing_or_corrupt.append(f"{run_dir.name}/best.pt corrupted: {e}")

        audit_res["phase3_cub_dn4_unified_v2"] = {
            "exists": True,
            "core_csv_files": p3_files,
            "total_runs": len(checkpoints),
            "expected_runs": 48,
            "missing_or_corrupt": missing_or_corrupt
        }
        audit_res["checkpoint_integrity"] = {
            "total_checkpoints_verified": len(checkpoints),
            "all_48_valid": len(checkpoints) == 48 and len(missing_or_corrupt) == 0
        }

        # 4. Statistical recomputation from episode metrics
        ep_csv = p3_dir / "unified_training_episode_metrics.csv"
        if ep_csv.exists():
            stat_res = recompute_statistics(ep_csv)
            audit_res["statistical_recheck"] = stat_res

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(audit_res, f, indent=2, ensure_ascii=False)

    return audit_res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-json", type=Path, default=Path("reports/records/experiment_artifacts_audit_20261109.json"))
    args = parser.parse_args()

    res = audit_artifacts(args.project_root, args.output_json)
    print("Experiment artifacts audit completed successfully.")
    print(f"Verified checkpoints: {res['checkpoint_integrity']['total_checkpoints_verified']} (All valid: {res['checkpoint_integrity']['all_48_valid']})")
    print(f"Output written to: {args.output_json}")

    print("\n--- Model Rankings Recomputed ---")
    for key, rank_list in res["statistical_recheck"].get("rankings", {}).items():
        print(f"\n{key}:")
        for item in rank_list:
            print(f"  Rank {item['rank']}: {item['model_id']} ({item['mean_acc']*100:.2f}%)")


if __name__ == "__main__":
    main()
