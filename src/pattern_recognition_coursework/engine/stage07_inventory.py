"""Build Stage 07 ablation gap & reuse inventory across Stage 04-06 and historical runs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

INVENTORY_FIELDS = [
    "experiment_id",
    "ablation_group",
    "dataset",
    "split",
    "model",
    "initialization",
    "metric",
    "shot",
    "training_seed",
    "evaluation_seed",
    "training_episodes",
    "evaluation_episodes",
    "checkpoint_path",
    "checkpoint_sha256",
    "result_path",
    "protocol_version",
    "evidence_status",
    "reusable",
    "missing_reason",
]


def _sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stage04_ckpt_info(init_name: str) -> tuple[str, str]:
    mapping = {
        "imagenet": "outputs/stage04_training/supervised_imagenet_seed42_server_bs128_fresh/checkpoints/backbone_best.pth.json",
        "random": "outputs/stage04_training/supervised_random_seed42_bs128/checkpoints/backbone_best.pth.json",
        "simclr": "outputs/stage04_training/supervised_simclr_seed42_bs128/checkpoints/backbone_best.pth.json",
    }
    meta_path = ROOT / mapping[init_name]
    if meta_path.is_file():
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return mapping[init_name].replace(".json", ""), data.get("source_sha256", "")
    return "", ""


def build_experiment_inventory(output_csv: Path | None = None) -> list[dict]:
    rows: list[dict] = []

    # 1. Ablation A: Backbone & Initialization (Random, ImageNet, SimCLR) on CUB Val & NABirds
    for init_name in ("random", "imagenet", "simclr"):
        ckpt_rel, ckpt_sha = _stage04_ckpt_info(init_name)
        for seed in (42, 43, 44):
            for shot in (1, 5):
                if seed == 42:
                    cub_res = f"outputs/stage05_protonet/distance_comparison_seed42_600/{init_name}/cosine/{shot}shot/metrics.json"
                    rows.append({
                        "experiment_id": f"A_{init_name}_cub_val_{shot}shot_seed{seed}",
                        "ablation_group": "A_backbone_init",
                        "dataset": "CUB-200-2011",
                        "split": "cub_clean_v1_val",
                        "model": "protonet_global_stage04_supervised",
                        "initialization": init_name,
                        "metric": "cosine",
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_seed": 42,
                        "training_episodes": "50_supervised_epochs(2350_steps)",
                        "evaluation_episodes": 600,
                        "checkpoint_path": ckpt_rel,
                        "checkpoint_sha256": ckpt_sha,
                        "result_path": cub_res,
                        "protocol_version": "stage04_05_supervised_cub_clean_v1",
                        "evidence_status": "REUSE",
                        "reusable": "true",
                        "missing_reason": "none_has_acc_macro_f1_nll_ece",
                    })
                    nab_res = f"outputs/stage06_nabirds/full_seed42_600_cuda/{init_name}/{shot}shot/global_episodes.csv"
                    rows.append({
                        "experiment_id": f"A_{init_name}_nabirds_{shot}shot_seed{seed}",
                        "ablation_group": "A_backbone_init",
                        "dataset": "NABirds",
                        "split": "official_test_auto_screened_317sp",
                        "model": "protonet_global_stage04_supervised",
                        "initialization": init_name,
                        "metric": "cosine",
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_seed": 42,
                        "training_episodes": "50_supervised_epochs(2350_steps)",
                        "evaluation_episodes": 600,
                        "checkpoint_path": ckpt_rel,
                        "checkpoint_sha256": ckpt_sha,
                        "result_path": nab_res,
                        "protocol_version": "nabirds-auto-conservative-ebird2026-officialtest-v1",
                        "evidence_status": "REUSE",
                        "reusable": "true",
                        "missing_reason": "acc_ci_complete;predictions_jsonl_gitignored_for_seed42_f1",
                    })
                else:
                    stage07_ckpt = ROOT / f"outputs/stage07_ablation/backbone/runs/supervised_{init_name}_seed{seed}/checkpoints/best.pth"
                    cub_res_p = ROOT / f"outputs/stage07_ablation/backbone/eval/{init_name}_seed{seed}/cub_val/{shot}shot/cosine_metrics.json"
                    nab_res_p = ROOT / f"outputs/stage07_ablation/backbone/eval/{init_name}_seed{seed}/nabirds/{shot}shot/cosine_metrics.json"
                    status_cub = "REUSE" if cub_res_p.is_file() else ("EVALUATE" if stage07_ckpt.is_file() else "TRAIN")
                    status_nab = "REUSE" if nab_res_p.is_file() else ("EVALUATE" if stage07_ckpt.is_file() else "TRAIN")
                    sha_val = _sha256(stage07_ckpt)
                    rows.append({
                        "experiment_id": f"A_{init_name}_cub_val_{shot}shot_seed{seed}",
                        "ablation_group": "A_backbone_init",
                        "dataset": "CUB-200-2011",
                        "split": "cub_clean_v1_val",
                        "model": "protonet_global_stage04_supervised",
                        "initialization": init_name,
                        "metric": "cosine",
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_seed": 42,
                        "training_episodes": "50_supervised_epochs(2350_steps)",
                        "evaluation_episodes": 600,
                        "checkpoint_path": str(stage07_ckpt.relative_to(ROOT)).replace("\\", "/") if stage07_ckpt.is_file() else "",
                        "checkpoint_sha256": sha_val,
                        "result_path": str(cub_res_p.relative_to(ROOT)).replace("\\", "/") if cub_res_p.is_file() else "",
                        "protocol_version": "stage04_05_supervised_cub_clean_v1",
                        "evidence_status": status_cub,
                        "reusable": "true" if status_cub == "REUSE" else "false",
                        "missing_reason": "" if status_cub == "REUSE" else f"stage04_only_ran_seed42;missing_training_seed_{seed}",
                    })
                    rows.append({
                        "experiment_id": f"A_{init_name}_nabirds_{shot}shot_seed{seed}",
                        "ablation_group": "A_backbone_init",
                        "dataset": "NABirds",
                        "split": "official_test_auto_screened_317sp",
                        "model": "protonet_global_stage04_supervised",
                        "initialization": init_name,
                        "metric": "cosine",
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_seed": 42,
                        "training_episodes": "50_supervised_epochs(2350_steps)",
                        "evaluation_episodes": 600,
                        "checkpoint_path": str(stage07_ckpt.relative_to(ROOT)).replace("\\", "/") if stage07_ckpt.is_file() else "",
                        "checkpoint_sha256": sha_val,
                        "result_path": str(nab_res_p.relative_to(ROOT)).replace("\\", "/") if nab_res_p.is_file() else "",
                        "protocol_version": "nabirds-auto-conservative-ebird2026-officialtest-v1",
                        "evidence_status": status_nab,
                        "reusable": "true" if status_nab == "REUSE" else "false",
                        "missing_reason": "" if status_nab == "REUSE" else f"stage04_only_ran_seed42;missing_training_seed_{seed}",
                    })

    # 2. Ablation B: Distance Metric (Euclidean, Cosine, Shared-Diag Mahalanobis)
    ckpt_rel_im, ckpt_sha_im = _stage04_ckpt_info("imagenet")
    for metric in ("euclidean", "cosine", "mahalanobis"):
        for seed in (42, 43, 44):
            for shot in (1, 5):
                if seed == 42:
                    cub_path = (
                        f"outputs/stage05_protonet/episodic_eval_seed42_600/imagenet/{shot}shot/metrics.json"
                        if metric == "euclidean"
                        else f"outputs/stage05_protonet/distance_comparison_seed42_600/imagenet/{metric}/{shot}shot/metrics.json"
                    )
                    rows.append({
                        "experiment_id": f"B_stage04_imagenet_{metric}_cub_val_{shot}shot_seed42",
                        "ablation_group": "B_distance_metric",
                        "dataset": "CUB-200-2011",
                        "split": "cub_clean_v1_val",
                        "model": "protonet_global_stage04_supervised",
                        "initialization": "imagenet",
                        "metric": metric,
                        "shot": shot,
                        "training_seed": 42,
                        "evaluation_seed": 42,
                        "training_episodes": "50_supervised_epochs(2350_steps)",
                        "evaluation_episodes": 600,
                        "checkpoint_path": ckpt_rel_im,
                        "checkpoint_sha256": ckpt_sha_im,
                        "result_path": cub_path,
                        "protocol_version": "stage05_distance_comparison_v1",
                        "evidence_status": "REUSE",
                        "reusable": "true",
                        "missing_reason": "none_has_acc_macro_f1_nll_ece",
                    })
                    if metric == "cosine":
                        rows.append({
                            "experiment_id": f"B_stage04_imagenet_{metric}_nabirds_{shot}shot_seed42",
                            "ablation_group": "B_distance_metric",
                            "dataset": "NABirds",
                            "split": "official_test_auto_screened_317sp",
                            "model": "protonet_global_stage04_supervised",
                            "initialization": "imagenet",
                            "metric": metric,
                            "shot": shot,
                            "training_seed": 42,
                            "evaluation_seed": 42,
                            "training_episodes": "50_supervised_epochs(2350_steps)",
                            "evaluation_episodes": 600,
                            "checkpoint_path": ckpt_rel_im,
                            "checkpoint_sha256": ckpt_sha_im,
                            "result_path": f"outputs/stage06_nabirds/full_seed42_600_cuda/imagenet/{shot}shot/global_episodes.csv",
                            "protocol_version": "nabirds-auto-conservative-ebird2026-officialtest-v1",
                            "evidence_status": "REUSE",
                            "reusable": "true",
                            "missing_reason": "acc_ci_complete;seed42_pth_gitignored",
                        })
                else:
                    stage07_ckpt = ROOT / f"outputs/stage07_ablation/backbone/runs/supervised_imagenet_seed{seed}/checkpoints/best.pth"
                    for ds_key, ds_name, split_name in [
                        ("cub_val", "CUB-200-2011", "cub_clean_v1_val"),
                        ("nabirds", "NABirds", "official_test_auto_screened_317sp"),
                    ]:
                        res_p = ROOT / f"outputs/stage07_ablation/backbone/eval/imagenet_seed{seed}/{ds_key}/{shot}shot/{metric}_metrics.json"
                        st = "REUSE" if res_p.is_file() else ("EVALUATE" if stage07_ckpt.is_file() else "TRAIN")
                        rows.append({
                            "experiment_id": f"B_stage04_imagenet_{metric}_{ds_key}_{shot}shot_seed{seed}",
                            "ablation_group": "B_distance_metric",
                            "dataset": ds_name,
                            "split": split_name,
                            "model": "protonet_global_stage04_supervised",
                            "initialization": "imagenet",
                            "metric": metric,
                            "shot": shot,
                            "training_seed": seed,
                            "evaluation_seed": 42,
                            "training_episodes": "50_supervised_epochs(2350_steps)",
                            "evaluation_episodes": 600,
                            "checkpoint_path": str(stage07_ckpt.relative_to(ROOT)).replace("\\", "/") if stage07_ckpt.is_file() else "",
                            "checkpoint_sha256": _sha256(stage07_ckpt),
                            "result_path": str(res_p.relative_to(ROOT)).replace("\\", "/") if res_p.is_file() else "",
                            "protocol_version": "stage07_frozen_feature_distance_v1",
                            "evidence_status": st,
                            "reusable": "true" if st == "REUSE" else "false",
                            "missing_reason": "" if st == "REUSE" else f"needs_seed{seed}_checkpoint_and_{metric}_eval",
                        })
                # Also 3-seed 5-way 1-shot episodic ProtoNet distance evaluation (all 3 seeds 42,43,44 on both CUB & NABirds)
                ep_ckpt = ROOT / f"outputs/stage07_ablation/training_budget/runs/seed{seed}/checkpoints/best_800ep.pt"
                for ds_key, ds_name, split_name in [
                    ("cub_val", "CUB-200-2011", "cub_clean_v1_val"),
                    ("nabirds", "NABirds", "official_test_auto_screened_317sp"),
                ]:
                    res_p = ROOT / f"outputs/stage07_ablation/distance/episodic_800ep_seed{seed}/{ds_key}/{shot}shot/{metric}_metrics.json"
                    st = "REUSE" if res_p.is_file() else ("EVALUATE" if ep_ckpt.is_file() else "TRAIN")
                    rows.append({
                        "experiment_id": f"B_episodic800_imagenet_{metric}_{ds_key}_{shot}shot_seed{seed}",
                        "ablation_group": "B_distance_metric",
                        "dataset": ds_name,
                        "split": split_name,
                        "model": "protonet_5way_1shot_adapter_800ep",
                        "initialization": "imagenet",
                        "metric": metric,
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_seed": 42,
                        "training_episodes": 800,
                        "evaluation_episodes": 600,
                        "checkpoint_path": str(ep_ckpt.relative_to(ROOT)).replace("\\", "/") if ep_ckpt.is_file() else "",
                        "checkpoint_sha256": _sha256(ep_ckpt),
                        "result_path": str(res_p.relative_to(ROOT)).replace("\\", "/") if res_p.is_file() else "",
                        "protocol_version": "stage07_episodic_distance_3seed_v1",
                        "evidence_status": st,
                        "reusable": "true" if st == "REUSE" else "false",
                        "missing_reason": "" if st == "REUSE" else "needs_3seed_episodic_distance_eval_for_cub_and_nabirds",
                    })

    # 3. Ablation C: Training Episode Budget (0, 90, 400, 800) on 5-way 1-shot ProtoNet
    for budget in (0, 90, 400, 800):
        for seed in (42, 43, 44):
            ckpt_p = (
                ROOT / "data/cache/torch/checkpoints/resnet18-f37072fd.pth"
                if budget == 0
                else ROOT / f"outputs/stage07_ablation/training_budget/runs/seed{seed}/checkpoints/best_{budget}ep.pt"
            )
            for shot in (1, 5):
                for ds_key, ds_name, split_name in [
                    ("cub_val", "CUB-200-2011", "cub_clean_v1_val"),
                    ("nabirds", "NABirds", "official_test_auto_screened_317sp"),
                ]:
                    res_p = ROOT / f"outputs/stage07_ablation/training_budget/eval/budget_{budget}ep_seed{seed}/{ds_key}/{shot}shot/metrics.json"
                    st = "REUSE" if res_p.is_file() else ("EVALUATE" if ckpt_p.is_file() else "TRAIN")
                    rows.append({
                        "experiment_id": f"C_budget{budget}ep_{ds_key}_{shot}shot_seed{seed}",
                        "ablation_group": "C_training_budget",
                        "dataset": ds_name,
                        "split": split_name,
                        "model": "protonet_5way_1shot_cosine_adapter",
                        "initialization": "imagenet",
                        "metric": "cosine",
                        "shot": shot,
                        "training_seed": seed,
                        "evaluation_seed": 42,
                        "training_episodes": budget,
                        "evaluation_episodes": 600,
                        "checkpoint_path": str(ckpt_p.relative_to(ROOT)).replace("\\", "/") if ckpt_p.is_file() else "",
                        "checkpoint_sha256": _sha256(ckpt_p),
                        "result_path": str(res_p.relative_to(ROOT)).replace("\\", "/") if res_p.is_file() else "",
                        "protocol_version": "stage07_nested_prefix_budget_v1",
                        "evidence_status": st,
                        "reusable": "true" if st == "REUSE" else "false",
                        "missing_reason": "" if st == "REUSE" else f"missing_controlled_nested_budget_{budget}ep_600ep_eval",
                    })

    # Historical local budget runs (documented so they are never overwritten or falsely mixed)
    for hist_dir, ep_cnt, val_ep in [("cub_study_v1", 90, 30), ("cub_budget_v1", 800, 100)]:
        runs_dir = ROOT / "outputs" / hist_dir / "runs"
        if runs_dir.is_dir():
            for r in sorted(runs_dir.glob("protonet_episodic_5way_1shot_seed*")):
                m_path = r / "metrics.json"
                m_data = json.loads(m_path.read_text(encoding="utf-8"))
                ckpt_file = r / "best.pt"
                rows.append({
                    "experiment_id": f"HIST_{hist_dir}_{r.name}",
                    "ablation_group": "C_historical_reference",
                    "dataset": "CUB-200-2011",
                    "split": "original_splits_val",
                    "model": "protonet_5way_1shot_1query_adapter",
                    "initialization": "imagenet",
                    "metric": "cosine",
                    "shot": 1,
                    "training_seed": m_data.get("seed"),
                    "evaluation_seed": int(m_data.get("seed", 42)) + 10000,
                    "training_episodes": ep_cnt,
                    "evaluation_episodes": val_ep,
                    "checkpoint_path": str(ckpt_file.relative_to(ROOT)).replace("\\", "/"),
                    "checkpoint_sha256": _sha256(ckpt_file),
                    "result_path": str(m_path.relative_to(ROOT)).replace("\\", "/"),
                    "protocol_version": f"historical_{hist_dir}_nquery1_temp1",
                    "evidence_status": "REUSE",
                    "reusable": "true",
                    "missing_reason": "historical_cub_val_only;different_selection_ep_and_no_400ep_or_nabirds",
                })

    # 4. Ablation D: Representation (Global, Local, Fusion) across Random, ImageNet, SimCLR
    for init_name in ("random", "imagenet", "simclr"):
        ckpt_rel, ckpt_sha = _stage04_ckpt_info(init_name)
        for rep in ("global", "local", "fusion"):
            for seed in (42, 43, 44):
                for shot in (1, 5):
                    if seed == 42:
                        cub_csv = f"outputs/stage05_protonet/representation_full_seed42_600_cuda/{init_name}/{shot}shot/{rep}_episodes.csv"
                        nab_csv = f"outputs/stage06_nabirds/full_seed42_600_cuda/{init_name}/{shot}shot/{rep}_episodes.csv"
                        rows.append({
                            "experiment_id": f"D_{init_name}_{rep}_cub_val_{shot}shot_seed42",
                            "ablation_group": "D_representation",
                            "dataset": "CUB-200-2011",
                            "split": "cub_clean_v1_val",
                            "model": f"stage05_{rep}",
                            "initialization": init_name,
                            "metric": "cosine_or_top3_zscore_fusion0.5",
                            "shot": shot,
                            "training_seed": 42,
                            "evaluation_seed": 42,
                            "training_episodes": "50_supervised_epochs(2350_steps)",
                            "evaluation_episodes": 600,
                            "checkpoint_path": ckpt_rel,
                            "checkpoint_sha256": ckpt_sha,
                            "result_path": cub_csv,
                            "protocol_version": "stage05_representation_v1",
                            "evidence_status": "REUSE",
                            "reusable": "true",
                            "missing_reason": "acc_ci_paired_complete",
                        })
                        rows.append({
                            "experiment_id": f"D_{init_name}_{rep}_nabirds_{shot}shot_seed42",
                            "ablation_group": "D_representation",
                            "dataset": "NABirds",
                            "split": "official_test_auto_screened_317sp",
                            "model": f"stage06_{rep}",
                            "initialization": init_name,
                            "metric": "cosine_or_top3_zscore_fusion0.5",
                            "shot": shot,
                            "training_seed": 42,
                            "evaluation_seed": 42,
                            "training_episodes": "50_supervised_epochs(2350_steps)",
                            "evaluation_episodes": 600,
                            "checkpoint_path": ckpt_rel,
                            "checkpoint_sha256": ckpt_sha,
                            "result_path": nab_csv,
                            "protocol_version": "nabirds-auto-conservative-ebird2026-officialtest-v1",
                            "evidence_status": "REUSE",
                            "reusable": "true",
                            "missing_reason": "acc_ci_paired_complete",
                        })
                    else:
                        stage07_ckpt = ROOT / f"outputs/stage07_ablation/backbone/runs/supervised_{init_name}_seed{seed}/checkpoints/best.pth"
                        for ds_key, ds_name, split_name in [
                            ("cub_val", "CUB-200-2011", "cub_clean_v1_val"),
                            ("nabirds", "NABirds", "official_test_auto_screened_317sp"),
                        ]:
                            res_p = ROOT / f"outputs/stage07_ablation/backbone/eval/{init_name}_seed{seed}/{ds_key}/{shot}shot/rep_{rep}_metrics.json"
                            st = "REUSE" if res_p.is_file() else ("EVALUATE" if stage07_ckpt.is_file() else "TRAIN")
                            rows.append({
                                "experiment_id": f"D_{init_name}_{rep}_{ds_key}_{shot}shot_seed{seed}",
                                "ablation_group": "D_representation",
                                "dataset": ds_name,
                                "split": split_name,
                                "model": f"stage07_{rep}",
                                "initialization": init_name,
                                "metric": "cosine_or_top3_zscore_fusion0.5",
                                "shot": shot,
                                "training_seed": seed,
                                "evaluation_seed": 42,
                                "training_episodes": "50_supervised_epochs(2350_steps)",
                                "evaluation_episodes": 600,
                                "checkpoint_path": str(stage07_ckpt.relative_to(ROOT)).replace("\\", "/") if stage07_ckpt.is_file() else "",
                                "checkpoint_sha256": _sha256(stage07_ckpt),
                                "result_path": str(res_p.relative_to(ROOT)).replace("\\", "/") if res_p.is_file() else "",
                                "protocol_version": "stage07_representation_3seed_v1",
                                "evidence_status": st,
                                "reusable": "true" if st == "REUSE" else "false",
                                "missing_reason": "" if st == "REUSE" else f"needs_seed{seed}_representation_eval",
                            })

    # Supplementary local DN4 unified v2 summary reference
    dn4_summary = ROOT / "outputs/cub_dn4_unified_v2/unified_training_overall_summary.csv"
    if dn4_summary.is_file():
        rows.append({
            "experiment_id": "SUPP_local_dn4_unified_v2_8models_3seeds",
            "ablation_group": "D_supplementary_local_dn4",
            "dataset": "CUB-200-2011",
            "split": "original_splits_val_confirmation",
            "model": "M1_M2a_M2b_M2c_M2d_M3a_M3b_M3c",
            "initialization": "imagenet",
            "metric": "cosine_and_support_norm_gated_dn4",
            "shot": "1_and_5",
            "training_seed": "42;43;44",
            "evaluation_seed": "20042;20043;20044",
            "training_episodes": 120,
            "evaluation_episodes": 90,
            "checkpoint_path": "outputs/cub_dn4_unified_v2/runs/*/best.pt",
            "checkpoint_sha256": "48_verified_checkpoints",
            "result_path": "outputs/cub_dn4_unified_v2/unified_training_overall_summary.csv",
            "protocol_version": "cub_dn4_unified_training_v2",
            "evidence_status": "REUSE",
            "reusable": "true",
            "missing_reason": "supplementary_cub_val_ablation_preserved_separately",
        })

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=INVENTORY_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    out = ROOT / "outputs/stage07_ablation/experiment_inventory.csv"
    items = build_experiment_inventory(out)
    from collections import Counter
    counts = Counter(r["evidence_status"] for r in items)
    print(f"Wrote {len(items)} rows to {out}: {dict(counts)}")
