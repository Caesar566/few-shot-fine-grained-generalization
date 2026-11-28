"""Unified CLI entry point for Stage 07 ablations, statistical analysis, figures, and acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from pattern_recognition_coursework.engine.stage07_data_and_eval import (
    CUBCleanDataset,
    NABirdsFrozenDataset,
    ROOT,
    enforce_d_drive_environment,
)
from pattern_recognition_coursework.engine.stage07_inventory import build_experiment_inventory
from pattern_recognition_coursework.engine.stage07_trainers import (
    evaluate_supervised_backbone_checkpoint,
    run_ablation_c_and_episodic_distance,
    train_stage07_supervised_seed,
)
from pattern_recognition_coursework.data.cub_dataset import get_cub_transforms


def _ensure_stage07_subdirs(out_dir: Path) -> None:
    for sub in (
        "backbone",
        "distance",
        "training_budget",
        "representation",
        "statistics",
        "failure_analysis",
        "figures",
        "records",
        "tests",
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)


def main(argv=None) -> dict:
    env_map = enforce_d_drive_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage07_ablation.json")
    parser.add_argument(
        "--group",
        choices=[
            "inventory",
            "backbone",
            "distance",
            "training_budget",
            "representation",
            "experiments",
            "statistics",
            "figures",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--init-filter", choices=["random", "imagenet", "simclr"], default=None)
    args = parser.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out_dir = ROOT / cfg["paths"]["output_dir"]
    _ensure_stage07_subdirs(out_dir)

    if args.group == "inventory":
        rows = build_experiment_inventory(out_dir / "experiment_inventory.csv")
        return {"status": "ok", "inventory_rows": len(rows)}

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for Stage 07 but not available")
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    print(f"[Stage 07] Active device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    started = time.perf_counter()

    # Build initial inventory before running
    build_experiment_inventory(out_dir / "experiment_inventory.csv")

    need_exp = args.group in ("backbone", "distance", "training_budget", "representation", "experiments", "all")
    if need_exp:
        cub_root = ROOT / cfg["paths"]["cub_data_root"]
        splits_dir = ROOT / cfg["paths"]["cub_splits_dir"]
        nab_root = ROOT / cfg["paths"]["nabirds_data_root"]
        nab_proto = ROOT / cfg["paths"]["nabirds_protocol_dir"]
        tax_csv = ROOT / cfg["paths"]["taxonomy_csv"]

        cub_train_aug = CUBCleanDataset(
            cub_root,
            splits_dir / "train_images.txt",
            get_cub_transforms(224, is_train=True),
            preload_jpeg_bytes=(args.group in ("backbone", "training_budget", "experiments", "all")),
        )
        cub_train_eval = CUBCleanDataset(
            cub_root, splits_dir / "train_images.txt", get_cub_transforms(224, is_train=False), preload_jpeg_bytes=False
        )
        cub_val = CUBCleanDataset(
            cub_root, splits_dir / "val_images.txt", get_cub_transforms(224, is_train=False), preload_jpeg_bytes=False
        )
        nabirds = NABirdsFrozenDataset(
            nab_root,
            nab_proto / "manifest.json",
            splits_dir / "train_classes.txt",
            tax_csv,
            get_cub_transforms(224, is_train=False),
        )

        s05_ep = ROOT / cfg["paths"]["stage05_episodic_dir"]
        cub_plans = {
            1: json.loads((s05_ep / "plan_1shot.json").read_text(encoding="utf-8")),
            5: json.loads((s05_ep / "plan_5shot.json").read_text(encoding="utf-8")),
        }
        nab_plans = {
            1: json.loads((nab_proto / "plan_1shot.json").read_text(encoding="utf-8")),
            5: json.loads((nab_proto / "plan_5shot.json").read_text(encoding="utf-8")),
        }

        if args.group in ("backbone", "distance", "representation", "experiments", "all"):
            inits = [args.init_filter] if args.init_filter else cfg["ablation_a_backbone"]["initializations"]
            for init_name in inits:
                for seed in cfg["ablation_a_backbone"]["train_missing_seeds"]:
                    ckpt = train_stage07_supervised_seed(
                        init_name=init_name,
                        seed=seed,
                        cfg=cfg,
                        train_ds=cub_train_aug,
                        val_ds=cub_val,
                        device=device,
                    )
                    evaluate_supervised_backbone_checkpoint(
                        init_name=init_name,
                        seed=seed,
                        best_ckpt=ckpt,
                        cfg=cfg,
                        cub_train_eval_ds=cub_train_eval,
                        cub_val_ds=cub_val,
                        nabirds_ds=nabirds,
                        cub_plans=cub_plans,
                        nab_plans=nab_plans,
                        device=device,
                    )

        if args.group in ("training_budget", "distance", "experiments", "all"):
            run_ablation_c_and_episodic_distance(
                cfg=cfg,
                cub_train_aug_ds=cub_train_aug,
                cub_train_eval_ds=cub_train_eval,
                cub_val_ds=cub_val,
                nabirds_ds=nabirds,
                cub_plans=cub_plans,
                nab_plans=nab_plans,
                device=device,
            )

        # Refresh inventory after completing training/evaluations
        build_experiment_inventory(out_dir / "experiment_inventory.csv")

    if args.group in ("statistics", "figures", "all"):
        from pattern_recognition_coursework.engine.stage07_stats_and_plots import run_stage07_analysis_and_figures

        run_stage07_analysis_and_figures(cfg, run_figures=(args.group in ("figures", "all")))

    elapsed = time.perf_counter() - started
    run_rec = {
        "stage": "stage07_ablation",
        "group_executed": args.group,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "environment_cache_redirects": env_map,
        "elapsed_seconds": float(elapsed),
    }
    (out_dir / "records" / f"run_{args.group}.json").write_text(
        json.dumps(run_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Stage 07] Finished group={args.group} in {elapsed:.2f}s")
    return run_rec


if __name__ == "__main__":
    main()
