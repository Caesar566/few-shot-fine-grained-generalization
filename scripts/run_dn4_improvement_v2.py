"""Single-factor DN4 ablations, unified episodic training, and disjoint confirmation on CUB val.

Strictly follows Sections One through Seven of the DN4 Diagnostics & Training
Optimization specification:
- Never reads CUB test or NABirds.
- Never overwrites prior experiment directories.
- Separates Parameter Selection Plan (seeds 10042..10044) from Independent
  Confirmation Plan (seeds 30042..30044) with verified zero episode overlap.
- Trains Global Cosine ProtoNet, Original DN4, Improved DN4, and Global-Local
  Fusion under identical ResNet-18 initialization, data augmentation, episode
  budget, optimizer, learning rate, trainable scope (262,144 adapter params),
  and random seeds (42, 43, 44).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pattern_recognition_coursework.analysis.metrics import aggregate_episode_metrics, evaluation_metrics
from pattern_recognition_coursework.data.cub_dataset import (
    CUBFewShotDataset,
    FewShotBatchSampler,
    get_cub_transforms,
)
from pattern_recognition_coursework.data.episodes import load_or_create_plan, plan_hash
from pattern_recognition_coursework.engine.experiment import (
    PROJECT_ROOT,
    code_fingerprint,
    configure_trainable_scope,
    episode_loader,
    project_output,
    run_episodes,
    set_seed,
    sha256_file,
)
from pattern_recognition_coursework.models.backbones.resnet import make_backbone, spatial_features
from pattern_recognition_coursework.models.few_shot import FewShotModel


SEEDS = (42, 43, 44)
SELECTION_OFFSET = 10_000
CONFIRMATION_OFFSET = 30_000
T_CRITICAL_DF2 = 4.302652729911275  # Two-sided 95% t-critical value for df=2 (3 seeds)
T_CRITICAL_DF89 = 1.9869786993737677  # Two-sided 95% t-critical value for df=89 (90 episodes)


def _align_logits_zscore(logits: torch.Tensor) -> torch.Tensor:
    centered = logits - logits.mean(dim=-1, keepdim=True)
    scale = centered.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return centered / scale


def evaluate_cached_features(
    model: FewShotModel,
    all_val_features: torch.Tensor,
    plan: dict,
    n_way: int,
    k_shot: int,
    n_query: int,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    """Evaluate a model whose backbone is frozenResNet18 on pre-extracted val spatial features."""
    model.eval()
    labels = torch.arange(n_way, device=device).repeat_interleave(n_query)
    ep_metrics = []
    zscore_ep_metrics = []
    with torch.inference_mode():
        for ep_id, batch in enumerate(plan["batches"]):
            feat = all_val_features[batch].to(device)  # [N*(K+Q), 512, 7, 7]
            if model.adapter is not None:
                feat = model.adapter(feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            if model.method not in {"dn4", "global_local"}:
                feat = feat.mean(dim=(-1, -2))
            logits = model.classify_embeddings(feat, n_way, k_shot, n_query)
            m_native = evaluation_metrics(logits, labels)
            m_zscore = evaluation_metrics(_align_logits_zscore(logits), labels)
            m_native["episode_id"] = ep_id
            m_native["zscore_nll"] = m_zscore["nll"]
            m_native["zscore_ece"] = m_zscore["ece"]
            ep_metrics.append(m_native)
            zscore_ep_metrics.append(m_zscore)
    agg = aggregate_episode_metrics(ep_metrics)
    agg_z = aggregate_episode_metrics(zscore_ep_metrics)
    agg["zscore_nll"] = agg_z["nll"]
    agg["zscore_ece"] = agg_z["ece"]
    return agg, ep_metrics


def build_ablation_candidates() -> list[dict]:
    """Define single-factor ablation variants A, B, C, D, stepwise C+D, and E."""
    return [
        # Reference Global Baseline
        {
            "variant_id": "ref_global_cosine",
            "group": "0_Ref_Global",
            "factor_changed": "Global average pooling + cosine prototype",
            "method": "protonet", "metric": "cosine", "local_k": 3,
            "local_weight": 0.0, "fusion_scale": "raw",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        # A. Original DN4 Top-k Baseline
        {
            "variant_id": "A_dn4_orig_k3",
            "group": "A_Original_DN4",
            "factor_changed": "Baseline DN4 (k=3, uniform, no bg suppression)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        # B. Single Factor: Top-k Parameter
        *[
            {
                "variant_id": f"B_dn4_k{k}",
                "group": "B_TopK_Parameter",
                "factor_changed": f"local_k={k} (uniform, no bg suppression)",
                "method": "dn4", "metric": "euclidean", "local_k": k,
                "local_weight": 0.5, "fusion_scale": "raw",
                "local_weighting": "uniform", "local_norm_power": 1.0,
                "local_bg_suppression": "none", "local_bg_threshold": 0.7,
            }
            for k in (1, 2, 5, 7, 10)
        ],
        # C. Single Factor: Local Descriptor Weighting (holding k=3, bg_suppression=none)
        {
            "variant_id": "C1_dn4_query_norm_p05",
            "group": "C_Local_Weighting",
            "factor_changed": "local_weighting=query_norm (alpha=0.5)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "query_norm", "local_norm_power": 0.5,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "C2_dn4_query_norm_p10",
            "group": "C_Local_Weighting",
            "factor_changed": "local_weighting=query_norm (alpha=1.0)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "C3_dn4_query_norm_p20",
            "group": "C_Local_Weighting",
            "factor_changed": "local_weighting=query_norm (alpha=2.0)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "query_norm", "local_norm_power": 2.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "C4_dn4_spatial_center",
            "group": "C_Local_Weighting",
            "factor_changed": "local_weighting=spatial_center (static grid prior)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "spatial_center", "local_norm_power": 1.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        # D. Single Factor: Feature-Statistic Background Suppression (holding k=3, weighting=uniform)
        {
            "variant_id": "D1_dn4_bg_support_mean",
            "group": "D_BG_Suppression",
            "factor_changed": "local_bg_suppression=support_mean (episode centering)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "D2_dn4_bg_channel_std",
            "group": "D_BG_Suppression",
            "factor_changed": "local_bg_suppression=channel_standardize",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "channel_standardize", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "D3_dn4_bg_norm_thresh07",
            "group": "D_BG_Suppression",
            "factor_changed": "local_bg_suppression=support_norm_threshold (tau=0.7)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "support_norm_threshold", "local_bg_threshold": 0.7,
        },
        # Stepwise Combination of Verified Single Factors C2 + D1
        {
            "variant_id": "CD_dn4_improved_k3",
            "group": "CD_Combined_Local",
            "factor_changed": "C2 (query_norm alpha=1.0) + D1 (support_mean), k=3",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "CD_dn4_improved_k5",
            "group": "CD_Combined_Local",
            "factor_changed": "C2 (query_norm alpha=1.0) + D1 (support_mean), k=5",
            "method": "dn4", "metric": "euclidean", "local_k": 5,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
        # E. Global-Local Dual-Branch Fusion (comparing Original DN4 branch vs Improved DN4 branch)
        {
            "variant_id": "E1_fusion_orig_raw_w025",
            "group": "E_Global_Local_Fusion",
            "factor_changed": "Fusion w=0.25, raw scale, Original DN4 branch (k=3)",
            "method": "global_local", "metric": "cosine", "local_k": 3,
            "local_weight": 0.25, "fusion_scale": "raw",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "E2_fusion_orig_zscore_w025",
            "group": "E_Global_Local_Fusion",
            "factor_changed": "Fusion w=0.25, class_zscore, Original DN4 branch (k=3)",
            "method": "global_local", "metric": "cosine", "local_k": 3,
            "local_weight": 0.25, "fusion_scale": "class_zscore",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "E3_fusion_imp_raw_w025",
            "group": "E_Global_Local_Fusion",
            "factor_changed": "Fusion w=0.25, raw scale, Improved DN4 branch (k=3)",
            "method": "global_local", "metric": "cosine", "local_k": 3,
            "local_weight": 0.25, "fusion_scale": "raw",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "E4_fusion_imp_zscore_w025",
            "group": "E_Global_Local_Fusion",
            "factor_changed": "Fusion w=0.25, class_zscore, Improved DN4 branch (k=3)",
            "method": "global_local", "metric": "cosine", "local_k": 3,
            "local_weight": 0.25, "fusion_scale": "class_zscore",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "E5_fusion_imp_zscore_w035",
            "group": "E_Global_Local_Fusion",
            "factor_changed": "Fusion w=0.35, class_zscore, Improved DN4 branch (k=3)",
            "method": "global_local", "metric": "cosine", "local_k": 3,
            "local_weight": 0.35, "fusion_scale": "class_zscore",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
        {
            "variant_id": "E6_fusion_imp_zscore_w050",
            "group": "E_Global_Local_Fusion",
            "factor_changed": "Fusion w=0.50, class_zscore, Improved DN4 branch (k=3)",
            "method": "global_local", "metric": "cosine", "local_k": 3,
            "local_weight": 0.50, "fusion_scale": "class_zscore",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
    ]


def summarize_across_seeds(seed_rows: list[dict],episode_accs_all: list[float]) -> dict:
    """Compute mean, std, and 95% confidence intervals across seeds (df=2) and across episodes (df=89)."""
    accs = np.asarray([r["accuracy"] for r in seed_rows], dtype=np.float64)
    f1s = np.asarray([r["macro_f1"] for r in seed_rows], dtype=np.float64)
    nlls = np.asarray([r["nll"] for r in seed_rows], dtype=np.float64)
    eces = np.asarray([r["ece"] for r in seed_rows], dtype=np.float64)
    znlls = np.asarray([r["zscore_nll"] for r in seed_rows], dtype=np.float64)
    zeces = np.asarray([r["zscore_ece"] for r in seed_rows], dtype=np.float64)

    seed_std = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
    seed_ci95 = float(T_CRITICAL_DF2 * seed_std / math.sqrt(len(accs))) if len(accs) > 1 else 0.0

    ep_arr = np.asarray(episode_accs_all, dtype=np.float64)
    ep_std = float(np.std(ep_arr, ddof=1)) if len(ep_arr) > 1 else 0.0
    ep_ci95 = float(T_CRITICAL_DF89 * ep_std / math.sqrt(len(ep_arr))) if len(ep_arr) > 1 else 0.0

    return {
        "mean_accuracy": float(accs.mean()),
        "seed_std_accuracy": seed_std,
        "seed_ci95_half_width": seed_ci95,
        "episode_std_accuracy": ep_std,
        "episode_ci95_half_width": ep_ci95,
        "seed42_accuracy": float(accs[0]),
        "seed43_accuracy": float(accs[1]),
        "seed44_accuracy": float(accs[2]),
        "mean_macro_f1": float(f1s.mean()),
        "mean_nll": float(nlls.mean()),
        "mean_ece": float(eces.mean()),
        "mean_zscore_nll": float(znlls.mean()),
        "mean_zscore_ece": float(zeces.mean()),
    }


def train_unified_model(
    model_spec: dict,
    shot: int,
    seed: int,
    epochs: int,
    train_episodes: int,
    lr: float,
    train_dataset: CUBFewShotDataset,
    val_dataset: CUBFewShotDataset,
    all_val_features: torch.Tensor,
    selection_plan: dict,
    selection_plan_path: Path,
    split_hashes: dict,
    train_classes_hash: str,
    out_dir: Path,
    device: torch.device,
) -> dict:
    """Train or load a unified episodic adapter checkpoint and return its metadata."""
    set_seed(seed)
    model = FewShotModel(
        method=model_spec["method"],
        pretrained=True,
        metric=model_spec["metric"],
        temperature=1.0,
        learnable_temperature=False,
        local_k=model_spec["local_k"],
        local_weight=model_spec["local_weight"],
        adapter=True,
        fusion_scale=model_spec["fusion_scale"],
        local_weighting=model_spec["local_weighting"],
        local_norm_power=model_spec["local_norm_power"],
        local_bg_suppression=model_spec["local_bg_suppression"],
        local_bg_threshold=model_spec["local_bg_threshold"],
    ).to(device)
    trainable_names = configure_trainable_scope(model, "adapter")
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable_params != 262_144 or trainable_names != ["adapter.weight"]:
        raise RuntimeError(f"Trainable parameter scope mismatch: {trainable_params} {trainable_names}")

    model_config = dict(model.model_config)
    training_config = {
        "stage": "episodic",
        "model_tag": model_spec["model_tag"],
        "seed": seed,
        "n_way": 5,
        "k_shot": shot,
        "n_query": 1,
        "image_size": 224,
        "train_episodes_per_epoch": train_episodes,
        "eval_episodes": 30,
        "epochs": epochs,
        "supervised_epochs": 0,
        "batch_size": 32,
        "learning_rate": lr,
        "trainable_scope": "adapter",
        "trainable_parameters": trainable_params,
        "trainable_parameter_names": trainable_names,
        "split_hashes": split_hashes,
        "weight_source": (model.backbone_load_info or {}).get("url"),
        "train_classes_sha256": train_classes_hash,
        "backbone_load_info": model.backbone_load_info,
        "code_fingerprint_sha256": code_fingerprint(),
    }

    run_dir = out_dir / "runs" / f"{model_spec['model_tag']}_5way_{shot}shot_seed{seed}"
    best_path = run_dir / "best.pt"
    metrics_path = run_dir / "metrics.json"
    history_path = run_dir / "history.json"

    if best_path.exists() and metrics_path.exists():
        print(f"  [Cached] {run_dir.name}", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_val_acc = -1.0
    best_epoch = 0
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        set_seed(seed + 100_000 + epoch)
        sampler = FewShotBatchSampler(train_dataset, train_episodes, 5, shot, 1, seed=seed + epoch)
        loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=0)
        train_metrics, _ = run_episodes(model, loader, 5, shot, 1, device, optimizer)
        val_metrics, _ = evaluate_cached_features(
            model, all_val_features, selection_plan, 5, shot, 1, device
        )
        elapsed_ep = time.perf_counter() - ep_t0
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_config": model_config,
                    "training_config": training_config,
                    "best_epoch": epoch,
                    "selected_phase": "episodic",
                    "best_val_accuracy": best_val_acc,
                    "validation_plan_hash": plan_hash(selection_plan),
                },
                best_path,
            )
        history.append({
            "phase": "episodic",
            "epoch": epoch,
            "train_accuracy": train_metrics["accuracy"],
            "train_loss": train_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_nll": val_metrics["nll"],
            "val_zscore_nll": val_metrics["zscore_nll"],
            "elapsed_sec": elapsed_ep,
        })
        print(
            f"  [{model_spec['model_tag']} {shot}-shot seed={seed}] epoch {epoch}/{epochs}: "
            f"train_acc={train_metrics['accuracy']:.4f} val_acc={val_metrics['accuracy']:.4f} ({elapsed_ep:.1f}s)",
            flush=True,
        )

    total_sec = time.perf_counter() - t0
    result = {
        "schema_version": 2,
        "status": "validation_only",
        "model_tag": model_spec["model_tag"],
        "seed": seed,
        "model_config": model_config,
        "training_config": training_config,
        "best_epoch": best_epoch,
        "selected_phase": "episodic",
        "best_val_accuracy": best_val_acc,
        "total_train_seconds": total_sec,
        "checkpoint": str(best_path),
        "validation_plan": str(selection_plan_path),
        "validation_plan_hash": plan_hash(selection_plan),
        "device": str(device),
        "torch_version": str(torch.__version__),
    }
    history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/dn4_improvement_v2.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    out_dir = project_output(PROJECT_ROOT / cfg["outputs"]["improvement_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ep_dir = out_dir / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.hub.set_dir(str(project_output(PROJECT_ROOT / "data/cache/torch")))

    data_root = PROJECT_ROOT / cfg["data"]["data_root"]
    splits_dir = PROJECT_ROOT / cfg["data"]["splits_dir"]

    # Strictly read ONLY train and val manifests
    split_hashes = {
        name: sha256_file(splits_dir / f"{name}_images.txt")
        for name in ("train", "val")
    }
    train_classes_hash = sha256_file(splits_dir / "train_classes.txt")

    train_dataset = CUBFewShotDataset(data_root, splits_dir / "train_images.txt", get_cub_transforms(224, True))
    val_dataset = CUBFewShotDataset(data_root, splits_dir / "val_images.txt", get_cub_transforms(224, False))
    if set(train_dataset.classes) & set(val_dataset.classes):
        raise ValueError("CUB train and val classes overlap")

    # 1. Build & verify disjoint Selection Plan and Confirmation Plan on CUB val
    val_fp_short = split_hashes["val"][:12]
    selection_plans: dict[tuple[int, int], tuple[dict, Path]] = {}
    confirmation_plans: dict[tuple[int, int], tuple[dict, Path]] = {}
    plan_verification_rows = []

    for shot in (1, 5):
        sel_batches_set = set()
        conf_batches_set = set()
        for seed in SEEDS:
            sel_seed = seed + SELECTION_OFFSET
            conf_seed = seed + CONFIRMATION_OFFSET
            sel_reuse = (
                PROJECT_ROOT
                / cfg["validation_plans"]["parameter_selection_plan"]["reuse_dir"]
                / f"cub_val_5way_{shot}shot_1query_30ep_seed{sel_seed}_{val_fp_short}.json"
            )
            sel_path = sel_reuse if sel_reuse.exists() else (
                ep_dir / f"cub_val_5way_{shot}shot_1query_30ep_seed{sel_seed}_{val_fp_short}.json"
            )
            conf_path = ep_dir / f"cub_val_5way_{shot}shot_1query_30ep_seed{conf_seed}_{val_fp_short}.json"

            sel_plan = load_or_create_plan(sel_path, val_dataset, 5, shot, 1, 30, sel_seed)
            conf_plan = load_or_create_plan(conf_path, val_dataset, 5, shot, 1, 30, conf_seed)
            selection_plans[(shot, seed)] = (sel_plan, sel_path)
            confirmation_plans[(shot, seed)] = (conf_plan, conf_path)

            for b in sel_plan["batches"]:
                sel_batches_set.add(tuple(b))
            for b in conf_plan["batches"]:
                conf_batches_set.add(tuple(b))

            plan_verification_rows.append({
                "shot": shot,
                "seed": seed,
                "selection_seed": sel_seed,
                "selection_plan_hash": plan_hash(sel_plan),
                "confirmation_seed": conf_seed,
                "confirmation_plan_hash": plan_hash(conf_plan),
                "exact_batch_overlap": len({tuple(b) for b in sel_plan["batches"]} & {tuple(b) for b in conf_plan["batches"]}),
            })
        cross_overlap = len(sel_batches_set & conf_batches_set)
        if cross_overlap != 0:
            raise RuntimeError(f"Selection and Confirmation plans overlap on {cross_overlap} batches!")

    _write_csv(out_dir / "plan_disjointness_verification.csv", plan_verification_rows)
    print("[1/5] Verified zero episode overlap between Selection Plan and Confirmation Plan.", flush=True)

    # 2. Extract frozen ResNet-18 layer4 spatial features for all CUB val images once
    print(f"[2/5] Pre-extracting CUB val spatial features [N={len(val_dataset)}, 512, 7, 7] on {device}...", flush=True)
    backbone = make_backbone(pretrained=True).to(device).eval()
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
    feat_chunks = []
    with torch.inference_mode():
        for imgs, _ in val_loader:
            feat_chunks.append(spatial_features(backbone, imgs.to(device)).cpu())
    all_val_features = torch.cat(feat_chunks, dim=0)
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3. Single-Factor Ablations on Selection Plan & Confirmation Plan
    print("[3/5] Running Single-Factor Ablation Study (Groups A, B, C, D, CD, E)...", flush=True)
    candidates = build_ablation_candidates()
    ablation_seed_rows = []
    ablation_summary_rows = []
    ablation_ep_rows = []

    for cand in candidates:
        model = FewShotModel(
            method=cand["method"],
            pretrained=False,  # Using pre-extracted IMAGENET1K_V1 val features
            metric=cand["metric"],
            local_k=cand["local_k"],
            local_weight=cand["local_weight"],
            adapter=False,
            fusion_scale=cand["fusion_scale"],
            local_weighting=cand["local_weighting"],
            local_norm_power=cand["local_norm_power"],
            local_bg_suppression=cand["local_bg_suppression"],
            local_bg_threshold=cand["local_bg_threshold"],
        ).to(device).eval()

        for plan_kind, plan_dict in (("selection", selection_plans), ("confirmation", confirmation_plans)):
            for shot in (1, 5):
                s_rows = []
                all_ep_accs = []
                for seed in SEEDS:
                    plan, _ = plan_dict[(shot, seed)]
                    agg, ep_list = evaluate_cached_features(model, all_val_features, plan, 5, shot, 1, device)
                    all_ep_accs.extend(agg["episode_accuracies"])
                    s_row = {
                        "plan_type": plan_kind,
                        "shot": shot,
                        "seed": seed,
                        "variant_id": cand["variant_id"],
                        "group": cand["group"],
                        "factor_changed": cand["factor_changed"],
                        "method": cand["method"],
                        "metric": cand["metric"],
                        "local_k": cand["local_k"],
                        "local_weight": cand["local_weight"],
                        "fusion_scale": cand["fusion_scale"],
                        "local_weighting": cand["local_weighting"],
                        "local_norm_power": cand["local_norm_power"],
                        "local_bg_suppression": cand["local_bg_suppression"],
                        "accuracy": agg["accuracy"],
                        "macro_f1": agg["macro_f1"],
                        "nll": agg["nll"],
                        "ece": agg["ece"],
                        "zscore_nll": agg["zscore_nll"],
                        "zscore_ece": agg["zscore_ece"],
                    }
                    s_rows.append(s_row)
                    ablation_seed_rows.append(s_row)
                    if plan_kind == "selection":
                        for ep_m in ep_list:
                            ablation_ep_rows.append({
                                "plan_type": plan_kind,
                                "shot": shot,
                                "seed": seed,
                                "episode_id": ep_m["episode_id"],
                                "variant_id": cand["variant_id"],
                                "group": cand["group"],
                                "accuracy": ep_m["accuracy"],
                                "macro_f1": ep_m["macro_f1"],
                                "nll": ep_m["nll"],
                                "ece": ep_m["ece"],
                                "zscore_nll": ep_m["zscore_nll"],
                                "zscore_ece": ep_m["zscore_ece"],
                            })

                stats = summarize_across_seeds(s_rows, all_ep_accs)
                ablation_summary_rows.append({
                    "plan_type": plan_kind,
                    "shot": shot,
                    "variant_id": cand["variant_id"],
                    "group": cand["group"],
                    "factor_changed": cand["factor_changed"],
                    "method": cand["method"],
                    "local_k": cand["local_k"],
                    "local_weight": cand["local_weight"],
                    "fusion_scale": cand["fusion_scale"],
                    "local_weighting": cand["local_weighting"],
                    "local_norm_power": cand["local_norm_power"],
                    "local_bg_suppression": cand["local_bg_suppression"],
                    **stats,
                })

    _write_csv(out_dir / "ablation_per_seed.csv", ablation_seed_rows)
    _write_csv(out_dir / "ablation_summary.csv", ablation_summary_rows)
    _write_csv(out_dir / "ablation_episode_metrics.csv", ablation_ep_rows)

    # 4. Unified Episodic Training across the 4 Models (Seeds 42, 43, 44; 1-shot & 5-shot)
    t_cfg = cfg["unified_training_protocol"]
    epochs = int(t_cfg["epochs"])
    train_episodes = int(t_cfg["train_episodes_per_epoch"])
    lr = float(t_cfg["learning_rate"])

    unified_models = [
        {
            "model_tag": "protonet_cosine",
            "display_name": "1. Global Cosine ProtoNet",
            "method": "protonet", "metric": "cosine", "local_k": 3,
            "local_weight": 0.0, "fusion_scale": "raw",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        {
            "model_tag": "dn4_original",
            "display_name": "2a. Original DN4 Local (k=3)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "uniform", "local_norm_power": 1.0,
            "local_bg_suppression": "none", "local_bg_threshold": 0.7,
        },
        {
            "model_tag": "dn4_improved",
            "display_name": "2b. Improved DN4 Local (NormWeight + SupMean, k=3)",
            "method": "dn4", "metric": "euclidean", "local_k": 3,
            "local_weight": 0.5, "fusion_scale": "raw",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
        {
            "model_tag": "global_local_improved",
            "display_name": "3. Global-Local Fusion (w=0.25, zscore, Improved DN4)",
            "method": "global_local", "metric": "cosine", "local_k": 3,
            "local_weight": 0.25, "fusion_scale": "class_zscore",
            "local_weighting": "query_norm", "local_norm_power": 1.0,
            "local_bg_suppression": "support_mean", "local_bg_threshold": 0.7,
        },
    ]

    print(
        f"[4/5] Running Unified Episodic Training ({len(unified_models)} models x 2 shots x 3 seeds = "
        f"{len(unified_models)*6} runs, {epochs} epochs x {train_episodes} episodes/epoch = {epochs*train_episodes} episodes/run)...",
        flush=True,
    )
    trained_seed_rows = []
    trained_summary_rows = []
    trained_ep_rows = []
    training_run_records = []

    for shot in (1, 5):
        for mspec in unified_models:
            # Evaluate both Frozen (0-episode) and Unified-Trained (160-episode) models on Selection & Confirmation Plans
            ckpt_paths_by_seed = {}
            best_epochs_by_seed = {}
            train_time_by_seed = {}
            for seed in SEEDS:
                sel_plan, sel_path = selection_plans[(shot, seed)]
                rec = train_unified_model(
                    mspec, shot, seed, epochs, train_episodes, lr,
                    train_dataset, val_dataset, all_val_features,
                    sel_plan, sel_path, split_hashes, train_classes_hash, out_dir, device,
                )
                training_run_records.append(rec)
                ckpt_paths_by_seed[seed] = Path(rec["checkpoint"])
                best_epochs_by_seed[seed] = rec["best_epoch"]
                train_time_by_seed[seed] = rec.get("total_train_seconds", 0.0)

            for training_state in ("frozen_0ep", "trained_160ep"):
                for plan_kind, plan_dict in (("selection", selection_plans), ("confirmation", confirmation_plans)):
                    s_rows = []
                    all_ep_accs = []
                    for seed in SEEDS:
                        eval_model = FewShotModel(
                            method=mspec["method"],
                            pretrained=False,
                            metric=mspec["metric"],
                            local_k=mspec["local_k"],
                            local_weight=mspec["local_weight"],
                            adapter=True,
                            fusion_scale=mspec["fusion_scale"],
                            local_weighting=mspec["local_weighting"],
                            local_norm_power=mspec["local_norm_power"],
                            local_bg_suppression=mspec["local_bg_suppression"],
                            local_bg_threshold=mspec["local_bg_threshold"],
                        ).to(device).eval()

                        if training_state == "trained_160ep":
                            ckpt = torch.load(ckpt_paths_by_seed[seed], map_location=device, weights_only=True)
                            eval_model.adapter.weight.data.copy_(ckpt["model"]["adapter.weight"].to(device))
                            selected_epoch = best_epochs_by_seed[seed]
                        else:
                            selected_epoch = 0

                        plan, _ = plan_dict[(shot, seed)]
                        agg, ep_list = evaluate_cached_features(eval_model, all_val_features, plan, 5, shot, 1, device)
                        all_ep_accs.extend(agg["episode_accuracies"])

                        s_row = {
                            "training_state": training_state,
                            "plan_type": plan_kind,
                            "shot": shot,
                            "seed": seed,
                            "model_tag": mspec["model_tag"],
                            "display_name": mspec["display_name"],
                            "method": mspec["method"],
                            "metric": mspec["metric"],
                            "local_k": mspec["local_k"],
                            "local_weight": mspec["local_weight"],
                            "fusion_scale": mspec["fusion_scale"],
                            "local_weighting": mspec["local_weighting"],
                            "local_bg_suppression": mspec["local_bg_suppression"],
                            "best_epoch": selected_epoch,
                            "trainable_parameters": 262_144,
                            "train_episodes_budget": 0 if training_state == "frozen_0ep" else epochs * train_episodes,
                            "accuracy": agg["accuracy"],
                            "macro_f1": agg["macro_f1"],
                            "nll": agg["nll"],
                            "ece": agg["ece"],
                            "zscore_nll": agg["zscore_nll"],
                            "zscore_ece": agg["zscore_ece"],
                            "train_seconds": 0.0 if training_state == "frozen_0ep" else train_time_by_seed[seed],
                        }
                        s_rows.append(s_row)
                        trained_seed_rows.append(s_row)

                        for ep_m in ep_list:
                            trained_ep_rows.append({
                                "training_state": training_state,
                                "plan_type": plan_kind,
                                "shot": shot,
                                "seed": seed,
                                "episode_id": ep_m["episode_id"],
                                "model_tag": mspec["model_tag"],
                                "accuracy": ep_m["accuracy"],
                                "macro_f1": ep_m["macro_f1"],
                                "nll": ep_m["nll"],
                                "ece": ep_m["ece"],
                                "zscore_nll": ep_m["zscore_nll"],
                                "zscore_ece": ep_m["zscore_ece"],
                            })

                    stats = summarize_across_seeds(s_rows, all_ep_accs)
                    trained_summary_rows.append({
                        "training_state": training_state,
                        "plan_type": plan_kind,
                        "shot": shot,
                        "model_tag": mspec["model_tag"],
                        "display_name": mspec["display_name"],
                        "method": mspec["method"],
                        "local_k": mspec["local_k"],
                        "local_weight": mspec["local_weight"],
                        "fusion_scale": mspec["fusion_scale"],
                        "local_weighting": mspec["local_weighting"],
                        "local_bg_suppression": mspec["local_bg_suppression"],
                        "trainable_parameters": 262_144,
                        "train_episodes_budget": 0 if training_state == "frozen_0ep" else epochs * train_episodes,
                        **stats,
                    })

    _write_csv(out_dir / "unified_training_per_seed.csv", trained_seed_rows)
    _write_csv(out_dir / "unified_training_summary.csv", trained_summary_rows)
    _write_csv(out_dir / "unified_training_episode_metrics.csv", trained_ep_rows)

    (out_dir / "improvement_experiment_record.json").write_text(
        json.dumps(
            {
                "config": cfg,
                "plan_disjointness": plan_verification_rows,
                "ablation_summary": ablation_summary_rows,
                "unified_training_summary": trained_summary_rows,
                "training_runs": training_run_records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("[5/5] Generating ablation and unified training figures...", flush=True)
    _plot_ablation_figure(fig_dir / "fig5_single_factor_ablation.png", ablation_summary_rows)
    _plot_unified_training_figure(fig_dir / "fig6_unified_training_comparison.png", trained_summary_rows)
    print(f"All experiments and evaluations complete! Saved in {out_dir}", flush=True)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_ablation_figure(save_path: Path, ablation_summary_rows: list[dict]) -> None:
    """Render clean bar chart comparing single-factor ablations on Selection Plan."""
    sel_1 = {r["variant_id"]: r for r in ablation_summary_rows if r["plan_type"] == "selection" and r["shot"] == 1}
    sel_5 = {r["variant_id"]: r for r in ablation_summary_rows if r["plan_type"] == "selection" and r["shot"] == 5}
    order = [
        ("A_dn4_orig_k3", "A: Orig DN4 (k=3)"),
        ("B_dn4_k1", "B: Top-k=1"),
        ("B_dn4_k5", "B: Top-k=5"),
        ("B_dn4_k10", "B: Top-k=10"),
        ("C2_dn4_query_norm_p10", "C: QueryNorm (a=1)"),
        ("C3_dn4_query_norm_p20", "C: QueryNorm (a=2)"),
        ("C4_dn4_spatial_center", "C: SpatialCenter"),
        ("D1_dn4_bg_support_mean", "D: SupportMean BG"),
        ("D2_dn4_bg_channel_std", "D: ChannelStd BG"),
        ("D3_dn4_bg_norm_thresh07", "D: NormThresh BG"),
        ("CD_dn4_improved_k3", "C+D: Improved DN4"),
        ("ref_global_cosine", "Ref: Global ProtoNet"),
        ("E2_fusion_orig_zscore_w025", "E: Fusion (Orig DN4)"),
        ("E4_fusion_imp_zscore_w025", "E: Fusion (Imp DN4)"),
    ]
    width, height = 1320, 480
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 12), "Single-Factor Local Matching Ablation Study on CUB Val Selection Plan (90 Episodes / 3 Seeds)", fill=(15, 15, 15))

    x0, y0, pw, ph = 55, 55, 1230, 320
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(180, 180, 180), fill=(250, 250, 252))

    # Y axis range: 60% to 96%
    y_min, y_max = 0.60, 0.96
    for y_val in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        py = y0 + ph - int((y_val - y_min) / (y_max - y_min) * ph)
        draw.line([(x0, py), (x0 + pw, py)], fill=(225, 225, 225), width=1)
        draw.text((x0 - 42, py - 6), f"{y_val*100:.0f}%", fill=(60, 60, 60))

    col_1s = (43, 131, 186)
    col_5s = (215, 25, 28)
    draw.rectangle([x0 + 16, y0 + 12, x0 + 30, y0 + 24], fill=col_1s)
    draw.text((x0 + 36, y0 + 10), "1-Shot Accuracy (%)", fill=(20, 20, 20))
    draw.rectangle([x0 + 210, y0 + 12, x0 + 224, y0 + 24], fill=col_5s)
    draw.text((x0 + 230, y0 + 10), "5-Shot Accuracy (%)", fill=(20, 20, 20))

    step = pw // len(order)
    for idx, (vid, short_lbl) in enumerate(order):
        gx = x0 + 16 + idx * step
        v1 = sel_1[vid]["mean_accuracy"]
        v5 = sel_5[vid]["mean_accuracy"]
        h1 = int(max(0.0, (v1 - y_min) / (y_max - y_min)) * ph)
        h5 = int(max(0.0, (v5 - y_min) / (y_max - y_min)) * ph)
        draw.rectangle([gx, y0 + ph - h1, gx + 24, y0 + ph], fill=col_1s)
        draw.rectangle([gx + 27, y0 + ph - h5, gx + 51, y0 + ph], fill=col_5s)
        draw.text((gx - 2, y0 + ph - h1 - 15), f"{v1*100:.1f}", fill=col_1s)
        draw.text((gx + 25, y0 + ph - h5 - 15), f"{v5*100:.1f}", fill=col_5s)
        # Two-line label at bottom
        parts = short_lbl.split(": ")
        draw.text((gx - 2, y0 + ph + 8), parts[0], fill=(20, 20, 20))
        if len(parts) > 1:
            draw.text((gx - 2, y0 + ph + 24), parts[1][:13], fill=(50, 50, 50))

    canvas.save(save_path)


def _plot_unified_training_figure(save_path: Path, trained_summary_rows: list[dict]) -> None:
    """Render side-by-side comparison of Frozen vs Unified-Trained models on Selection and Confirmation plans."""
    width, height = 1320, 460
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (20, 12),
        "Unified Episodic Training (160 Episodes, 262,144 Adapter Params) vs Frozen Baseline: Selection & Confirmation Plans",
        fill=(15, 15, 15),
    )

    models_order = [
        ("protonet_cosine", "Global ProtoNet"),
        ("dn4_original", "Orig DN4 (k=3)"),
        ("dn4_improved", "Improved DN4"),
        ("global_local_improved", "Global+Imp DN4"),
    ]
    lookup = {
        (r["shot"], r["plan_type"], r["training_state"], r["model_tag"]): r["mean_accuracy"]
        for r in trained_summary_rows
    }

    for p_idx, (shot, y_min, y_max) in enumerate([(1, 0.60, 0.85), (5, 0.80, 0.96)]):
        x0 = 55 + p_idx * 645
        y0, pw, ph = 55, 580, 310
        draw.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(180, 180, 180), fill=(250, 250, 252))
        draw.text((x0 + 10, y0 - 20), f"({chr(97+p_idx)}) {shot}-Shot Accuracy Across Selection & Confirmation Plans", fill=(20, 20, 20))

        for step_i in range(6):
            yv = y_min + step_i * (y_max - y_min) / 5.0
            py = y0 + ph - int((yv - y_min) / (y_max - y_min) * ph)
            draw.line([(x0, py), (x0 + pw, py)], fill=(225, 225, 225), width=1)
            draw.text((x0 - 42, py - 6), f"{yv*100:.0f}%", fill=(60, 60, 60))

        bars_cfg = [
            ("selection", "frozen_0ep", "Sel Frozen", (146, 197, 222)),
            ("selection", "trained_160ep", "Sel Trained", (5, 113, 176)),
            ("confirmation", "frozen_0ep", "Conf Frozen", (244, 165, 130)),
            ("confirmation", "trained_160ep", "Conf Trained", (202, 0, 32)),
        ]
        for b_i, (_, _, blbl, bcol) in enumerate(bars_cfg):
            draw.rectangle([x0 + 12 + b_i * 140, y0 + 10, x0 + 24 + b_i * 140, y0 + 20], fill=bcol)
            draw.text((x0 + 28 + b_i * 140, y0 + 8), blbl, fill=(25, 25, 25))

        g_step = pw // len(models_order)
        for m_i, (mtag, mlbl) in enumerate(models_order):
            gx = x0 + 22 + m_i * g_step
            for b_i, (ptype, tstate, _, bcol) in enumerate(bars_cfg):
                val = lookup[(shot, ptype, tstate, mtag)]
                bh = int(max(0.0, min(1.0, (val - y_min) / (y_max - y_min))) * (ph - 40))
                bx = gx + b_i * 25
                by = y0 + ph - bh
                draw.rectangle([bx, by, bx + 22, y0 + ph], fill=bcol)
                draw.text((bx - 1, by - 14), f"{val*100:.1f}", fill=(20, 20, 20))
            draw.text((gx + 4, y0 + ph + 10), mlbl, fill=(20, 20, 20))

    canvas.save(save_path)


if __name__ == "__main__":
    main()
