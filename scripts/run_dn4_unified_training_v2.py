"""Unified episodic training and independent validation confirmation for Section IV-VI.

Trains Global Cosine ProtoNet, Original & Improved DN4 Local Models, and
Global-Local Fusion Models under 100% identical conditions:
- Same ImageNet-1K ResNet-18 initialization
- Same CUB train split and data augmentations
- Same training episode sequences and budget (4 epochs x 30 episodes)
- Same Adam optimizer (lr=1e-4) and temperature (0.1)
- Same trainable parameter scope (adapter: 512x512=262,144 params, frozen backbone)
- Same seeds (42, 43, 44)
- Same checkpoint selection criterion on val_selection (seed+10000)
- Independent confirmation evaluation on disjoint val_confirmation (seed+20000)
"""

import argparse
import csv
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import t as student_t
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from pattern_recognition_coursework.analysis.metrics import aggregate_episode_metrics, evaluation_metrics
from pattern_recognition_coursework.data.cub_dataset import (
    CUBFewShotDataset, FewShotBatchSampler, get_cub_transforms,
)
from pattern_recognition_coursework.data.episodes import load_or_create_plan, plan_hash
from pattern_recognition_coursework.engine.experiment import (
    PROJECT_ROOT, code_fingerprint, configure_trainable_scope, episode_loader,
    model_from_config, project_output, run_episodes, set_seed, sha256_file,
)
from pattern_recognition_coursework.models.backbones.resnet import make_backbone, spatial_features
from pattern_recognition_coursework.models.few_shot import FewShotModel


def _inside_project(relative: str | Path) -> Path:
    return project_output(PROJECT_ROOT / relative)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _ci95(values: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, 0.0, mean, mean
    std = float(arr.std(ddof=1))
    half = float(student_t.ppf(0.975, len(arr) - 1) * std / math.sqrt(len(arr)))
    return mean, std, mean - half, mean + half


def _forward_from_spatial(model: FewShotModel, raw_spatial: torch.Tensor, n_way: int, k_shot: int, n_query: int) -> torch.Tensor:
    """Apply trainable adapter to frozen-backbone spatial features and classify."""
    if model.adapter is not None:
        features = model.adapter(raw_spatial.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    else:
        features = raw_spatial
    if model.method in {"dn4", "global_local"}:
        return model.classify_embeddings(features, n_way, k_shot, n_query)
    return model.classify_embeddings(features.mean(dim=(-1, -2)), n_way, k_shot, n_query)


def main(argv=None):
    t_start = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/dn4_unified_training_v2.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)

    config_path = project_output(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = _inside_project(config["output_dir"])
    records_dir = _inside_project(config["records_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.backends.cudnn.benchmark = False

    data_root = _inside_project(config["data_root"])
    splits_dir = _inside_project(config["splits_dir"])
    train_ds = CUBFewShotDataset(data_root, splits_dir / "train_images.txt", get_cub_transforms(config["image_size"], True))
    val_ds = CUBFewShotDataset(data_root, splits_dir / "val_images.txt", get_cub_transforms(config["image_size"], False))
    if set(train_ds.classes) & set(val_ds.classes):
        raise ValueError("CUB train/val classes overlap")

    torch.hub.set_dir(str(_inside_project("data/cache/torch")))
    manifest_hashes = {split: sha256_file(splits_dir / f"{split}_images.txt") for split in ("train", "val")}
    val_short_hash = manifest_hashes["val"][:12]
    train_classes_hash = sha256_file(splits_dir / "train_classes.txt")
    code_hash = code_fingerprint()

    n_way = config["n_way"]
    n_query = config["n_query"]
    train_ep = config["train_episodes_per_epoch"]
    eval_ep = config["eval_episodes_per_seed"]
    epochs = config["epochs"]
    lr = config["learning_rate"]
    temp = config["temperature"]
    local_k = config["local_k"]
    fusion_w = config["fusion_local_weight"]
    fusion_scale = config["fusion_scale"]
    seeds = config["seeds"]
    sel_offset = config["selection_seed_offset"]
    conf_offset = config["confirmation_seed_offset"]

    # Build/load disjoint validation plans
    selection_plans = {}
    confirmation_plans = {}
    needed_val_indices = set()
    for shot in config["shots"]:
        for seed in seeds:
            sel_seed = seed + sel_offset
            conf_seed = seed + conf_offset
            sel_path = output_dir / "episodes" / f"cub_val_{n_way}way_{shot}shot_{n_query}query_{eval_ep}ep_seed{sel_seed}_{val_short_hash}.json"
            conf_path = output_dir / "episodes" / f"cub_val_{n_way}way_{shot}shot_{n_query}query_{eval_ep}ep_seed{conf_seed}_{val_short_hash}.json"
            sel_plan = load_or_create_plan(sel_path, val_ds, n_way, shot, n_query, eval_ep, sel_seed)
            conf_plan = load_or_create_plan(conf_path, val_ds, n_way, shot, n_query, eval_ep, conf_seed)
            selection_plans[(shot, seed)] = (sel_plan, sel_path, plan_hash(sel_plan))
            confirmation_plans[(shot, seed)] = (conf_plan, conf_path, plan_hash(conf_plan))
            needed_val_indices.update(idx for b in sel_plan["batches"] for idx in b)
            needed_val_indices.update(idx for b in conf_plan["batches"] for idx in b)

    # Load pretrained ResNet-18 backbone once
    backbone = make_backbone(pretrained=True).to(device).eval()
    backbone_state_cpu = {k: v.cpu() for k, v in backbone.state_dict().items()}
    backbone_load_info = backbone.backbone_load_info

    # Pre-encode all required validation images
    sorted_val_indices = sorted(needed_val_indices)
    val_loader = DataLoader(Subset(val_ds, sorted_val_indices), batch_size=config["batch_size"], shuffle=False)
    val_embeddings = {}
    pos = 0
    with torch.inference_mode():
        for images, _ in val_loader:
            feats = spatial_features(backbone, images.to(device)).cpu()
            for f in feats:
                val_embeddings[sorted_val_indices[pos]] = f
                pos += 1

    model_specs = [
        {"model_id": "M1_global_cosine_protonet", "family": "1_global_protonet", "method": "protonet", "metric": "cosine", "local_mode": "baseline", "local_k": local_k, "local_weight": 0.5, "fusion_scale": "raw", "description": "Global Cosine ProtoNet"},
        {"model_id": "M2a_dn4_local_baseline", "family": "2_dn4_local", "method": "dn4", "metric": "euclidean", "local_mode": "baseline", "local_k": local_k, "local_weight": 0.5, "fusion_scale": "raw", "description": "Original DN4 Local (k=3)"},
        {"model_id": "M2b_dn4_local_norm_weighted", "family": "2_dn4_local", "method": "dn4", "metric": "euclidean", "local_mode": "query_norm_weighted", "local_k": local_k, "local_weight": 0.5, "fusion_scale": "raw", "description": "Improved DN4 C: Query Norm Weighted"},
        {"model_id": "M2c_dn4_local_support_centered", "family": "2_dn4_local", "method": "dn4", "metric": "euclidean", "local_mode": "support_centered", "local_k": local_k, "local_weight": 0.5, "fusion_scale": "raw", "description": "Improved DN4 D1: Support Centered"},
        {"model_id": "M2d_dn4_local_support_norm_gate", "family": "2_dn4_local", "method": "dn4", "metric": "euclidean", "local_mode": "support_norm_gate", "local_k": local_k, "local_weight": 0.5, "fusion_scale": "raw", "description": "Improved DN4 D2: Support Norm Gate"},
        {"model_id": "M3a_fusion_baseline_dn4", "family": "3_global_local_fusion", "method": "global_local", "metric": "cosine", "local_mode": "baseline", "local_k": local_k, "local_weight": fusion_w, "fusion_scale": fusion_scale, "description": "Global-Local Fusion (Original DN4, w=0.25)"},
        {"model_id": "M3b_fusion_norm_weighted", "family": "3_global_local_fusion", "method": "global_local", "metric": "cosine", "local_mode": "query_norm_weighted", "local_k": local_k, "local_weight": fusion_w, "fusion_scale": fusion_scale, "description": "Global-Local Fusion (C: Norm Weighted, w=0.25)"},
        {"model_id": "M3c_fusion_support_norm_gate", "family": "3_global_local_fusion", "method": "global_local", "metric": "cosine", "local_mode": "support_norm_gate", "local_k": local_k, "local_weight": fusion_w, "fusion_scale": fusion_scale, "description": "Global-Local Fusion (D2: Support Norm Gate, w=0.25)"},
    ]

    episode_rows = []
    history_by_key = {}
    checkpoint_verifications = []

    for shot in config["shots"]:
        # Pre-extract deterministic per-epoch training spatial features per seed
        # so all models see 100% identical augmented training episode tensors.
        train_spatial_by_seed = {}
        for seed in seeds:
            seed_epochs = []
            for ep in range(1, epochs + 1):
                set_seed(seed + 100_000 + ep)
                sampler = FewShotBatchSampler(train_ds, train_ep, n_way, shot, n_query, seed=seed + ep)
                loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)
                ep_batches = []
                with torch.inference_mode():
                    for images, _ in loader:
                        ep_batches.append(spatial_features(backbone, images.to(device)).cpu())
                seed_epochs.append(ep_batches)
            train_spatial_by_seed[seed] = seed_epochs

        for spec in model_specs:
            mid = spec["model_id"]
            for seed in seeds:
                set_seed(seed)
                model = FewShotModel(
                    method=spec["method"],
                    pretrained=False,
                    metric=spec["metric"],
                    episode_standardization=False,
                    shrinkage=0.5,
                    temperature=temp,
                    learnable_temperature=False,
                    local_k=spec["local_k"],
                    local_weight=spec["local_weight"],
                    fce_steps=5,
                    adapter=True,
                    fusion_scale=spec["fusion_scale"],
                    local_mode=spec["local_mode"],
                ).to(device)
                model.backbone.load_state_dict(backbone_state_cpu, strict=True)
                model.backbone_load_info = backbone_load_info
                model.model_config["pretrained"] = True
                trainable_names = configure_trainable_scope(model, config["trainable_scope"])
                trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                if trainable_params != 262144 or trainable_names != ["adapter.weight"]:
                    raise ValueError(f"Trainable parameter scope mismatch for {mid}: {trainable_params} ({trainable_names})")

                optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
                labels = torch.arange(n_way, device=device).repeat_interleave(n_query)

                sel_plan, sel_plan_path, sel_digest = selection_plans[(shot, seed)]
                conf_plan, conf_plan_path, conf_digest = confirmation_plans[(shot, seed)]

                training_config = {
                    "stage": "episodic",
                    "seed": seed,
                    "n_way": n_way,
                    "k_shot": shot,
                    "n_query": n_query,
                    "image_size": config["image_size"],
                    "train_episodes_per_epoch": train_ep,
                    "eval_episodes": eval_ep,
                    "epochs": epochs,
                    "supervised_epochs": 0,
                    "batch_size": config["batch_size"],
                    "learning_rate": lr,
                    "trainable_scope": config["trainable_scope"],
                    "trainable_parameters": trainable_params,
                    "trainable_parameter_names": trainable_names,
                    "split_hashes": manifest_hashes,
                    "weight_source": backbone_load_info["url"],
                    "train_classes_sha256": train_classes_hash,
                    "backbone_load_info": backbone_load_info,
                    "code_fingerprint_sha256": code_hash,
                }

                run_dir = output_dir / "runs" / f"{mid}_{n_way}way_{shot}shot_seed{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                best_path = run_dir / "best.pt"

                best_val_acc = -1.0
                best_epoch = 0
                best_adapter_weight = None
                history = []

                # Evaluate Epoch 0 (initial identity adapter) for reference curve
                model.eval()
                with torch.inference_mode():
                    ep0_metrics = []
                    for batch in sel_plan["batches"]:
                        raw_sp = torch.stack([val_embeddings[i] for i in batch]).to(device)
                        logits = _forward_from_spatial(model, raw_sp, n_way, shot, n_query)
                        ep0_metrics.append(evaluation_metrics(logits, labels))
                    val0 = aggregate_episode_metrics(ep0_metrics)
                history.append({"phase": "init", "epoch": 0, "train_accuracy": None, "val_selection_accuracy": val0["accuracy"], "val_selection_nll": val0["nll"]})

                # Episodic training loop (Epochs 1..epochs)
                for ep in range(1, epochs + 1):
                    model.train()
                    model.backbone.eval()
                    train_ep_metrics = []
                    for raw_sp in train_spatial_by_seed[seed][ep - 1]:
                        raw_sp = raw_sp.to(device)
                        logits = _forward_from_spatial(model, raw_sp, n_way, shot, n_query)
                        loss = F.cross_entropy(logits, labels)
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                        train_ep_metrics.append(evaluation_metrics(logits, labels))
                    tr_agg = aggregate_episode_metrics(train_ep_metrics)

                    model.eval()
                    val_ep_metrics = []
                    with torch.inference_mode():
                        for batch in sel_plan["batches"]:
                            raw_sp = torch.stack([val_embeddings[i] for i in batch]).to(device)
                            logits = _forward_from_spatial(model, raw_sp, n_way, shot, n_query)
                            val_ep_metrics.append(evaluation_metrics(logits, labels))
                    val_agg = aggregate_episode_metrics(val_ep_metrics)
                    history.append({
                        "phase": "episodic",
                        "epoch": ep,
                        "train_accuracy": tr_agg["accuracy"],
                        "train_nll": tr_agg["nll"],
                        "val_selection_accuracy": val_agg["accuracy"],
                        "val_selection_nll": val_agg["nll"],
                    })
                    if val_agg["accuracy"] > best_val_acc:
                        best_val_acc = val_agg["accuracy"]
                        best_epoch = ep
                        best_adapter_weight = model.adapter.weight.detach().cpu().clone()

                # Load best epoch weights and save standard checkpoint
                model.adapter.weight.data.copy_(best_adapter_weight.to(device))
                torch.save({
                    "model": model.state_dict(),
                    "model_config": dict(model.model_config),
                    "training_config": training_config,
                    "best_epoch": best_epoch,
                    "selected_phase": "episodic",
                    "best_val_accuracy": best_val_acc,
                    "validation_plan_hash": sel_digest,
                }, best_path)

                history_by_key[(shot, mid, seed)] = history
                (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

                # Evaluate selected checkpoint on BOTH val_selection and val_confirmation
                model.eval()
                split_summaries = {}
                with torch.inference_mode():
                    for plan_split, (plan, plan_path, digest) in [
                        ("val_selection", (sel_plan, sel_plan_path, sel_digest)),
                        ("val_confirmation", (conf_plan, conf_plan_path, conf_digest)),
                    ]:
                        ep_m_list = []
                        for episode_id, batch in enumerate(plan["batches"]):
                            raw_sp = torch.stack([val_embeddings[i] for i in batch]).to(device)
                            logits = _forward_from_spatial(model, raw_sp, n_way, shot, n_query)
                            m_std = evaluation_metrics(logits, labels)
                            m_z = evaluation_metrics(FewShotModel._align_class_scores(logits * temp), labels)
                            ep_m_list.append(m_std)
                            episode_rows.append({
                                "plan_split": plan_split,
                                "shot": shot,
                                "seed": seed,
                                "episode_id": episode_id,
                                "model_id": mid,
                                "family": spec["family"],
                                "method": spec["method"],
                                "local_mode": spec["local_mode"],
                                "local_k": spec["local_k"],
                                "local_weight": spec["local_weight"],
                                "best_epoch": best_epoch,
                                "plan_sha256": digest,
                                "accuracy": m_std["accuracy"],
                                "macro_f1": m_std["macro_f1"],
                                "nll": m_std["nll"],
                                "ece": m_std["ece"],
                                "zscore_nll": m_z["nll"],
                                "zscore_ece": m_z["ece"],
                            })
                        split_summaries[plan_split] = aggregate_episode_metrics(ep_m_list)

                run_metrics = {
                    "schema_version": 2,
                    "status": "validation_only",
                    "model_id": mid,
                    "seed": seed,
                    "model_config": dict(model.model_config),
                    "training_config": training_config,
                    "best_epoch": best_epoch,
                    "selected_phase": "episodic",
                    "best_val_accuracy": best_val_acc,
                    "val_selection_metrics": split_summaries["val_selection"],
                    "val_confirmation_metrics": split_summaries["val_confirmation"],
                    "checkpoint": str(best_path),
                    "checkpoint_sha256": sha256_file(best_path),
                    "validation_plan": str(sel_plan_path),
                    "validation_plan_hash": sel_digest,
                    "confirmation_plan": str(conf_plan_path),
                    "confirmation_plan_hash": conf_digest,
                    "device": str(device),
                    "torch_version": str(torch.__version__),
                }
                (run_dir / "metrics.json").write_text(json.dumps(run_metrics, indent=2, ensure_ascii=False), encoding="utf-8")

                # Verify full image-to-logits forward pass on seed 42 for M3c_fusion_support_norm_gate
                if seed == 42 and mid == "M3c_fusion_support_norm_gate":
                    ckpt = torch.load(best_path, map_location=device, weights_only=True)
                    reloaded = model_from_config(ckpt["model_config"], load_initial_weights=False).to(device)
                    reloaded.load_state_dict(ckpt["model"], strict=True)
                    rechecked, _ = run_episodes(reloaded, episode_loader(val_ds, sel_plan, 0), n_way, shot, n_query, device)
                    diff = abs(rechecked["accuracy"] - best_val_acc)
                    if diff > 1e-6:
                        raise ValueError(f"Full image forward pass mismatch on {best_path}: {diff}")
                    checkpoint_verifications.append({
                        "shot": shot, "model_id": mid, "seed": seed,
                        "cached_val_acc": best_val_acc, "full_image_val_acc": rechecked["accuracy"],
                        "abs_diff": diff,
                    })
                    del reloaded

            print(f"Trained {shot}-shot {mid} across seeds {seeds}", flush=True)

    del backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Summarize per-seed and 3-seed overall metrics
    grouped_seed = defaultdict(list)
    for r in episode_rows:
        grouped_seed[(r["plan_split"], r["shot"], r["seed"], r["model_id"])].append(r)

    spec_by_id = {s["model_id"]: s for s in model_specs}
    seed_rows = []
    for (plan_split, shot, seed, mid), items in sorted(grouped_seed.items()):
        spec = spec_by_id[mid]
        seed_rows.append({
            "plan_split": plan_split,
            "shot": shot,
            "seed": seed,
            "model_id": mid,
            "family": spec["family"],
            "description": spec["description"],
            "method": spec["method"],
            "local_mode": spec["local_mode"],
            "local_k": spec["local_k"],
            "local_weight": spec["local_weight"],
            "best_epoch": items[0]["best_epoch"],
            "episodes": len(items),
            "plan_sha256": items[0]["plan_sha256"],
            **{m: sum(x[m] for x in items) / len(items) for m in ("accuracy", "macro_f1", "nll", "ece", "zscore_nll", "zscore_ece")},
        })

    grouped_overall = defaultdict(list)
    for r in seed_rows:
        grouped_overall[(r["plan_split"], r["shot"], r["model_id"])].append(r)

    overall_rows = []
    for plan_split in ("val_selection", "val_confirmation"):
        for shot in config["shots"]:
            proto_seeds = sorted(grouped_overall[(plan_split, shot, "M1_global_cosine_protonet")], key=lambda x: x["seed"])
            dn4_base_seeds = sorted(grouped_overall[(plan_split, shot, "M2a_dn4_local_baseline")], key=lambda x: x["seed"])
            for spec in model_specs:
                mid = spec["model_id"]
                s_items = sorted(grouped_overall[(plan_split, shot, mid)], key=lambda x: x["seed"])
                ep_items = [r for r in episode_rows if r["plan_split"] == plan_split and r["shot"] == shot and r["model_id"] == mid]
                acc_mean, acc_std, ci_lo, ci_hi = _ci95([x["accuracy"] * 100.0 for x in s_items])
                _, _, ep_ci_lo, ep_ci_hi = _ci95([x["accuracy"] * 100.0 for x in ep_items])
                delta_vs_proto = [100.0 * (a["accuracy"] - b["accuracy"]) for a, b in zip(s_items, proto_seeds)]
                delta_vs_dn4 = [100.0 * (a["accuracy"] - b["accuracy"]) for a, b in zip(s_items, dn4_base_seeds)]
                d_proto_mean, _, d_proto_lo, d_proto_hi = _ci95(delta_vs_proto)
                d_dn4_mean, _, d_dn4_lo, d_dn4_hi = _ci95(delta_vs_dn4)

                overall_rows.append({
                    "plan_split": plan_split,
                    "shot": shot,
                    "model_id": mid,
                    "family": spec["family"],
                    "description": spec["description"],
                    "method": spec["method"],
                    "local_mode": spec["local_mode"],
                    "local_k": spec["local_k"],
                    "local_weight": spec["local_weight"],
                    "seed42_acc_pp": round(s_items[0]["accuracy"] * 100.0, 2),
                    "seed43_acc_pp": round(s_items[1]["accuracy"] * 100.0, 2),
                    "seed44_acc_pp": round(s_items[2]["accuracy"] * 100.0, 2),
                    "mean_acc_pp": round(acc_mean, 2),
                    "seed_std_pp": round(acc_std, 2),
                    "seed_ci95_low_pp": round(ci_lo, 2),
                    "seed_ci95_high_pp": round(ci_hi, 2),
                    "episode_ci95_low_pp": round(ep_ci_lo, 2),
                    "episode_ci95_high_pp": round(ep_ci_hi, 2),
                    "mean_macro_f1_pp": round(sum(x["macro_f1"] * 100.0 for x in s_items) / 3.0, 2),
                    "mean_nll": round(sum(x["nll"] for x in s_items) / 3.0, 4),
                    "mean_ece": round(sum(x["ece"] for x in s_items) / 3.0, 4),
                    "mean_zscore_nll": round(sum(x["zscore_nll"] for x in s_items) / 3.0, 4),
                    "mean_zscore_ece": round(sum(x["zscore_ece"] for x in s_items) / 3.0, 4),
                    "delta_vs_protonet_pp": round(d_proto_mean, 2),
                    "delta_vs_protonet_ci95": f"[{d_proto_lo:+.2f}, {d_proto_hi:+.2f}]",
                    "delta_vs_dn4_base_pp": round(d_dn4_mean, 2),
                    "delta_vs_dn4_base_ci95": f"[{d_dn4_lo:+.2f}, {d_dn4_hi:+.2f}]",
                })

    _write_csv(output_dir / "unified_training_episode_metrics.csv", episode_rows)
    _write_csv(output_dir / "unified_training_seed_summary.csv", seed_rows)
    _write_csv(output_dir / "unified_training_overall_summary.csv", overall_rows)
    _write_csv(records_dir / "dn4_v2_unified_seed_summary.csv", seed_rows)
    _write_csv(records_dir / "dn4_v2_unified_overall_summary.csv", overall_rows)

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _render_fig5_unified_training(history_by_key, overall_rows, fig_dir / "fig5_unified_training_and_confirmation.png")

    summary_record = {
        "schema_version": 2,
        "experiment": config["experiment_name"],
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "code_fingerprint_sha256": code_hash,
        "split_sha256": manifest_hashes,
        "trainable_parameters": 262144,
        "trainable_scope": "adapter",
        "training_budget_per_run": f"{epochs} epochs x {train_ep} episodes = {epochs * train_ep} episodes",
        "checkpoint_verifications": checkpoint_verifications,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "outputs": {
            "episode_metrics": str(output_dir / "unified_training_episode_metrics.csv"),
            "seed_summary": str(output_dir / "unified_training_seed_summary.csv"),
            "overall_summary": str(output_dir / "unified_training_overall_summary.csv"),
            "figure": str(fig_dir / "fig5_unified_training_and_confirmation.png"),
        },
    }
    (output_dir / "unified_training_record.json").write_text(
        json.dumps(summary_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (records_dir / "dn4_v2_unified_training_record.json").write_text(
        json.dumps(summary_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "completed", "output_dir": str(output_dir), "elapsed_s": summary_record["elapsed_seconds"]}, ensure_ascii=False))
    return summary_record


def _render_fig5_unified_training(history_by_key: dict, overall_rows: list[dict], save_path: Path):
    canvas = Image.new("RGB", (1160, 820), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((20, 10), "Unified Episodic Training Curves (Top) & Selection vs Independent Confirmation Accuracy (Bottom)", fill=(15, 15, 15), font=font)

    curve_models = [
        ("M1_global_cosine_protonet", "M1: Global ProtoNet", (43, 92, 143)),
        ("M2a_dn4_local_baseline", "M2a: Original DN4", (217, 95, 2)),
        ("M2b_dn4_local_norm_weighted", "M2b: DN4 NormWeighted", (117, 112, 179)),
        ("M2d_dn4_local_support_norm_gate", "M2d: DN4 SupportNormGate", (27, 158, 119)),
        ("M3c_fusion_support_norm_gate", "M3c: Fusion (NormGate)", (231, 41, 138)),
    ]

    for idx_s, shot in enumerate((1, 5)):
        ox = 45 + idx_s * 555
        oy = 42
        pw, ph = 500, 310
        ymin, ymax = (58.0, 84.0) if shot == 1 else (80.0, 96.0)
        draw.rectangle([ox, oy, ox + pw, oy + ph], outline=(80, 80, 80), fill=(250, 250, 252))
        draw.text((ox + 10, oy - 16), f"{shot}-Shot 3-Seed Mean Validation Trajectory Across Training Epochs (0..4)", fill=(20, 20, 20), font=font)

        for leg_i, (mid, label, col) in enumerate(curve_models):
            pts = []
            for ep in range(0, 5):
                vals = [history_by_key[(shot, mid, s)][ep]["val_selection_accuracy"] * 100.0 for s in (42, 43, 44)]
                m_val = sum(vals) / 3.0
                px = ox + 35 + int(ep / 4.0 * (pw - 70))
                py = oy + ph - int(np.clip((m_val - ymin) / (ymax - ymin), 0.02, 0.98) * (ph - 20))
                pts.append((px, py))
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)
            draw.line(pts, fill=col, width=2)
            draw.rectangle([ox + 14, oy + 10 + leg_i * 16, ox + 26, oy + 20 + leg_i * 16], fill=col)
            draw.text((ox + 32, oy + 9 + leg_i * 16), label, fill=(20, 20, 20), font=font)

        for ep in range(0, 5):
            px = ox + 35 + int(ep / 4.0 * (pw - 70))
            draw.text((px - 18, oy + ph + 6), f"Ep {ep}", fill=(40, 40, 40), font=font)

    # Bottom row: Selection vs Confirmation bar chart for all 8 trained models
    bar_models = [
        ("M1_global_cosine_protonet", "M1:Global"),
        ("M2a_dn4_local_baseline", "M2a:DN4"),
        ("M2b_dn4_local_norm_weighted", "M2b:NormW"),
        ("M2c_dn4_local_support_centered", "M2c:Center"),
        ("M2d_dn4_local_support_norm_gate", "M2d:Gate"),
        ("M3a_fusion_baseline_dn4", "M3a:Fuse0"),
        ("M3b_fusion_norm_weighted", "M3b:FuseNW"),
        ("M3c_fusion_support_norm_gate", "M3c:FuseGate"),
    ]
    for idx_s, shot in enumerate((1, 5)):
        ox = 45 + idx_s * 555
        oy = 420
        pw, ph = 500, 330
        ymin, ymax = (60.0, 86.0) if shot == 1 else (82.0, 97.0)
        draw.rectangle([ox, oy, ox + pw, oy + ph], outline=(80, 80, 80), fill=(250, 250, 252))
        draw.text((ox + 10, oy - 16), f"{shot}-Shot Trained Models: Selection (Blue) vs Independent Confirmation (Green)", fill=(20, 20, 20), font=font)

        sel_map = {r["model_id"]: r for r in overall_rows if r["plan_split"] == "val_selection" and r["shot"] == shot}
        conf_map = {r["model_id"]: r for r in overall_rows if r["plan_split"] == "val_confirmation" and r["shot"] == shot}

        step = pw // len(bar_models)
        bw = 18
        for i, (mid, s_lbl) in enumerate(bar_models):
            v_sel = sel_map[mid]["mean_acc_pp"]
            v_conf = conf_map[mid]["mean_acc_pp"]
            cx = ox + i * step + step // 2
            h_sel = int(np.clip((v_sel - ymin) / (ymax - ymin), 0.02, 0.98) * ph)
            h_conf = int(np.clip((v_conf - ymin) / (ymax - ymin), 0.02, 0.98) * ph)
            draw.rectangle([cx - bw - 1, oy + ph - h_sel, cx - 1, oy + ph], fill=(43, 92, 143))
            draw.rectangle([cx + 1, oy + ph - h_conf, cx + bw + 1, oy + ph], fill=(27, 158, 119))
            draw.text((cx - bw - 4, oy + ph - h_sel - 13), f"{v_sel:.1f}", fill=(25, 60, 110), font=font)
            draw.text((cx + 1, oy + ph - h_conf - 13), f"{v_conf:.1f}", fill=(15, 110, 80), font=font)
            draw.text((cx - 24, oy + ph + 8), s_lbl, fill=(20, 20, 20), font=font)

        draw.rectangle([ox + 14, oy + 10, ox + 26, oy + 20], fill=(43, 92, 143))
        draw.text((ox + 32, oy + 9), "Selection Plan (seed+10000)", fill=(20, 20, 20), font=font)
        draw.rectangle([ox + 230, oy + 10, ox + 242, oy + 20], fill=(27, 158, 119))
        draw.text((ox + 248, oy + 9), "Confirmation Plan (seed+20000)", fill=(20, 20, 20), font=font)

    canvas.save(save_path)


if __name__ == "__main__":
    main()
