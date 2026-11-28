"""Stage 07 training & evaluation executors for Ablations A, B, C, and D."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Sampler, TensorDataset

from pattern_recognition_coursework.analysis.metrics import aggregate_episode_metrics, evaluation_metrics
from pattern_recognition_coursework.data.cub_dataset import FewShotBatchSampler, get_cub_transforms
from pattern_recognition_coursework.data.episodes import load_or_create_plan, plan_hash
from pattern_recognition_coursework.engine.experiment import configure_trainable_scope, set_seed
from pattern_recognition_coursework.engine.stage07_data_and_eval import (
    CUBCleanDataset,
    NABirdsFrozenDataset,
    ROOT,
    enforce_d_drive_environment,
    evaluate_episodes_from_features,
    extract_features_for_indices,
    sha256_file,
)
from pattern_recognition_coursework.models.backbones.resnet import SupervisedResNet18, spatial_features
from pattern_recognition_coursework.models.few_shot import FewShotModel
from pattern_recognition_coursework.models.metrics.episode import prototype_scores
from pattern_recognition_coursework.models.metrics.shared_covariance import pooled_diagonal_covariance


class EpochGeneratorRandomSampler(Sampler[int]):
    """Yield torch.randperm(n, generator=G) with an updatable seed per epoch."""

    def __init__(self, n_samples: int, base_seed: int):
        self.n_samples = n_samples
        self.base_seed = base_seed
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.base_seed + self.epoch)
        return iter(torch.randperm(self.n_samples, generator=g).tolist())

    def __len__(self) -> int:
        return self.n_samples


def _atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _preload_val_tensor_subset(val_ds: CUBCleanDataset, unique_indices: list[int]) -> torch.Tensor:
    tensors = [val_ds[idx][0] for idx in unique_indices]
    return torch.stack(tensors, dim=0)


def _fast_val_cosine_episodes(
    backbone: nn.Module,
    val_images_tensor: torch.Tensor,
    row_for_idx: dict[int, int],
    plan: dict,
    n_way: int,
    k_shot: int,
    n_query: int,
    device: torch.device,
    *,
    adapter: nn.Module | None = None,
    temperature: float = 1.0,
    precomputed_backbone_feats: torch.Tensor | None = None,
) -> dict:
    """Exact batch-encoded unseen-class cosine prototype validation."""
    backbone.eval()
    if adapter is not None:
        adapter.eval()
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        if precomputed_backbone_feats is not None:
            feats = precomputed_backbone_feats.to(device)
        else:
            chunks = []
            for chunk in val_images_tensor.split(128):
                chunks.append(backbone(chunk.to(device, non_blocking=True)))
            feats = torch.cat(chunks, dim=0)
        if adapter is not None:
            feats = adapter(feats)

        labels = np.repeat(np.arange(n_way, dtype=np.int64), n_query)
        sup_cnt = n_way * k_shot
        ep_metrics = []
        for batch in plan["batches"]:
            mapped = [row_for_idx[i] for i in batch]
            ep_f = feats[mapped]
            logits = prototype_scores(ep_f[:sup_cnt], ep_f[sup_cnt:], n_way, k_shot, "cosine") / temperature
            ep_metrics.append(evaluation_metrics(logits, labels))
    res = aggregate_episode_metrics(ep_metrics)
    res["loss"] = res["nll"]
    return res


def train_stage07_supervised_seed(
    *,
    init_name: str,
    seed: int,
    cfg: dict,
    train_ds: CUBCleanDataset,
    val_ds: CUBCleanDataset,
    device: torch.device,
) -> Path:
    """Train missing seed (43 or 44) under the exact Stage 04 50-epoch supervised protocol."""
    enforce_d_drive_environment()
    out_root = ROOT / cfg["paths"]["output_dir"] / "backbone" / "runs" / f"supervised_{init_name}_seed{seed}"
    result_file = out_root / "result.json"
    best_ckpt = out_root / "checkpoints" / "best.pth"
    if result_file.is_file() and best_ckpt.is_file():
        saved_res = json.loads(result_file.read_text(encoding="utf-8"))
        if saved_res.get("status") == "completed":
            print(f"[REUSE] Stage07 supervised {init_name} seed={seed} already completed (best_epoch={saved_res['best_epoch']}, val_acc={saved_res['best_validation_accuracy']:.4f})")
            return best_ckpt

    sup_cfg = cfg["ablation_a_backbone"]["supervised_protocol"]
    if init_name == "imagenet":
        weights_path = str(ROOT / cfg["paths"]["imagenet_weights"])
    elif init_name == "simclr":
        weights_path = str(ROOT / cfg["paths"]["simclr_weights"])
    elif init_name == "random":
        weights_path = None
    else:
        raise ValueError(f"Unknown init_name: {init_name}")

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "checkpoints").mkdir(exist_ok=True)
    (out_root / "logs").mkdir(exist_ok=True)

    set_seed(seed)
    torch.use_deterministic_algorithms(bool(sup_cfg["deterministic"]))

    val_plan = load_or_create_plan(
        out_root / "validation_plan.json",
        val_ds,
        cfg["n_way"],
        1,
        cfg["n_query"],
        sup_cfg["val_episodes"],
        seed + 10000,
    )
    unique_val = sorted({idx for b in val_plan["batches"] for idx in b})
    row_for_val = {idx: r for r, idx in enumerate(unique_val)}
    val_tensor = _preload_val_tensor_subset(val_ds, unique_val)

    model = SupervisedResNet18(len(train_ds.classes), weights_path).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=sup_cfg["lr"],
        momentum=sup_cfg["momentum"],
        weight_decay=sup_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=sup_cfg["epochs"], eta_min=sup_cfg["min_lr"]
    )
    amp = bool(sup_cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = nn.CrossEntropyLoss()

    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from PIL import Image

    def _decode_pil_item(idx: int):
        if train_ds._jpeg_bytes is not None:
            with Image.open(BytesIO(train_ds._jpeg_bytes[idx])) as src:
                return src.convert("RGB")
        with Image.open(train_ds.samples[idx][0]) as src:
            return src.convert("RGB")

    history: list[dict] = []
    best_acc = -1.0
    best_epoch = 0
    step = 0
    run_start = time.perf_counter()
    bs = int(sup_cfg["batch_size"])
    micro_bs = min(bs, 64)

    print(f"[TRAIN] Starting Stage04-protocol supervised run: init={init_name}, seed={seed}, epochs={sup_cfg['epochs']} (bs={bs}, micro_bs={micro_bs})")
    with ThreadPoolExecutor(max_workers=8) as decode_pool:
        for epoch in range(1, sup_cfg["epochs"] + 1):
            set_seed(seed + epoch)
            perm_gen = torch.Generator().manual_seed(seed + epoch)
            perm = torch.randperm(len(train_ds), generator=perm_gen).tolist()
            batches_idx = [perm[i : i + bs] for i in range(0, len(perm), bs)]

            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            ep_start = time.perf_counter()
            loss_sum = 0.0
            correct = 0
            samples = 0
            skipped = 0
            norms: list[float] = []
            used_lr = optimizer.param_groups[0]["lr"]

            for b_indices in batches_idx:
                pils = list(decode_pool.map(_decode_pil_item, b_indices))
                imgs_cpu = torch.stack([train_ds.transform(im) for im in pils], dim=0)
                lbls_cpu = torch.tensor([train_ds.samples[ii][1] for ii in b_indices], dtype=torch.int64)

                optimizer.zero_grad(set_to_none=True)
                total_b = len(b_indices)
                batch_loss_val = 0.0
                batch_corr = 0
                for m_start in range(0, total_b, micro_bs):
                    mb_imgs = imgs_cpu[m_start : m_start + micro_bs].to(device, non_blocking=True)
                    mb_lbls = lbls_cpu[m_start : m_start + micro_bs].to(device, non_blocking=True)
                    weight = len(mb_lbls) / total_b
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                        mb_logits = model(mb_imgs)
                        mb_loss = loss_fn(mb_logits, mb_lbls)
                    scaler.scale(mb_loss * weight).backward()
                    batch_loss_val += float(mb_loss.detach()) * len(mb_lbls)
                    batch_corr += int((mb_logits.detach().argmax(1) == mb_lbls).sum())

                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), sup_cfg["grad_clip"])
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < prev_scale:
                    skipped += 1
                if torch.isfinite(norm):
                    norms.append(float(norm))
                samples += total_b
                loss_sum += batch_loss_val
                correct += batch_corr
                step += 1

            vm = _fast_val_cosine_episodes(
                model.backbone, val_tensor, row_for_val, val_plan, cfg["n_way"], 1, cfg["n_query"], device
            )
            scheduler.step()
            ep_sec = time.perf_counter() - ep_start
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0

            row = {
                "epoch": epoch,
                "train_loss": loss_sum / samples,
                "train_accuracy": correct / samples,
                "val_loss": vm["loss"],
                "val_accuracy": vm["accuracy"],
                "val_macro_f1": vm["macro_f1"],
                "lr": used_lr,
                "grad_norm": float(np.mean(norms)) if norms else 0.0,
                "amp_skipped_steps": skipped,
                "gpu_peak_memory_mb": float(peak_mb),
                "seconds": float(ep_sec),
            }
            history.append(row)

            if vm["accuracy"] > best_acc:
                best_acc = vm["accuracy"]
                best_epoch = epoch
                state = {
                    "schema": "supervised-cub-v1",
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "step": step,
                    "initialization": init_name,
                    "seed": seed,
                    "config": sup_cfg,
                    "validation": vm,
                    "validation_kind": "unseen-class episodic cosine prototypes",
                    "validation_plan_hash": plan_hash(val_plan),
                    "best_accuracy": best_acc,
                    "best_epoch": best_epoch,
                }
                _atomic_torch_save(state, best_ckpt)

            if epoch in (1, 5, 10, 20, 30, 40, 50):
                print(
                    f"  [{init_name} s{seed}] ep {epoch:02d}/50 | tr_loss={row['train_loss']:.4f} tr_acc={row['train_accuracy']*100:.1f}% "
                    f"| val_acc={row['val_accuracy']*100:.2f}% (best={best_acc*100:.2f}%@ep{best_epoch}) | {ep_sec:.2f}s"
                )

    total_sec = time.perf_counter() - run_start
    _atomic_torch_save(
        {"model": model.state_dict(), "epoch": sup_cfg["epochs"], "best_epoch": best_epoch, "best_accuracy": best_acc},
        out_root / "checkpoints" / "last.pth",
    )

    best_saved = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    backbone_only = {k.removeprefix("backbone."): v for k, v in best_saved["model"].items() if k.startswith("backbone.")}
    backbone_export = out_root / "checkpoints" / "backbone_best.pth"
    _atomic_torch_save(backbone_only, backbone_export)

    with (out_root / "logs" / "epochs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    (out_root / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (out_root / "config.json").write_text(
        json.dumps({"initialization": init_name, "seed": seed, "weights": weights_path, **sup_cfg}, indent=2) + "\n",
        encoding="utf-8",
    )
    res_obj = {
        "status": "completed",
        "initialization": init_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_acc,
        "total_training_seconds": float(total_sec),
        "best_checkpoint": str(best_ckpt.relative_to(ROOT)).replace("\\", "/"),
        "best_checkpoint_sha256": sha256_file(best_ckpt),
        "backbone_export": str(backbone_export.relative_to(ROOT)).replace("\\", "/"),
        "backbone_export_sha256": sha256_file(backbone_export),
    }
    result_file.write_text(json.dumps(res_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return best_ckpt


def evaluate_supervised_backbone_checkpoint(
    *,
    init_name: str,
    seed: int,
    best_ckpt: Path,
    cfg: dict,
    cub_train_eval_ds: CUBCleanDataset,
    cub_val_ds: CUBCleanDataset,
    nabirds_ds: NABirdsFrozenDataset,
    cub_plans: dict[int, dict],
    nab_plans: dict[int, dict],
    device: torch.device,
) -> None:
    """Evaluate a Stage04-protocol checkpoint on CUB Val (600ep) and NABirds (600ep) for Distances & Representations."""
    eval_root = ROOT / cfg["paths"]["output_dir"] / "backbone" / "eval" / f"{init_name}_seed{seed}"
    done_marker = eval_root / "completed.json"
    if done_marker.is_file():
        print(f"[REUSE] Evaluation already completed for {init_name} seed={seed}")
        return

    cache_dir = ROOT / cfg["paths"]["feature_cache_dir"] / f"supervised_{init_name}_seed{seed}"
    saved = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    backbone_state = {k.removeprefix("backbone."): v for k, v in saved["model"].items() if k.startswith("backbone.")}

    scorer = FewShotModel(method="protonet", pretrained=False, metric="cosine").to(device)
    scorer.backbone.load_state_dict(backbone_state, strict=True)
    scorer.eval()
    for p in scorer.parameters():
        p.requires_grad_(False)

    def enc_fn(imgs: torch.Tensor, *, need_local: bool = False):
        if need_local:
            maps = spatial_features(scorer.backbone, imgs)
            pooled = scorer.backbone.avgpool(maps).flatten(1)
            return maps, pooled
        return None, scorer.backbone(imgs)

    # 1. Fit Train-Shared Pooled Diagonal Covariance (for ImageNet distance ablation; also fast for all)
    diag = None
    cov_meta = None
    if init_name == "imagenet":
        all_train_idx = list(range(len(cub_train_eval_ds)))
        tr_ext = extract_features_for_indices(
            enc_fn,
            cub_train_eval_ds,
            all_train_idx,
            device,
            batch_size=128,
            workers=2,
            need_local=False,
            gap_cache_path=cache_dir / "cub_train_gap.pt",
        )
        tr_labels = torch.tensor([lbl for _, lbl in cub_train_eval_ds.samples], dtype=torch.int64)
        diag, _, cov_meta = pooled_diagonal_covariance(
            tr_ext["gap"],
            tr_labels,
            shrinkage=cfg["ablation_b_distance"]["mahalanobis"]["shrinkage"],
            relative_jitter=cfg["ablation_b_distance"]["mahalanobis"]["relative_jitter"],
            absolute_jitter=cfg["ablation_b_distance"]["mahalanobis"]["absolute_jitter"],
        )
        eval_root.mkdir(parents=True, exist_ok=True)
        (eval_root / "covariance.json").write_text(json.dumps(cov_meta, indent=2) + "\n", encoding="utf-8")

    # 2. Evaluate on CUB Val (600 episodes) and NABirds (600 episodes)
    for ds_key, ds_obj, plans_map in [
        ("cub_val", cub_val_ds, cub_plans),
        ("nabirds", nabirds_ds, nab_plans),
    ]:
        used_idx = sorted({i for sh in (1, 5) for b in plans_map[sh]["batches"] for i in b})
        row_for_idx = {idx: r for r, idx in enumerate(used_idx)}
        print(f"[EVAL] Extracting Layer4+GAP for {init_name} seed={seed} on {ds_key} ({len(used_idx)} unique images)...")
        ext = extract_features_for_indices(
            enc_fn,
            ds_obj,
            used_idx,
            device,
            batch_size=64,
            workers=2,
            need_local=True,
            gap_cache_path=cache_dir / f"{ds_key}_gap.pt",
        )
        ext_info = {
            "unique_images": len(used_idx),
            "extraction_seconds": ext["extraction_seconds"],
            "ms_per_image": ext["extraction_seconds"] * 1000.0 / max(len(used_idx), 1),
            "gpu_peak_allocated_mb": ext["gpu_peak_allocated_mb"],
            "gpu_peak_reserved_mb": ext["gpu_peak_reserved_mb"],
        }
        (eval_root / ds_key).mkdir(parents=True, exist_ok=True)
        (eval_root / ds_key / "extraction_performance.json").write_text(
            json.dumps(ext_info, indent=2) + "\n", encoding="utf-8"
        )

        for shot in (1, 5):
            shot_dir = eval_root / ds_key / f"{shot}shot"
            # Distance metrics (all 3 for imagenet; cosine for random/simclr)
            metrics_to_run = ("euclidean", "cosine", "mahalanobis") if init_name == "imagenet" else ("cosine",)
            for m_name in metrics_to_run:
                save_jsonl = (init_name == "imagenet" and seed == 43 and m_name == "cosine")
                res = evaluate_episodes_from_features(
                    dataset_samples=ds_obj.samples,
                    image_ids=ds_obj.image_ids,
                    class_names=ds_obj.classes,
                    plan=plans_map[shot],
                    row_for_index=row_for_idx,
                    gap_features=ext["gap"],
                    local_features=None,
                    mode=m_name,
                    n_way=cfg["n_way"],
                    k_shot=shot,
                    n_query=cfg["n_query"],
                    device=device,
                    temperature=1.0,
                    mahalanobis_diag=diag,
                    save_dir=shot_dir / m_name,
                    save_predictions_jsonl=save_jsonl,
                )
                res["feature_extraction_seconds"] = ext["extraction_seconds"]
                res["feature_ms_per_image"] = ext_info["ms_per_image"]
                (shot_dir / f"{m_name}_metrics.json").write_text(
                    json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )

            # Representation modes (global, local, fusion)
            for rep in ("global", "local", "fusion"):
                save_jsonl = (init_name == "imagenet" and seed == 43)
                res = evaluate_episodes_from_features(
                    dataset_samples=ds_obj.samples,
                    image_ids=ds_obj.image_ids,
                    class_names=ds_obj.classes,
                    plan=plans_map[shot],
                    row_for_index=row_for_idx,
                    gap_features=ext["gap"],
                    local_features=ext["local"],
                    mode=f"rep_{rep}",
                    n_way=cfg["n_way"],
                    k_shot=shot,
                    n_query=cfg["n_query"],
                    device=device,
                    temperature=1.0,
                    local_k=cfg["ablation_d_representation"]["local_k"],
                    query_chunk=25,
                    save_dir=shot_dir / f"rep_{rep}",
                    save_predictions_jsonl=save_jsonl,
                )
                res["feature_extraction_seconds"] = ext["extraction_seconds"]
                res["feature_ms_per_image"] = ext_info["ms_per_image"]
                (shot_dir / f"rep_{rep}_metrics.json").write_text(
                    json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
        # Free Layer4 tensor immediately after finishing dataset
        del ext

    done_marker.write_text(
        json.dumps({"status": "completed", "checkpoint": str(best_ckpt.relative_to(ROOT))}, indent=2) + "\n",
        encoding="utf-8",
    )


def run_ablation_c_and_episodic_distance(
    *,
    cfg: dict,
    cub_train_aug_ds: CUBCleanDataset,
    cub_train_eval_ds: CUBCleanDataset,
    cub_val_ds: CUBCleanDataset,
    nabirds_ds: NABirdsFrozenDataset,
    cub_plans: dict[int, dict],
    nab_plans: dict[int, dict],
    device: torch.device,
) -> None:
    """Execute 3-seed nested-prefix 5-way 1-shot episodic budget ablation (0, 90, 400, 800) + 3-seed distance eval."""
    c_cfg = cfg["ablation_c_training_budget"]
    out_c = ROOT / cfg["paths"]["output_dir"] / "training_budget"
    out_b = ROOT / cfg["paths"]["output_dir"] / "distance"
    cache_dir = ROOT / cfg["paths"]["feature_cache_dir"] / "imagenet_pretrained_raw"

    weights_path = ROOT / cfg["paths"]["imagenet_weights"]
    base_model = FewShotModel(
        method="protonet",
        pretrained=False,
        backbone_weights=weights_path,
        metric="cosine",
        temperature=c_cfg["temperature"],
        adapter=True,
    ).to(device)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    def raw_enc(imgs: torch.Tensor, *, need_local: bool = False):
        return None, base_model.backbone(imgs)

    # Extract frozen ImageNet raw GAP embeddings ONCE for CUB Train, CUB Val (600ep), CUB Val (all), and NABirds (600ep)
    print("[BUDGET C] Caching base ImageNet ResNet-18 GAP features for fast exact adapter evaluation...")
    tr_all_idx = list(range(len(cub_train_eval_ds)))
    tr_raw = extract_features_for_indices(
        raw_enc, cub_train_eval_ds, tr_all_idx, device, batch_size=128, workers=2, gap_cache_path=cache_dir / "cub_train_gap.pt"
    )
    tr_labels = torch.tensor([lbl for _, lbl in cub_train_eval_ds.samples], dtype=torch.int64)

    val_all_idx = list(range(len(cub_val_ds)))
    val_all_raw = extract_features_for_indices(
        raw_enc, cub_val_ds, val_all_idx, device, batch_size=128, workers=2, gap_cache_path=cache_dir / "cub_val_all_gap.pt"
    )
    row_val_all = {i: i for i in val_all_idx}

    cub_used_idx = sorted({i for sh in (1, 5) for b in cub_plans[sh]["batches"] for i in b})
    row_cub_600 = {idx: r for r, idx in enumerate(cub_used_idx)}
    cub_600_gap_raw = val_all_raw["gap"][cub_used_idx]

    nab_used_idx = sorted({i for sh in (1, 5) for b in nab_plans[sh]["batches"] for i in b})
    row_nab_600 = {idx: r for r, idx in enumerate(nab_used_idx)}
    nab_raw = extract_features_for_indices(
        raw_enc, nabirds_ds, nab_used_idx, device, batch_size=128, workers=2, gap_cache_path=cache_dir / "nabirds_gap.pt"
    )

    milestones = sorted(c_cfg["eval_milestones"])
    budgets = sorted(c_cfg["budgets"])
    max_budget = max(budgets)

    for seed in cfg["seeds"]:
        seed_dir = out_c / "runs" / f"seed{seed}"
        curve_csv = seed_dir / "milestone_curve.csv"
        all_ckpts_exist = curve_csv.is_file() and all(
            (seed_dir / "checkpoints" / f"best_{b}ep.pt").is_file() for b in budgets if b > 0
        )

        if not all_ckpts_exist:
            seed_dir.mkdir(parents=True, exist_ok=True)
            (seed_dir / "checkpoints").mkdir(exist_ok=True)

            val_sel_plan = load_or_create_plan(
                seed_dir / "val_selection_plan.json",
                cub_val_ds,
                c_cfg["n_way"],
                c_cfg["k_shot"],
                c_cfg["n_query"],
                c_cfg["selection_val_episodes"],
                seed + c_cfg["selection_seed_offset"],
            )

            set_seed(seed)
            train_sampler = FewShotBatchSampler(
                dataset=cub_train_aug_ds,
                episodes_per_epoch=max_budget,
                n_way=c_cfg["n_way"],
                k_shot=c_cfg["k_shot"],
                n_query=c_cfg["n_query"],
                seed=seed,
            )
            train_batches = list(train_sampler)
            (seed_dir / "train_batches_800ep.json").write_text(
                json.dumps({"seed": seed, "episodes": max_budget, "batches": train_batches}) + "\n",
                encoding="utf-8",
            )

            model = FewShotModel(
                method="protonet",
                pretrained=False,
                backbone_weights=weights_path,
                metric="cosine",
                temperature=c_cfg["temperature"],
                adapter=True,
            ).to(device)
            configure_trainable_scope(model, "adapter")
            optimizer = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad],
                lr=c_cfg["lr"],
            )

            from concurrent.futures import ThreadPoolExecutor
            from io import BytesIO
            from PIL import Image

            def _decode_ep_pil(idx: int):
                if cub_train_aug_ds._jpeg_bytes is not None:
                    with Image.open(BytesIO(cub_train_aug_ds._jpeg_bytes[idx])) as src:
                        return src.convert("RGB")
                with Image.open(cub_train_aug_ds.samples[idx][0]) as src:
                    return src.convert("RGB")

            labels_dev = torch.arange(c_cfg["n_way"], device=device).repeat_interleave(c_cfg["n_query"])

            curve_rows: list[dict] = []
            step_losses: list[float] = []
            step_accs: list[float] = []

            # Step 0 milestone (before any gradient step)
            vm0 = _fast_val_cosine_episodes(
                model.backbone,
                torch.empty(0),
                row_val_all,
                val_sel_plan,
                c_cfg["n_way"],
                c_cfg["k_shot"],
                c_cfg["n_query"],
                device,
                adapter=model.adapter,
                temperature=c_cfg["temperature"],
                precomputed_backbone_feats=val_all_raw["gap"],
            )
            best_so_far_acc = vm0["accuracy"]
            best_so_far_ep = 0
            best_adapter_state = {k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()}
            curve_rows.append({
                "seed": seed,
                "episodes_seen": 0,
                "recent_train_loss": None,
                "recent_train_acc": None,
                "val_selection_loss": vm0["loss"],
                "val_selection_acc": vm0["accuracy"],
                "val_selection_macro_f1": vm0["macro_f1"],
                "best_val_acc_so_far": best_so_far_acc,
                "best_episode_so_far": best_so_far_ep,
                "elapsed_seconds": 0.0,
            })

            t_start = time.perf_counter()
            print(f"[TRAIN C] 5-way 1-shot nested-prefix episodic run: seed={seed}, max_episodes={max_budget}")
            with ThreadPoolExecutor(max_workers=8) as ep_pool:
                for ep_idx, b_indices in enumerate(train_batches, start=1):
                    set_seed(seed * 10000 + ep_idx)
                    pils = list(ep_pool.map(_decode_ep_pil, b_indices))
                    images = torch.stack([cub_train_aug_ds.transform(im) for im in pils], dim=0).to(device, non_blocking=True)
                    model.backbone.eval()
                    model.adapter.train()
                    with torch.no_grad():
                        raw_f = model.backbone(images)
                    adapted = model.adapter(raw_f)
                    sup_cnt = c_cfg["n_way"] * c_cfg["k_shot"]
                    logits = prototype_scores(
                        adapted[:sup_cnt], adapted[sup_cnt:], c_cfg["n_way"], c_cfg["k_shot"], "cosine"
                    ) / c_cfg["temperature"]
                    loss = F.cross_entropy(logits, labels_dev)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

                    step_losses.append(float(loss.detach()))
                    step_accs.append(float((logits.detach().argmax(-1) == labels_dev).float().mean()))

                    if ep_idx in milestones:
                        elapsed = time.perf_counter() - t_start
                        vm = _fast_val_cosine_episodes(
                            model.backbone,
                            torch.empty(0),
                            row_val_all,
                            val_sel_plan,
                            c_cfg["n_way"],
                            c_cfg["k_shot"],
                            c_cfg["n_query"],
                            device,
                            adapter=model.adapter,
                            temperature=c_cfg["temperature"],
                            precomputed_backbone_feats=val_all_raw["gap"],
                        )
                        if vm["accuracy"] > best_so_far_acc:
                            best_so_far_acc = vm["accuracy"]
                            best_so_far_ep = ep_idx
                            best_adapter_state = {k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()}

                        recent_l = float(np.mean(step_losses[-30:]))
                        recent_a = float(np.mean(step_accs[-30:]))
                        curve_rows.append({
                            "seed": seed,
                            "episodes_seen": ep_idx,
                            "recent_train_loss": recent_l,
                            "recent_train_acc": recent_a,
                            "val_selection_loss": vm["loss"],
                            "val_selection_acc": vm["accuracy"],
                            "val_selection_macro_f1": vm["macro_f1"],
                            "best_val_acc_so_far": best_so_far_acc,
                            "best_episode_so_far": best_so_far_ep,
                            "elapsed_seconds": float(elapsed),
                        })
                        print(
                            f"  [Budget s{seed}] ep {ep_idx:3d}/{max_budget} | tr_loss={recent_l:.4f} tr_acc={recent_a*100:.1f}% "
                            f"| val_acc={vm['accuracy']*100:.2f}% (best={best_so_far_acc*100:.2f}%@ep{best_so_far_ep}) | {elapsed:.1f}s"
                        )

                    if ep_idx in budgets and ep_idx > 0:
                        elapsed = time.perf_counter() - t_start
                        last_adapter_state = {k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()}
                        _atomic_torch_save(
                            {
                                "schema": "stage07-episodic-budget-v1",
                                "seed": seed,
                                "budget_episodes": ep_idx,
                                "selected_episode": best_so_far_ep,
                                "best_val_selection_acc": best_so_far_acc,
                                "training_seconds": float(elapsed),
                                "adapter_state_dict": best_adapter_state,
                                "config": c_cfg,
                            },
                            seed_dir / "checkpoints" / f"best_{ep_idx}ep.pt",
                        )
                        _atomic_torch_save(
                            {
                                "schema": "stage07-episodic-budget-v1",
                                "seed": seed,
                                "budget_episodes": ep_idx,
                                "adapter_state_dict": last_adapter_state,
                                "training_seconds": float(elapsed),
                                "config": c_cfg,
                            },
                            seed_dir / "checkpoints" / f"last_{ep_idx}ep.pt",
                        )

            with curve_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
                w.writeheader()
                w.writerows(curve_rows)
            (seed_dir / "step_history.json").write_text(
                json.dumps({"losses": step_losses, "accuracies": step_accs}) + "\n", encoding="utf-8"
            )
        else:
            print(f"[REUSE] Episodic budget checkpoints already exist for seed={seed}")

        # Evaluate each budget (0, 90, 400, 800) on 600 CUB Val & 600 NABirds episodes (1-shot & 5-shot)
        for budget in budgets:
            if budget == 0:
                w_mat = torch.eye(512, dtype=torch.float32)
                tr_sec = 0.0
                sel_ep = 0
                sel_val = None
            else:
                ckpt_data = torch.load(
                    seed_dir / "checkpoints" / f"best_{budget}ep.pt", map_location="cpu", weights_only=True
                )
                w_mat = ckpt_data["adapter_state_dict"]["weight"].float()
                tr_sec = float(ckpt_data["training_seconds"])
                sel_ep = int(ckpt_data["selected_episode"])
                sel_val = float(ckpt_data["best_val_selection_acc"])

            cub_gap_adapted = cub_600_gap_raw @ w_mat.T
            nab_gap_adapted = nab_raw["gap"] @ w_mat.T

            for ds_key, ds_obj, plans_map, r_map, g_feat in [
                ("cub_val", cub_val_ds, cub_plans, row_cub_600, cub_gap_adapted),
                ("nabirds", nabirds_ds, nab_plans, row_nab_600, nab_gap_adapted),
            ]:
                for shot in (1, 5):
                    eval_dir = out_c / "eval" / f"budget_{budget}ep_seed{seed}" / ds_key / f"{shot}shot"
                    if not (eval_dir / "metrics.json").is_file():
                        save_j = (budget == 800 and seed == 42)
                        res = evaluate_episodes_from_features(
                            dataset_samples=ds_obj.samples,
                            image_ids=ds_obj.image_ids,
                            class_names=ds_obj.classes,
                            plan=plans_map[shot],
                            row_for_index=r_map,
                            gap_features=g_feat,
                            local_features=None,
                            mode="cosine",
                            n_way=cfg["n_way"],
                            k_shot=shot,
                            n_query=cfg["n_query"],
                            device=device,
                            temperature=c_cfg["temperature"],
                            save_dir=eval_dir,
                            save_predictions_jsonl=save_j,
                        )
                        res["budget_episodes"] = budget
                        res["selected_episode"] = sel_ep
                        res["val_selection_acc"] = sel_val
                        res["training_seconds"] = tr_sec
                        res["shot_eval_kind"] = "matched_1shot" if shot == 1 else "cross_shot_reeval_from_1shot_ckpt"
                        (eval_dir / "metrics.json").write_text(
                            json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                        )

            # For budget == 800 (all 3 seeds 42, 43, 44), also run full 3-distance evaluation (Euclidean, Cosine, Mahalanobis)
            if budget == 800:
                tr_gap_adapted = tr_raw["gap"] @ w_mat.T
                diag_ep, _, cov_meta_ep = pooled_diagonal_covariance(
                    tr_gap_adapted,
                    tr_labels,
                    shrinkage=cfg["ablation_b_distance"]["mahalanobis"]["shrinkage"],
                    relative_jitter=cfg["ablation_b_distance"]["mahalanobis"]["relative_jitter"],
                    absolute_jitter=cfg["ablation_b_distance"]["mahalanobis"]["absolute_jitter"],
                )
                dist_seed_dir = out_b / f"episodic_800ep_seed{seed}"
                dist_seed_dir.mkdir(parents=True, exist_ok=True)
                (dist_seed_dir / "covariance.json").write_text(json.dumps(cov_meta_ep, indent=2) + "\n", encoding="utf-8")

                for ds_key, ds_obj, plans_map, r_map, g_feat in [
                    ("cub_val", cub_val_ds, cub_plans, row_cub_600, cub_gap_adapted),
                    ("nabirds", nabirds_ds, nab_plans, row_nab_600, nab_gap_adapted),
                ]:
                    for shot in (1, 5):
                        for m_name in ("euclidean", "cosine", "mahalanobis"):
                            m_dir = dist_seed_dir / ds_key / f"{shot}shot" / m_name
                            m_json = dist_seed_dir / ds_key / f"{shot}shot" / f"{m_name}_metrics.json"
                            if not m_json.is_file():
                                res = evaluate_episodes_from_features(
                                    dataset_samples=ds_obj.samples,
                                    image_ids=ds_obj.image_ids,
                                    class_names=ds_obj.classes,
                                    plan=plans_map[shot],
                                    row_for_index=r_map,
                                    gap_features=g_feat,
                                    local_features=None,
                                    mode=m_name,
                                    n_way=cfg["n_way"],
                                    k_shot=shot,
                                    n_query=cfg["n_query"],
                                    device=device,
                                    temperature=1.0,
                                    mahalanobis_diag=diag_ep,
                                    save_dir=m_dir,
                                    save_predictions_jsonl=False,
                                )
                                m_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
