"""Stage 07 D-drive environment guard, CRLF-safe dataset loaders, and unified evaluator."""
from __future__ import annotations

import csv
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]


def enforce_d_drive_environment() -> dict[str, str]:
    """Pin all process-local temp/cache directories strictly onto D: drive."""
    root_str = str(ROOT)
    if not root_str.lower().startswith("d:"):
        raise RuntimeError(f"Workspace must reside on D: drive, got: {root_str}")
    tmp_dir = ROOT / ".tmp"
    torch_home = ROOT / "data/cache/torch"
    hf_home = ROOT / "data/cache/hf"
    pip_cache = ROOT / "data/cache/pip"
    uv_cache = ROOT.parent / ".uv_cache"
    for folder in (tmp_dir, torch_home, hf_home, pip_cache):
        folder.mkdir(parents=True, exist_ok=True)
    env_map = {
        "TMP": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "TORCH_HOME": str(torch_home),
        "HF_HOME": str(hf_home),
        "PIP_CACHE_DIR": str(pip_cache),
        "UV_CACHE_DIR": str(uv_cache),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }
    for key, val in env_map.items():
        os.environ[key] = val
    return env_map


enforce_d_drive_environment()

import numpy as np
from PIL import Image
from scipy.special import logsumexp
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from pattern_recognition_coursework.analysis.episodic_statistics import accuracy_summary
from pattern_recognition_coursework.analysis.metrics import evaluation_metrics
from pattern_recognition_coursework.data.cub_dataset import get_cub_transforms
from pattern_recognition_coursework.data.nabirds import _ancestors, _safe_image_path, load_nabirds_metadata
from pattern_recognition_coursework.models.metrics.episode import prototype_scores
from pattern_recognition_coursework.models.metrics.representation import representation_scores
from pattern_recognition_coursework.models.metrics.shared_covariance import (
    pooled_diagonal_covariance,
    shared_diagonal_mahalanobis_scores,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def matches_text_hash(path: Path, expected_sha256: str) -> bool:
    """Match exact raw SHA256 or LF-normalized SHA256 (for Windows autocrlf checkouts)."""
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) == expected_sha256:
        return True
    return sha256_bytes(raw.replace(b"\r\n", b"\n")) == expected_sha256


def verify_cub_clean_manifest(data_root: Path, splits_dir: Path) -> dict:
    """Verify cub_clean_v1 dedup_manifest.json with CRLF-safe text hash checks."""
    marker = Path(splits_dir) / "dedup_manifest.json"
    manifest = json.loads(marker.read_text(encoding="utf-8"))
    if manifest.get("state") != "complete" or manifest.get("ready_for_training_and_evaluation") is not True:
        raise ValueError("cub_clean_v1 manifest is not complete/ready")
    for name, exp_hash in manifest["output_sha256"].items():
        if not matches_text_hash(Path(splits_dir) / name, exp_hash):
            raise ValueError(f"cub_clean_v1 hash mismatch on {name}")
    for name, exp_hash in manifest["source_metadata_sha256"].items():
        if not matches_text_hash(Path(data_root) / name, exp_hash):
            raise ValueError(f"CUB source metadata mismatch on {name}")
    return manifest


class CUBCleanDataset(Dataset):
    """CRLF-safe CUB dataset matching CUBFewShotDataset sample order & label mapping."""

    def __init__(
        self,
        data_root: str | Path,
        split_file: str | Path,
        transform=None,
        *,
        preload_jpeg_bytes: bool = False,
    ):
        self.data_root = Path(data_root)
        self.split_file = Path(split_file)
        self.transform = transform
        self.clean_index_metadata = verify_cub_clean_manifest(self.data_root, self.split_file.parent)
        self.index_kind = "clean"

        images_map: dict[int, str] = {}
        for line in (self.data_root / "images.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                img_id, rel = line.strip().split(maxsplit=1)
                images_map[int(img_id)] = rel

        labels_map: dict[int, int] = {}
        for line in (self.data_root / "image_class_labels.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                img_id, cls_id = line.strip().split()
                labels_map[int(img_id)] = int(cls_id)

        classes_map: dict[int, str] = {}
        for line in (self.data_root / "classes.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                cls_id, cls_name = line.strip().split(maxsplit=1)
                classes_map[int(cls_id)] = cls_name

        split_ids = [
            int(line.strip().split()[0])
            for line in self.split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        raw_class_ids = sorted({labels_map[i] for i in split_ids})
        raw_to_local = {cid: idx for idx, cid in enumerate(raw_class_ids)}
        self.classes = [classes_map[cid] for cid in raw_class_ids]
        self.class_to_idx = {classes_map[cid]: idx for idx, cid in enumerate(raw_class_ids)}
        self.samples: list[tuple[Path, int]] = []
        self.image_ids: list[str] = []
        self.class_to_indices: dict[int, list[int]] = {idx: [] for idx in range(len(self.classes))}

        for idx, img_id in enumerate(split_ids):
            img_path = self.data_root / "images" / images_map[img_id]
            local_label = raw_to_local[labels_map[img_id]]
            self.samples.append((img_path, local_label))
            self.image_ids.append(str(img_id))
            self.class_to_indices[local_label].append(idx)

        self._jpeg_bytes: list[bytes] | None = None
        if preload_jpeg_bytes:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=8) as pool:
                self._jpeg_bytes = list(pool.map(lambda item: item[0].read_bytes(), self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        if self._jpeg_bytes is not None:
            with Image.open(BytesIO(self._jpeg_bytes[index])) as src:
                image = src.convert("RGB")
        else:
            with Image.open(path) as src:
                image = src.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


class NABirdsFrozenDataset(Dataset):
    """CRLF-safe loader for Stage 06 frozen protocol (317 species, 19,307 test images)."""

    def __init__(
        self,
        data_root: str | Path,
        manifest_path: str | Path,
        cub_train_classes: str | Path,
        taxonomy_path: str | Path,
        transform=None,
    ):
        root = Path(data_root)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if (
            manifest.get("protocol") != "nabirds-auto-conservative-ebird2026-officialtest-v1"
            or manifest.get("human_reviewed") is not False
            or manifest.get("automatic_screening") is not True
        ):
            raise ValueError("Expected Stage 06 automatic conservative non-human-reviewed protocol")
        metadata = load_nabirds_metadata(root)
        expected_meta = {**metadata["hashes"], "train_test_split.txt": sha256_file(root / "train_test_split.txt")}
        if manifest["source_metadata_sha256"] != expected_meta:
            raise ValueError("NABirds source metadata hash mismatch")
        if not matches_text_hash(Path(taxonomy_path), manifest["taxonomy_sha256"]):
            raise ValueError("Taxonomy CSV hash mismatch (even after LF normalization)")
        if not matches_text_hash(Path(cub_train_classes), manifest["cub_train_classes_sha256"]):
            raise ValueError("CUB train_classes.txt hash mismatch (even after LF normalization)")

        self.data_root = root
        self.transform = transform
        self.manifest_metadata = manifest
        self.classes = [c["name"] for c in manifest["classes"]]
        self.scientific_names = [c["scientific_name"] for c in manifest["classes"]]
        self.species_codes = [c["class_id"] for c in manifest["classes"]]
        self.class_to_idx = {c: i for i, c in enumerate(self.species_codes)}
        if set(self.species_codes) & set(manifest["excluded_cub_taxon_codes"]):
            raise ValueError("Semantically overlapping CUB species detected")

        official = {
            line.split()[0]: int(line.split()[1])
            for line in (root / "train_test_split.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        audit = {r["visual_class_id"]: r for r in manifest["visual_audit"]}
        self.samples: list[tuple[Path, int]] = []
        self.image_ids: list[str] = []
        self.records: list[dict] = []
        self.class_to_indices: dict[int, list[int]] = {i: [] for i in range(len(self.classes))}

        for row in manifest["samples"]:
            image_id = row["image_id"]
            visual = row["visual_class_id"]
            code = row["class_id"]
            if official[image_id] != 0 or metadata["images"][image_id] != row["path"]:
                raise ValueError("Official test split or path mismatch")
            if audit[visual]["decision"] != "candidate_nonoverlap" or audit[visual]["species_code"] != code:
                raise ValueError("Unapproved species mapping")
            if row["species_ancestor_id"] not in _ancestors(visual, metadata["parents"]):
                raise ValueError("Invalid hierarchy ancestor")
            label = self.class_to_idx[code]
            img_path = _safe_image_path(root, row["path"])
            if not img_path.is_file():
                raise FileNotFoundError(img_path)
            self.class_to_indices[label].append(len(self.samples))
            self.samples.append((img_path, label))
            self.image_ids.append(image_id)
            self.records.append(row)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as src:
            image = src.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def extract_features_for_indices(
    encoder_fn,
    dataset: Dataset,
    indices: list[int],
    device: torch.device,
    *,
    batch_size: int = 64,
    workers: int = 0,
    need_local: bool = False,
    gap_cache_path: Path | None = None,
) -> dict:
    """Extract FP32 [M,512] GAP features (cached to disk) and optional [M,512,7,7] Layer4."""
    if gap_cache_path is not None and gap_cache_path.is_file() and not need_local:
        payload = torch.load(gap_cache_path, map_location="cpu", weights_only=True)
        if payload["indices"] == indices:
            return {
                "gap": payload["gap"],
                "local": None,
                "indices": indices,
                "extraction_seconds": 0.0,
                "cache_hit": True,
                "gpu_peak_allocated_mb": 0.0,
                "gpu_peak_reserved_mb": 0.0,
            }

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    gap = torch.empty((len(indices), 512), dtype=torch.float32)
    local = torch.empty((len(indices), 512, 7, 7), dtype=torch.float32) if need_local else None

    from concurrent.futures import ThreadPoolExecutor

    chunks = [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]

    def _decode_chunk(chunk_idx_list: list[int]) -> torch.Tensor:
        with ThreadPoolExecutor(max_workers=8) as inner_pool:
            tensors = list(inner_pool.map(lambda ii: dataset[ii][0], chunk_idx_list))
        return torch.stack(tensors, dim=0)

    offset = 0
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False), ThreadPoolExecutor(max_workers=2) as outer_pool:
        futures = [outer_pool.submit(_decode_chunk, ch) for ch in chunks[:2]]
        next_submit = 2
        for i in range(len(chunks)):
            images = futures[i].result()
            if next_submit < len(chunks):
                futures.append(outer_pool.submit(_decode_chunk, chunks[next_submit]))
                next_submit += 1
            futures[i] = None  # free host tensor ref
            images = images.to(device, non_blocking=(device.type == "cuda"))
            maps, pooled = encoder_fn(images, need_local=need_local)
            bsz = len(images)
            gap[offset : offset + bsz] = pooled.detach().cpu()
            if need_local and local is not None:
                local[offset : offset + bsz] = maps.detach().cpu()
            offset += bsz

    elapsed = time.perf_counter() - started
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    peak_res = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0

    if gap_cache_path is not None:
        gap_cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = gap_cache_path.with_suffix(".tmp")
        torch.save({"indices": indices, "gap": gap}, tmp)
        os.replace(tmp, gap_cache_path)

    return {
        "gap": gap,
        "local": local,
        "indices": indices,
        "extraction_seconds": elapsed,
        "cache_hit": False,
        "gpu_peak_allocated_mb": float(peak_alloc),
        "gpu_peak_reserved_mb": float(peak_res),
    }


def compute_species_macro_f1(species_conf: np.ndarray) -> tuple[float, float]:
    """Return (macro_f1_over_all_classes, macro_f1_over_evaluated_classes)."""
    denom = species_conf.sum(axis=0) + species_conf.sum(axis=1)
    f1 = np.divide(2.0 * np.diag(species_conf), denom, out=np.zeros(len(denom), dtype=np.float64), where=denom > 0)
    active = species_conf.sum(axis=1) > 0
    f1_all = float(f1.mean())
    f1_active = float(f1[active].mean()) if active.any() else 0.0
    return f1_all, f1_active


def evaluate_episodes_from_features(
    *,
    dataset_samples: list[tuple[Path, int]],
    image_ids: list[str],
    class_names: list[str],
    plan: dict,
    row_for_index: dict[int, int],
    gap_features: torch.Tensor,
    local_features: torch.Tensor | None,
    mode: str,
    n_way: int,
    k_shot: int,
    n_query: int,
    device: torch.device,
    temperature: float = 1.0,
    mahalanobis_diag: torch.Tensor | None = None,
    local_k: int = 3,
    query_chunk: int = 25,
    save_dir: Path | None = None,
    save_predictions_jsonl: bool = False,
) -> dict:
    """Evaluate 600 fixed episodes for distance or representation mode and export rich diagnostics."""
    num_species = len(class_names)
    species_conf = np.zeros((num_species, num_species), dtype=np.int64)
    slot_conf = np.zeros((n_way, n_way), dtype=np.int64)
    labels_np = np.repeat(np.arange(n_way, dtype=np.int64), n_query)

    episode_rows: list[dict] = []
    ep_accs: list[float] = []
    ep_f1s: list[float] = []
    ep_nlls: list[float] = []
    ep_eces: list[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cls_start = time.perf_counter()

    jsonl_handle = None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if save_predictions_jsonl:
            jsonl_handle = (save_dir / "predictions.jsonl").open("w", encoding="utf-8")

    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            diag_dev = mahalanobis_diag.to(device) if mahalanobis_diag is not None else None
            for ep_id, batch in enumerate(plan["batches"]):
                mapped = [row_for_index[idx] for idx in batch]
                ep_gap = gap_features[mapped].to(device)
                sup_cnt = n_way * k_shot
                support_gap, query_gap = ep_gap[:sup_cnt], ep_gap[sup_cnt:]

                if mode in ("euclidean", "cosine"):
                    logits = prototype_scores(support_gap, query_gap, n_way, k_shot, mode) / temperature
                elif mode == "mahalanobis":
                    if diag_dev is None:
                        raise ValueError("mahalanobis_diag required for mahalanobis mode")
                    logits = shared_diagonal_mahalanobis_scores(support_gap, query_gap, n_way, k_shot, diag_dev) / temperature
                elif mode in ("rep_global", "rep_local", "rep_fusion"):
                    if local_features is None:
                        raise ValueError("local_features required for representation evaluation")
                    sup_loc = local_features[mapped[:sup_cnt]]
                    qry_loc = local_features[mapped[sup_cnt:]]
                    rep_out = representation_scores(
                        ep_gap, sup_loc, qry_loc, n_way, k_shot, local_k=local_k, query_chunk=query_chunk
                    )
                    key_map = {
                        "rep_global": "global_scores",
                        "rep_local": "local_scores",
                        "rep_fusion": "fusion_scores",
                    }
                    logits = rep_out[key_map[mode]] / temperature
                else:
                    raise ValueError(f"Unsupported evaluation mode: {mode}")

                m = evaluation_metrics(logits, labels_np)
                ep_accs.append(m["accuracy"])
                ep_f1s.append(m["macro_f1"])
                ep_nlls.append(m["nll"])
                ep_eces.append(m["ece"])
                slot_conf += np.asarray(m["confusion_matrix"], dtype=np.int64)

                logits_np = logits.detach().cpu().numpy().astype(np.float64)
                log_probs = logits_np - logsumexp(logits_np, axis=1, keepdims=True)
                probs = np.exp(log_probs)
                preds = probs.argmax(axis=1)
                confs = probs.max(axis=1)

                # Episode class slot -> dataset global species index
                slot_to_species = [dataset_samples[batch[c * k_shot]][1] for c in range(n_way)]
                qry_indices = batch[sup_cnt:]
                for q_i, ds_idx in enumerate(qry_indices):
                    true_slot = int(labels_np[q_i])
                    pred_slot = int(preds[q_i])
                    true_sp = dataset_samples[ds_idx][1]
                    pred_sp = slot_to_species[pred_slot]
                    species_conf[true_sp, pred_sp] += 1

                if jsonl_handle is not None:
                    q_records = []
                    for q_i, ds_idx in enumerate(qry_indices):
                        t_slot = int(labels_np[q_i])
                        p_slot = int(preds[q_i])
                        t_sp = dataset_samples[ds_idx][1]
                        p_sp = slot_to_species[p_slot]
                        q_records.append({
                            "query_pos": q_i,
                            "dataset_index": int(ds_idx),
                            "image_id": image_ids[ds_idx],
                            "true_slot": t_slot,
                            "pred_slot": p_slot,
                            "true_species_idx": int(t_sp),
                            "pred_species_idx": int(p_sp),
                            "true_species_name": class_names[t_sp],
                            "pred_species_name": class_names[p_sp],
                            "confidence": float(confs[q_i]),
                            "correct": bool(t_slot == p_slot),
                            "logits": [float(x) for x in logits_np[q_i]],
                        })
                    jsonl_handle.write(
                        json.dumps(
                            {
                                "episode_id": ep_id,
                                "slot_to_species_idx": [int(s) for s in slot_to_species],
                                "slot_to_species_name": [class_names[s] for s in slot_to_species],
                                "support_dataset_indices": [int(i) for i in batch[:sup_cnt]],
                                "support_image_ids": [image_ids[i] for i in batch[:sup_cnt]],
                                "queries": q_records,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                episode_rows.append({
                    "episode_id": ep_id,
                    "correct": int((preds == labels_np).sum()),
                    "queries": len(labels_np),
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "nll": m["nll"],
                    "ece": m["ece"],
                })
    finally:
        if jsonl_handle is not None:
            jsonl_handle.close()

    cls_seconds = time.perf_counter() - cls_start
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    peak_res = torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0

    acc_sum = accuracy_summary(ep_accs)
    sp_f1_all, sp_f1_active = compute_species_macro_f1(species_conf)

    sparse_conf = []
    nz_rows, nz_cols = np.nonzero(species_conf)
    for r, c in zip(nz_rows.tolist(), nz_cols.tolist()):
        sparse_conf.append({
            "true_species_idx": r,
            "true_species_name": class_names[r],
            "pred_species_idx": c,
            "pred_species_name": class_names[c],
            "count": int(species_conf[r, c]),
        })

    summary = {
        **acc_sum,
        "episode_macro_f1_mean": float(np.mean(ep_f1s)),
        "episode_macro_f1_std": float(np.std(ep_f1s, ddof=1)),
        "pooled_species_macro_f1_all": sp_f1_all,
        "pooled_species_macro_f1_active": sp_f1_active,
        "nll_mean": float(np.mean(ep_nlls)),
        "ece_mean": float(np.mean(ep_eces)),
        "classification_seconds": float(cls_seconds),
        "ms_per_episode": float(cls_seconds * 1000.0 / len(plan["batches"])),
        "gpu_peak_allocated_mb": float(peak_alloc),
        "gpu_peak_reserved_mb": float(peak_res),
        "episode_slot_confusion_5x5": slot_conf.tolist(),
        "episode_slot_confusion_note": "Episode-local class slots 0..4 (rows=true, cols=pred); NOT global bird species.",
        "species_count": num_species,
        "total_queries": int(species_conf.sum()),
    }

    if save_dir is not None:
        with (save_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(episode_rows[0].keys()))
            writer.writeheader()
            writer.writerows(episode_rows)
        (save_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (save_dir / "species_confusion_sparse.json").write_text(
            json.dumps(
                {
                    "num_species": num_species,
                    "class_names": class_names,
                    "entries": sparse_conf,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    return summary
