"""Paired CUB validation diagnostic for frozen global, DN4 and aligned fusion.

No train or test image is loaded. The train manifest is read only to check class
disjointness; image tensors come exclusively from CUB validation classes.
"""

import argparse
import csv
import gc
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from pattern_recognition_coursework.analysis.metrics import evaluation_metrics
from pattern_recognition_coursework.data.cub_dataset import CUBFewShotDataset, get_cub_transforms
from pattern_recognition_coursework.data.episodes import load_or_create_plan, plan_hash
from pattern_recognition_coursework.engine.experiment import (
    PROJECT_ROOT, code_fingerprint, project_output, sha256_file,
)
from pattern_recognition_coursework.models.backbones.resnet import make_backbone, spatial_features
from pattern_recognition_coursework.models.few_shot import FewShotModel
from pattern_recognition_coursework.models.metrics.episode import prototype_scores
from pattern_recognition_coursework.models.metrics.local import local_descriptor_scores


def _inside_project(relative: str) -> Path:
    return project_output(PROJECT_ROOT / relative)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No validation rows were produced")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _row(shot, seed, episode_id, name, local_k, weight, plan_digest, scores, labels):
    metrics = evaluation_metrics(scores, labels)
    return {
        "shot": shot, "seed": seed, "episode_id": episode_id,
        "method": name, "local_k": local_k, "local_weight": weight,
        "plan_sha256": plan_digest,
        "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
        "nll": metrics["nll"], "ece": metrics["ece"],
        "query_samples": metrics["samples"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/dn4_fusion_v1.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    config_path = project_output(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["schema_version"] != 1 or config["fusion_scale"] != "class_zscore":
        parser.error("This runner requires schema version 1 and class_zscore fusion")
    if config["n_way"] != 5 or config["shots"] != [1, 5] or config["image_size"] != 224:
        parser.error("This protocol fixes 5-way, 1/5-shot and 224px inputs")
    if min(config["n_query"], config["validation_episodes_per_seed"], config["batch_size"]) < 1:
        parser.error("query, episodes and batch size must be positive")
    seeds = config["seeds"]
    ks = config["top_k_candidates"]
    weights = config["fusion_weight_candidates"]
    if not seeds or len(set(seeds)) != len(seeds) or not ks or not weights:
        parser.error("candidate lists and unique seeds are required")
    if any(type(k) is not int or k < 1 or k > 49 for k in ks):
        parser.error("local-k candidates must be integers in [1, 49] for 1-shot")
    if any(not isinstance(w, (int, float)) or not 0 < w < 1 for w in weights):
        parser.error("fusion weights must be strictly between 0 and 1")
    if config["temperature"] != 1.0:
        parser.error("temperature is fixed at 1.0 for this controlled comparison")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if args.device == "cuda" or args.device == "auto" and torch.cuda.is_available() else "cpu")
    output = _inside_project(config["output_dir"])
    artifacts = [output / name for name in ("episode_metrics.csv", "summary.csv", "run_record.json")]
    if any(path.exists() for path in artifacts):
        parser.error(f"Refusing to overwrite existing results in {output}")

    data_root = _inside_project(config["data_root"])
    splits_dir = _inside_project(config["splits_dir"])
    train = CUBFewShotDataset(data_root, splits_dir / "train_images.txt")
    val = CUBFewShotDataset(data_root, splits_dir / "val_images.txt",
                            get_cub_transforms(config["image_size"], False))
    if set(train.classes) & set(val.classes):
        raise ValueError("CUB train/val classes overlap")
    if any(not image.exists() for image, _ in val.samples):
        raise FileNotFoundError("A CUB validation image is missing")
    torch.hub.set_dir(str(_inside_project("data/cache/torch")))
    weight_path = _inside_project("data/cache/torch/checkpoints/resnet18-f37072fd.pth")
    if not weight_path.is_file():
        raise FileNotFoundError("Cached ImageNet ResNet-18 V1 weights are required; no download attempted")
    manifest_hashes = {split: sha256_file(splits_dir / f"{split}_images.txt")
                       for split in ("train", "val")}
    episodes = config["validation_episodes_per_seed"]
    plan_records = {}
    needed = set()
    for shot in config["shots"]:
        for seed in seeds:
            filename = (f"cub_val_5way_{shot}shot_{config['n_query']}query_"
                        f"{episodes}ep_seed{seed + 10000}_{manifest_hashes['val'][:12]}.json")
            path = output / "episodes" / filename
            plan = load_or_create_plan(path, val, 5, shot, config["n_query"], episodes, seed + 10000)
            plan_records[(shot, seed)] = (plan, path, plan_hash(plan))
            needed.update(index for batch in plan["batches"] for index in batch)

    # Deterministic validation transform lets each image be encoded once.
    backbone = make_backbone(pretrained=True).to(device).eval()
    weight_info = backbone.backbone_load_info
    indices = sorted(needed)
    loader = DataLoader(Subset(val, indices), batch_size=config["batch_size"], shuffle=False)
    embeddings = {}
    position = 0
    with torch.inference_mode():
        for images, _ in loader:
            feature_batch = spatial_features(backbone, images.to(device)).cpu()
            if feature_batch.shape[1:] != (512, 7, 7):
                raise ValueError(f"Unexpected ResNet spatial shape: {tuple(feature_batch.shape)}")
            for feature in feature_batch:
                embeddings[indices[position]] = feature
                position += 1
    del backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    fusion = FewShotModel("global_local", metric="cosine", fusion_scale="class_zscore").to(device).eval()
    rows = []
    with torch.inference_mode():
        for (shot, seed), (plan, _, digest) in plan_records.items():
            for episode_id, batch in enumerate(plan["batches"]):
                features = torch.stack([embeddings[index] for index in batch]).to(device)
                count = 5 * shot
                support, query = features[:count], features[count:]
                global_scores = prototype_scores(support.mean((-1, -2)), query.mean((-1, -2)), 5, shot, "cosine")
                labels = torch.arange(5, device=device).repeat_interleave(config["n_query"])
                rows.append(_row(shot, seed, episode_id, "global_cosine", "", 0, digest, global_scores, labels))
                for k in ks:
                    local_scores = local_descriptor_scores(support, query, 5, shot, k)
                    rows.append(_row(shot, seed, episode_id, "dn4_local", k, 1, digest, local_scores, labels))
                    fusion.local_k = k
                    for weight in weights:
                        fusion.local_weight = weight
                        fused_scores = fusion.classify_embeddings(features, 5, shot, config["n_query"])
                        rows.append(_row(shot, seed, episode_id, "fusion_zscore", k, weight,
                                         digest, fused_scores, labels))
            print(f"validation {shot}-shot seed {seed}: {episodes} paired episodes", flush=True)
    del fusion

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["shot"], row["seed"], row["method"], row["local_k"], row["local_weight"])].append(row)
    summaries = []
    for (shot, seed, method, k, weight), group in sorted(grouped.items(), key=lambda x: str(x[0])):
        summaries.append({
            "shot": shot, "seed": seed, "method": method, "local_k": k,
            "local_weight": weight, "episodes": len(group),
            "plan_sha256": group[0]["plan_sha256"],
            **{metric: sum(item[metric] for item in group) / len(group)
               for metric in ("accuracy", "macro_f1", "nll", "ece")},
        })

    selection = {}
    for shot in config["shots"]:
        candidates = defaultdict(list)
        for row in summaries:
            if row["shot"] == shot and row["method"] == "fusion_zscore":
                candidates[(row["local_k"], row["local_weight"])].append(row)
        ranked = []
        for (k, weight), records in candidates.items():
            ranked.append((sum(r["accuracy"] for r in records) / len(records),
                           sum(r["nll"] for r in records) / len(records), k, weight))
        best = min(ranked, key=lambda item: (-item[0], item[1], item[2], item[3]))
        selection[f"{shot}shot"] = {"local_k": best[2], "local_weight": best[3],
                                   "mean_validation_accuracy": best[0], "mean_validation_nll": best[1],
                                   "selection_rule": "highest 3-seed mean val accuracy; ties lower NLL, k, weight"}

    output.mkdir(parents=True, exist_ok=True)
    _write_csv(artifacts[0], rows)
    _write_csv(artifacts[1], summaries)
    record = {
        "schema_version": 1, "status": "exploratory_validation_only_frozen_features",
        "configuration": str(config_path), "config_sha256": sha256_file(config_path),
        "code_fingerprint_sha256": code_fingerprint(),
        "dataset": "CUB-200-2011 train manifest check and val images only",
        "split_sha256": manifest_hashes, "train_classes": len(train.classes),
        "validation_classes": len(val.classes), "encoded_validation_images": len(embeddings),
        "backbone": {"architecture": "ResNet-18", "load_info": weight_info,
                     "trainable_parameters": 0},
        "device": str(device), "torch_version": str(torch.__version__),
        "new_training_episodes": 0,
        "validation_episodes_per_seed_and_shot": episodes,
        "plans": {f"{shot}shot_seed{seed}": {"path": str(path), "sha256": digest}
                  for (shot, seed), (_, path, digest) in plan_records.items()},
        "selection": selection,
        "outputs": {"episode_metrics": str(artifacts[0]), "summary": str(artifacts[1])},
        "interpretation": "Candidate comparison and selection use CUB validation classes only; not independent test results",
    }
    artifacts[2].write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "selection": selection}, ensure_ascii=False), flush=True)
    return record


if __name__ == "__main__":
    main()
