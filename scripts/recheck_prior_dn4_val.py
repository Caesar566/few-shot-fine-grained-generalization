"""Re-run saved short-budget CUB checkpoints on their original val plans only."""

import argparse
import csv
import json
from pathlib import Path

import torch

from pattern_recognition_coursework.data.cub_dataset import CUBFewShotDataset, get_cub_transforms
from pattern_recognition_coursework.data.episodes import load_or_create_plan, plan_hash
from pattern_recognition_coursework.engine.experiment import (
    PROJECT_ROOT, episode_loader, model_from_config, project_output, run_episodes,
    sha256_file,
)


def _records():
    choices = {
        (1, "dn4"): "cub_method_ablation_v1",
        (5, "dn4"): "cub_method_ablation_v1",
        (5, "global_cosine"): "cub_5shot_selection_v1",
        (5, "legacy_fusion"): "cub_5shot_selection_v1",
    }
    for (shot, method), group in choices.items():
        found = {}
        for path in sorted((PROJECT_ROOT / "outputs" / group / "runs").glob("*/metrics.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            model_config = record["model_config"]
            training = record["training_config"]
            if training["k_shot"] != shot or training["n_way"] != 5 or training["n_query"] != 1:
                continue
            if record.get("status") != "validation_only" or training["train_episodes_per_epoch"] != 30 or training["epochs"] != 3:
                continue
            if method == "dn4" and model_config["method"] != "dn4":
                continue
            if method == "global_cosine" and not (model_config["method"] == "protonet" and model_config["metric"] == "cosine"
                                                    and not model_config["learnable_temperature"]):
                continue
            if method == "legacy_fusion" and not (model_config["method"] == "global_local" and model_config["local_weight"] == 0.5):
                continue
            if record["seed"] in found:
                raise ValueError(f"Ambiguous prior run for {shot}-shot {method} seed {record['seed']}")
            found[record["seed"]] = (path, record)
        if set(found) != {42, 43, 44}:
            raise ValueError(f"Missing prior runs for {shot}-shot {method}: {sorted(found)}")
        for seed in (42, 43, 44):
            yield shot, method, seed, *found[seed]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/cub_dn4_fusion_v1/prior_checkpoint_recheck.csv")
    args = parser.parse_args(argv)
    output = project_output(args.output)
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device("cuda" if args.device == "cuda" or args.device == "auto" and torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    data_root = PROJECT_ROOT / "data/raw/CUB_200_2011"
    splits_dir = PROJECT_ROOT / "data/splits"
    val = CUBFewShotDataset(data_root, splits_dir / "val_images.txt", get_cub_transforms(224, False))
    train = CUBFewShotDataset(data_root, splits_dir / "train_images.txt")
    if set(train.classes) & set(val.classes):
        raise ValueError("Train/val classes overlap")
    expected_hashes = {part: sha256_file(splits_dir / f"{part}_images.txt") for part in ("train", "val")}
    rows = []
    for shot, method, seed, path, record in _records():
        training = record["training_config"]
        for part, digest in expected_hashes.items():
            if training["split_hashes"][part] != digest:
                raise ValueError(f"{part} manifest changed for {path}")
        plan_path = Path(record["validation_plan"])
        if not plan_path.is_file():
            raise FileNotFoundError(plan_path)
        plan = load_or_create_plan(plan_path, val, 5, shot, 1, 30, seed + 10000)
        digest = plan_hash(plan)
        if digest != record["validation_plan_hash"]:
            raise ValueError(f"Validation plan mismatch for {path}")
        checkpoint_path = Path(record["checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model = model_from_config(checkpoint["model_config"], load_initial_weights=False).to(device)
        model.load_state_dict(checkpoint["model"], strict=True)
        metrics, _ = run_episodes(model, episode_loader(val, plan), 5, shot, 1, device)
        rows.append({
            "shot": shot, "seed": seed, "method": method,
            "plan_sha256": digest, "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "recorded_best_val_accuracy": record["best_val_accuracy"],
            "rechecked_val_accuracy": metrics["accuracy"],
            "absolute_difference": abs(metrics["accuracy"] - record["best_val_accuracy"]),
            "nll": metrics["nll"], "ece": metrics["ece"],
            "macro_f1": metrics["macro_f1"], "episodes": metrics["episodes"],
        })
        print(f"{shot}-shot {method} seed {seed}: stored={record['best_val_accuracy']:.4f} rechecked={metrics['accuracy']:.4f}", flush=True)
        del model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if max(row["absolute_difference"] for row in rows) > 1e-6:
        raise ValueError("Prior validation accuracy did not reproduce; inspect CSV")
    print(f"Rechecked {len(rows)} checkpoints on CUB val only: {output}")


if __name__ == "__main__":
    main()
