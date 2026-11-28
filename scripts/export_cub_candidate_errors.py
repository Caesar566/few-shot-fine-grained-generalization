"""Reproduce paired CUB validation predictions and export cases for review."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from pattern_recognition_coursework.data.cub_dataset import CUBFewShotDataset, get_cub_transforms
from pattern_recognition_coursework.data.episodes import plan_hash, validate_plan
from pattern_recognition_coursework.engine.experiment import (
    PROJECT_ROOT, episode_loader, model_from_config, project_output, run_episodes, sha256_file,
)


MODELS = ("M1_global_cosine_protonet", "M3c_fusion_support_norm_gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/cub_candidate_errors_v1")
    args = parser.parse_args()
    output = project_output(args.output)
    if output.exists():
        parser.error(f"Output already exists: {output}")
    source = PROJECT_ROOT / "outputs/cub_dn4_unified_v2"
    root = PROJECT_ROOT / "data/raw/CUB_200_2011"
    manifest = PROJECT_ROOT / "data/splits/val_images.txt"
    manifest_hash = sha256_file(manifest)
    dataset = CUBFewShotDataset(root, manifest, get_cub_transforms(224, False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {"split": "cub_val_confirmation", "manifest_sha256": manifest_hash,
               "device": str(device), "runs": [], "paired": []}
    cases = []
    confusion = Counter()
    for shot in (1, 5):
        for seed in (42, 43, 44):
            plan_file, = (source / "episodes").glob(f"cub_val_5way_{shot}shot_1query_30ep_seed{20000 + seed}_*.json")
            plan = json.loads(plan_file.read_text(encoding="utf-8"))
            validate_plan(plan, dataset, 5, shot, 1, 30)
            digest = plan_hash(plan)
            predictions = {}
            for model_id in MODELS:
                run = source / "runs" / f"{model_id}_5way_{shot}shot_seed{seed}"
                record = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
                path = run / "best.pt"
                checkpoint_hash = sha256_file(path)
                if (digest != record["confirmation_plan_hash"]
                        or manifest_hash != record["training_config"]["split_hashes"]["val"]
                        or checkpoint_hash != record["checkpoint_sha256"]):
                    raise ValueError(f"Experiment artifact changed: {run}")
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                model = model_from_config(checkpoint["model_config"], load_initial_weights=False).to(device)
                model.load_state_dict(checkpoint["model"], strict=True)
                metrics, predictions[model_id] = run_episodes(
                    model, episode_loader(dataset, plan), 5, shot, 1, device, collect_predictions=True,
                )
                if abs(metrics["accuracy"] - record["val_confirmation_metrics"]["accuracy"]) > 1e-6:
                    raise ValueError(f"Stored accuracy did not reproduce: {run}")
                summary["runs"].append({"shot": shot, "seed": seed, "model": model_id,
                                        "accuracy": metrics["accuracy"], "plan_sha256": digest,
                                        "checkpoint_sha256": checkpoint_hash})
                print(f"{shot}-shot {seed} {model_id}: {metrics['accuracy']:.4f}", flush=True)
            outcomes = Counter()
            for episode_id, batch in enumerate(plan["batches"]):
                support = batch[:5 * shot]
                classes = [dataset.classes[dataset.samples[i][1]] for i in support[::shot]]
                for slot, query in enumerate(batch[5 * shot:]):
                    image, label = dataset.samples[query]
                    truth = dataset.classes[label]
                    results = {}
                    for model_id in MODELS:
                        result = predictions[model_id][episode_id]
                        predicted = classes[result["predicted_slots"][slot]]
                        results[model_id] = {"class": predicted, "confidence": result["confidences"][slot]}
                        confusion[shot, model_id, truth, predicted] += 1
                    baseline_wrong, fusion_wrong = (results[m]["class"] != truth for m in MODELS)
                    outcome = {
                        (False, False): "both_correct", (True, True): "both_wrong",
                        (True, False): "fusion_corrected", (False, True): "fusion_introduced",
                    }[baseline_wrong, fusion_wrong]
                    outcomes[outcome] += 1
                    if baseline_wrong or fusion_wrong:
                        cases.append({
                            "shot": shot, "seed": seed, "episode_id": episode_id,
                            "plan_sha256": digest, "query": image.relative_to(root).as_posix(),
                            "truth": truth, "predictions": results, "outcome": outcome,
                            "support": {name: [dataset.samples[i][0].relative_to(root).as_posix()
                                               for i in support[j * shot:(j + 1) * shot]]
                                        for j, name in enumerate(classes)},
                        })
            summary["paired"].append({"shot": shot, "seed": seed, "counts": dict(outcomes)})
    summary["species_confusion"] = [
        {"shot": shot, "model": model, "truth": truth, "predicted": predicted, "count": count}
        for (shot, model, truth, predicted), count in sorted(confusion.items())
    ]
    output.mkdir(parents=True, exist_ok=False)
    (output / "errors.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases), encoding="utf-8",
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
