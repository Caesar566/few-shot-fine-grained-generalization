"""Summarize paired CUB validation-only temperature ablation records."""

import json
import math
from pathlib import Path
from statistics import mean

import torch


ROOT = Path(__file__).resolve().parents[1]
EVALUATIONS = ROOT / "outputs/cub_temperature_comparison_v1/evaluations"
RUNS = ROOT / "outputs/cub_temperature_v1/runs"
OUTPUT = ROOT / "reports/records/cub_temperature_v1.json"


def main():
    by_seed = {}
    for path in EVALUATIONS.rglob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["evaluation_protocol"]["target_dataset"] == "cub"
        assert record["evaluation_protocol"]["split"] == "val"
        assert record["model_config"]["method"] == "protonet"
        assert record["evaluation_protocol"]["k_shot"] == 1
        assert record["evaluation_protocol"]["episodes"] == 30
        seed = record["seed"]
        variant = "learnable" if record["model_config"]["learnable_temperature"] else "fixed"
        if variant in by_seed.setdefault(seed, {}):
            raise ValueError(f"Duplicate result: {seed} {variant}")
        by_seed[seed][variant] = {
            "accuracy": record["cub_validation"]["accuracy"],
            "nll": record["cub_validation"]["nll"],
            "ece": record["cub_validation"]["ece"],
            "episode_plan_hash": record["evaluation_protocol"]["episode_plan_hash"],
            "checkpoint_sha256": record["checkpoint_sha256"],
        }
    if set(by_seed) != {42, 43, 44}:
        raise ValueError(f"Unexpected seeds: {sorted(by_seed)}")
    for seed, variants in by_seed.items():
        assert set(variants) == {"fixed", "learnable"}
        assert variants["fixed"]["episode_plan_hash"] == variants["learnable"]["episode_plan_hash"]
        checkpoints = list(RUNS.glob(f"protonet_episodic_5way_1shot_seed{seed}_*/best.pt"))
        assert len(checkpoints) == 1
        checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=True)
        assert checkpoint["model_config"]["learnable_temperature"]
        variants["learnable"]["selected_temperature"] = math.exp(float(checkpoint["model"]["log_temperature"]))
    metrics = ("accuracy", "nll", "ece")
    result = {
        "scope": "CUB validation only; same 30-episode plan per seed; no new test evaluation",
        "comparison": "same ProtoNet training protocol except fixed vs learnable scalar temperature",
        "seeds": by_seed,
        "mean": {
            variant: {metric: mean(by_seed[s][variant][metric] for s in sorted(by_seed)) for metric in metrics}
            for variant in ("fixed", "learnable")
        },
        "paired_mean_delta_learnable_minus_fixed": {
            metric: mean(by_seed[s]["learnable"][metric] - by_seed[s]["fixed"][metric]
                         for s in sorted(by_seed)) for metric in metrics
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["paired_mean_delta_learnable_minus_fixed"], ensure_ascii=False))


if __name__ == "__main__":
    main()
