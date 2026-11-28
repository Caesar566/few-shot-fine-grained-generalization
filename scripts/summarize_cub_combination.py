"""Summarize paired validation-only 5-shot combination experiment."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch


ROOT = Path(__file__).resolve().parents[1]
EVALUATIONS = ROOT / "outputs/cub_combination_comparison_v1/evaluations"
RUNS = ROOT / "outputs/cub_combination_v1/runs"
OUTPUT = ROOT / "reports/records/cub_combination_v1.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, default=EVALUATIONS)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Summary output must stay inside the project")
    paired = {}
    for path in args.evaluations.rglob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        protocol = data["evaluation_protocol"]
        if (protocol["target_dataset"], protocol["split"], protocol["k_shot"],
                protocol["episodes"]) != ("cub", "val", 5, args.episodes):
            raise ValueError(f"Unexpected evaluation protocol: {path}")
        config = data["model_config"]
        assert config["method"] == "protonet"
        variant = "combination" if config["metric"] == "mahalanobis" else "baseline"
        if variant == "combination":
            assert config["episode_standardization"] and config["learnable_temperature"]
            assert config["shrinkage"] == 0.5
        else:
            assert config["metric"] == "cosine" and not config["episode_standardization"]
        seed = data["seed"]
        if variant in paired.setdefault(seed, {}):
            raise ValueError(f"Duplicate result: {seed} {variant}")
        paired[seed][variant] = {
            metric: data["cub_validation"][metric] for metric in ("accuracy", "nll", "ece")
        }
        paired[seed][variant]["plan_hash"] = protocol["episode_plan_hash"]
        paired[seed][variant]["checkpoint_sha256"] = data["checkpoint_sha256"]
    if set(paired) != {42, 43, 44}:
        raise ValueError(f"Unexpected seeds: {sorted(paired)}")
    for seed, variants in paired.items():
        assert set(variants) == {"baseline", "combination"}
        assert variants["baseline"]["plan_hash"] == variants["combination"]["plan_hash"]
        paths = list(RUNS.glob(f"protonet_episodic_5way_5shot_seed{seed}_*/best.pt"))
        assert len(paths) == 1
        checkpoint = torch.load(paths[0], map_location="cpu", weights_only=True)
        variants["combination"]["selected_temperature"] = math.exp(float(checkpoint["model"]["log_temperature"]))
    metrics = ("accuracy", "nll", "ece")
    averages = {variant: {metric: mean(paired[seed][variant][metric] for seed in sorted(paired))
                          for metric in metrics} for variant in ("baseline", "combination")}
    result = {
        "scope": f"CUB validation only; 5-way 5-shot; {args.episodes} paired episodes per seed; no new test use",
        "baseline": "ImageNet supervised ResNet-18, adapter, cosine ProtoNet",
        "combination": "same initialization and budget; support standardization, shrinkage-0.5 Mahalanobis, learnable scalar temperature",
        "seeds": paired, "mean": averages,
        "paired_mean_delta_combination_minus_baseline": {
            metric: averages["combination"][metric] - averages["baseline"][metric]
            for metric in metrics},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["paired_mean_delta_combination_minus_baseline"], ensure_ascii=False))


if __name__ == "__main__":
    main()
