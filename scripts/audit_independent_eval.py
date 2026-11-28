"""Record which CUB test evidence has already been used."""

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "outputs/cub_study_v1"
OUTPUT = ROOT / "reports/records/independent_eval_state_v1.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plans = []
    for path in sorted((STUDY / "episodes").glob("cub_test_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        plans.append({"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path),
                      "shot": data["k_shot"], "seed": data["seed"], "episodes": data["episodes"]})
    evaluations = []
    for path in sorted((STUDY / "evaluations").rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "cub_novel_test" not in data:
            continue
        protocol = data["evaluation_protocol"]
        evaluations.append({"path": path.relative_to(ROOT).as_posix(),
                            "sha256": sha256(path), "method": data["model_config"]["method"],
                            "seed": data["seed"], "shot": protocol["k_shot"],
                            "episode_plan_hash": protocol["episode_plan_hash"],
                            "checkpoint_sha256": data["checkpoint_sha256"]})
    group_counts = Counter((row["method"], row["shot"]) for row in evaluations)
    assert len(plans) == 6 and len(evaluations) == 12
    assert group_counts == Counter({("protonet", 1): 3, ("protonet", 5): 3,
                                   ("global_local", 1): 3, ("global_local", 5): 3})
    for shot in (1, 5):
        for seed in (42, 43, 44):
            rows = [row for row in evaluations if row["shot"] == shot and row["seed"] == seed]
            assert len(rows) == 2 and len({row["episode_plan_hash"] for row in rows}) == 1
    result = {
        "status": "CUB test split already viewed and used for first-round comparison",
        "dataset": "CUB-200-2011",
        "test_plan_count": len(plans), "test_evaluation_count": len(evaluations),
        "test_plans": plans, "test_evaluations": evaluations,
        "interpretation": "Further candidate selection or confirmation on this same test split is exploratory, even with new episode seeds",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"test_plans": len(plans), "test_evaluations": len(evaluations),
                      "paired_methods": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
