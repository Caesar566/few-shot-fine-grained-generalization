"""Audit model definitions, parameter counts and results of cub_dn4_unified_v2.

Read-only audit. Sources of truth (in priority order):
  1. outputs/cub_dn4_unified_v2/runs/*/best.pt   (state_dict, model_config, training_config)
  2. outputs/cub_dn4_unified_v2/runs/*/metrics.json
  3. outputs/cub_dn4_unified_v2/unified_training_episode_metrics.csv (raw per-episode metrics)
  4. configs/dn4_unified_training_v2.json, scripts/run_dn4_unified_training_v2.py,
     src/pattern_recognition_coursework (current code fingerprint)

Never reads CUB test or NABirds. Writes one JSON record to reports/records/.
"""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cub_dn4_unified_v2"
RECORD = ROOT / "reports/records/model_definition_audit_20261109.json"
MODELS = [
    "M1_global_cosine_protonet", "M2a_dn4_local_baseline", "M2b_dn4_local_norm_weighted",
    "M2c_dn4_local_support_centered", "M2d_dn4_local_support_norm_gate",
    "M3a_fusion_baseline_dn4", "M3b_fusion_norm_weighted", "M3c_fusion_support_norm_gate",
]
METRICS = ("accuracy", "macro_f1", "nll", "ece", "zscore_nll", "zscore_ece")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_fingerprint() -> str:
    root = ROOT / "src/pattern_recognition_coursework"
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def ci95(values):
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, 0.0, mean, mean
    std = float(arr.std(ddof=1))
    half = float(student_t.ppf(0.975, len(arr) - 1) * std / math.sqrt(len(arr)))
    return mean, std, mean - half, mean + half


def audit_checkpoints():
    rows = []
    for run_dir in sorted((OUT / "runs").iterdir()):
        ckpt_path = run_dir / "best.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = ckpt["model"]
        mc, tc = ckpt["model_config"], ckpt["training_config"]
        tensors = {k: v for k, v in state.items()}
        n_total = sum(v.numel() for k, v in tensors.items() if k != "log_temperature")
        n_backbone = sum(v.numel() for k, v in tensors.items() if k.startswith("backbone."))
        n_backbone_params = sum(v.numel() for k, v in tensors.items()
                                if k.startswith("backbone.") and not any(s in k for s in ("running_mean", "running_var", "num_batches_tracked")))
        n_adapter = sum(v.numel() for k, v in tensors.items() if k.startswith("adapter."))
        other_keys = sorted(k for k in tensors if not k.startswith(("backbone.", "adapter.")))
        adapter_w = tensors["adapter.weight"].float()
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        rows.append({
            "run": run_dir.name,
            "model_id": metrics["model_id"],
            "shot": tc["k_shot"],
            "seed": tc["seed"],
            "checkpoint": ckpt_path.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": sha256(ckpt_path),
            "metrics_json_checkpoint_sha256": metrics["checkpoint_sha256"],
            "sha256_matches_metrics_json": sha256(ckpt_path) == metrics["checkpoint_sha256"],
            "method": mc["method"], "metric": mc["metric"], "local_mode": mc["local_mode"],
            "local_k": mc["local_k"], "local_weight": mc["local_weight"],
            "fusion_scale": mc["fusion_scale"], "temperature": mc["temperature"],
            "learnable_temperature": mc["learnable_temperature"],
            "adapter": mc["adapter"],
            "state_dict_keys_outside_backbone_adapter": other_keys,
            "total_tensor_elements_excl_buffers_temp": n_backbone_params + n_adapter,
            "backbone_parameters": n_backbone_params,
            "backbone_buffer_elements": n_backbone - n_backbone_params,
            "adapter_parameters": n_adapter,
            "gate_network_parameters": 0 if not [k for k in other_keys if k != "log_temperature"] else -1,
            "trainable_parameters_recorded": tc["trainable_parameters"],
            "trainable_parameter_names_recorded": tc["trainable_parameter_names"],
            "best_epoch": ckpt["best_epoch"],
            "best_val_accuracy": ckpt["best_val_accuracy"],
            "adapter_deviation_from_identity_fro": float((adapter_w - torch.eye(512)).norm()),
            "code_fingerprint_at_training": tc["code_fingerprint_sha256"],
            "split_hashes": tc["split_hashes"],
            "epochs": tc["epochs"], "train_episodes_per_epoch": tc["train_episodes_per_epoch"],
            "learning_rate": tc["learning_rate"], "n_query": tc["n_query"],
            "validation_plan_hash": ckpt["validation_plan_hash"],
            "confirmation_plan": Path(metrics["confirmation_plan"]).name,
            "validation_plan": Path(metrics["validation_plan"]).name,
            "metrics_val_selection_acc": metrics["val_selection_metrics"]["accuracy"],
            "metrics_val_confirmation_acc": metrics["val_confirmation_metrics"]["accuracy"],
        })
    return rows


def load_episode_rows():
    with (OUT / "unified_training_episode_metrics.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def recompute(ep_rows):
    seed_vals = defaultdict(dict)  # (split, shot, model) -> {seed: {metric: mean}}
    counts = defaultdict(int)
    grouped = defaultdict(list)
    for r in ep_rows:
        grouped[(r["plan_split"], int(r["shot"]), r["model_id"], int(r["seed"]))].append(r)
    for (split, shot, mid, seed), items in grouped.items():
        counts[(split, shot, mid, seed)] = len(items)
        seed_vals[(split, shot, mid)][seed] = {m: float(np.mean([float(x[m]) for x in items])) for m in METRICS}
    results = []
    for split in ("val_selection", "val_confirmation"):
        for shot in (1, 5):
            base = {ref: seed_vals[(split, shot, ref)] for ref in ("M1_global_cosine_protonet", "M2a_dn4_local_baseline")}
            for mid in MODELS:
                sv = seed_vals[(split, shot, mid)]
                seeds = sorted(sv)
                acc = [100 * sv[s]["accuracy"] for s in seeds]
                mean, std, lo, hi = ci95(acc)
                ep_acc = [100 * float(r["accuracy"]) for r in ep_rows
                          if r["plan_split"] == split and int(r["shot"]) == shot and r["model_id"] == mid]
                _, ep_std, ep_lo, ep_hi = ci95(ep_acc)
                row = {
                    "plan_split": split, "shot": shot, "model_id": mid,
                    "episodes_per_seed": [counts[(split, shot, mid, s)] for s in seeds],
                    "seeds": seeds,
                    "per_seed_acc_pp": [round(a, 2) for a in acc],
                    "mean_acc_pp": round(mean, 2), "seed_std_pp": round(std, 2),
                    "seed_ci95_pp": [round(lo, 2), round(hi, 2)],
                    "episode_ci95_pp_pooled_90": [round(ep_lo, 2), round(ep_hi, 2)],
                    "mean_macro_f1_pp": round(100 * np.mean([sv[s]["macro_f1"] for s in seeds]), 2),
                    "mean_nll": round(float(np.mean([sv[s]["nll"] for s in seeds])), 4),
                    "mean_ece": round(float(np.mean([sv[s]["ece"] for s in seeds])), 4),
                    "mean_zscore_nll": round(float(np.mean([sv[s]["zscore_nll"] for s in seeds])), 4),
                    "mean_zscore_ece": round(float(np.mean([sv[s]["zscore_ece"] for s in seeds])), 4),
                }
                for tag, ref in (("vs_M1", "M1_global_cosine_protonet"), ("vs_M2a", "M2a_dn4_local_baseline")):
                    d = [100 * (sv[s]["accuracy"] - base[ref][s]["accuracy"]) for s in seeds]
                    dm, ds, dlo, dhi = ci95(d)
                    row[f"paired_delta_{tag}_pp"] = round(dm, 2)
                    row[f"paired_delta_{tag}_per_seed_pp"] = [round(x, 2) for x in d]
                    row[f"paired_delta_{tag}_seed_ci95_pp"] = [round(dlo, 2), round(dhi, 2)]
                    # Episode-level paired deltas (90 paired episodes; same plan per seed)
                    ref_ep = {(r["seed"], r["episode_id"]): float(r["accuracy"]) for r in ep_rows
                              if r["plan_split"] == split and int(r["shot"]) == shot and r["model_id"] == ref}
                    de = [100 * (float(r["accuracy"]) - ref_ep[(r["seed"], r["episode_id"])]) for r in ep_rows
                          if r["plan_split"] == split and int(r["shot"]) == shot and r["model_id"] == mid]
                    em, _, elo, ehi = ci95(de)
                    row[f"paired_delta_{tag}_episode_ci95_pp"] = [round(elo, 2), round(ehi, 2)]
                results.append(row)
    return results


def compare_overall_csv(results):
    with (OUT / "unified_training_overall_summary.csv").open(encoding="utf-8-sig") as f:
        csv_rows = {(r["plan_split"], int(r["shot"]), r["model_id"]): r for r in csv.DictReader(f)}
    mismatches = []
    for r in results:
        c = csv_rows[(r["plan_split"], r["shot"], r["model_id"])]
        for ours, theirs in (("mean_acc_pp", "mean_acc_pp"), ("mean_macro_f1_pp", "mean_macro_f1_pp"),
                             ("paired_delta_vs_M1_pp", "delta_vs_protonet_pp")):
            if abs(float(r[ours]) - float(c[theirs])) > 0.011:
                mismatches.append({"key": [r["plan_split"], r["shot"], r["model_id"]], "field": ours,
                                   "recomputed": r[ours], "csv": c[theirs]})
    return mismatches


def episode_plan_overlap():
    out = []
    ep_dir = OUT / "episodes"
    for shot in (1, 5):
        for seed in (42, 43, 44):
            sel = next(ep_dir.glob(f"cub_val_5way_{shot}shot_1query_30ep_seed{seed + 10000}_*.json"))
            conf = next(ep_dir.glob(f"cub_val_5way_{shot}shot_1query_30ep_seed{seed + 20000}_*.json"))
            ps, pc = (json.loads(p.read_text(encoding="utf-8")) for p in (sel, conf))
            bs, bc = ps["batches"], pc["batches"]
            n_sup = 5 * shot
            leak = sum(1 for b in bs + bc if set(b[:n_sup]) & set(b[n_sup:]))
            dup_in_ep = sum(1 for b in bs + bc if len(set(b)) != len(b))
            imgs_s = {i for b in bs for i in b}
            imgs_c = {i for b in bc for i in b}
            classes_s = None
            out.append({
                "shot": shot, "seed": seed,
                "selection_plan": sel.name, "confirmation_plan": conf.name,
                "selection_episodes": len(bs), "confirmation_episodes": len(bc),
                "episode_tuple_intersection": len({tuple(b) for b in bs} & {tuple(b) for b in bc}),
                "unique_images_selection": len(imgs_s), "unique_images_confirmation": len(imgs_c),
                "image_index_intersection": len(imgs_s & imgs_c),
                "episodes_with_support_query_overlap": leak,
                "episodes_with_duplicate_images": dup_in_ep,
            })
    # Pooled across the 3 seeds
    pooled = {}
    for shot in (1, 5):
        s_all, c_all = set(), set()
        st, ct = set(), set()
        for seed in (42, 43, 44):
            for off, acc_i, acc_t in ((10000, s_all, st), (20000, c_all, ct)):
                p = next(ep_dir.glob(f"cub_val_5way_{shot}shot_1query_30ep_seed{seed + off}_*.json"))
                for b in json.loads(p.read_text(encoding="utf-8"))["batches"]:
                    acc_i.update(b)
                    acc_t.add(tuple(b))
        pooled[f"{shot}shot"] = {
            "selection_episodes_total": len(st), "confirmation_episodes_total": len(ct),
            "episode_tuple_intersection": len(st & ct),
            "unique_images_selection": len(s_all), "unique_images_confirmation": len(c_all),
            "image_index_intersection": len(s_all & c_all),
        }
    return out, pooled


def audit_improvement_v2():
    """Inventory the separate cub_dn4_improvement_v2 experiment (different code version)."""
    base = ROOT / "outputs/cub_dn4_improvement_v2"
    rows = []
    for run_dir in sorted((base / "runs").iterdir()):
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = ckpt["model"]
        mc, tc = ckpt["model_config"], ckpt["training_config"]
        metrics_path = run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        digest = sha256(ckpt_path)
        rows.append({
            "run": run_dir.name,
            "checkpoint": ckpt_path.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": digest,
            "sha256_matches_metrics_json": (digest == metrics["checkpoint_sha256"]) if metrics.get("checkpoint_sha256") else "not_recorded",
            "state_dict_keys_outside_backbone_adapter": sorted(k for k in state if not k.startswith(("backbone.", "adapter."))),
            "adapter_parameters": sum(v.numel() for k, v in state.items() if k.startswith("adapter.")),
            "model_config": {k: mc.get(k) for k in ("method", "metric", "temperature", "local_k", "local_weight", "fusion_scale",
                                                     "local_weighting", "local_norm_power", "local_bg_suppression", "local_bg_threshold")},
            "trainable_parameters_recorded": tc["trainable_parameters"],
            "train_episodes_total": tc["epochs"] * tc["train_episodes_per_epoch"],
            "code_fingerprint_at_training": tc.get("code_fingerprint_sha256"),
            "seed": tc["seed"], "shot": tc["k_shot"],
        })
    return rows


def main():
    imp = audit_improvement_v2()
    print("improvement_v2 checkpoints:", len(imp), "| sha recorded in metrics.json:", sum(r["sha256_matches_metrics_json"] is True for r in imp),
          "| fingerprints:", {r["code_fingerprint_at_training"] for r in imp},
          "| extra keys:", {tuple(r["state_dict_keys_outside_backbone_adapter"]) for r in imp},
          "| adapter:", {r["adapter_parameters"] for r in imp}, "| trainable:", {r["trainable_parameters_recorded"] for r in imp})
    ckpts = audit_checkpoints()
    ep_rows = load_episode_rows()
    results = recompute(ep_rows)
    per_seed_plan, pooled = episode_plan_overlap()
    record = {
        "generated": "2026-11-09",
        "current_code_fingerprint": code_fingerprint(),
        "config_sha256": sha256(ROOT / "configs/dn4_unified_training_v2.json"),
        "training_script_sha256": sha256(ROOT / "scripts/run_dn4_unified_training_v2.py"),
        "episode_csv_sha256": sha256(OUT / "unified_training_episode_metrics.csv"),
        "seed_csv_sha256": sha256(OUT / "unified_training_seed_summary.csv"),
        "overall_csv_sha256": sha256(OUT / "unified_training_overall_summary.csv"),
        "episode_csv_rows": len(ep_rows),
        "checkpoints": ckpts,
        "results": results,
        "overall_csv_mismatches": compare_overall_csv(results),
        "plan_overlap_per_seed": per_seed_plan,
        "plan_overlap_pooled": pooled,
        "improvement_v2_checkpoints": imp,
    }
    RECORD.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    fps = {c["code_fingerprint_at_training"] for c in ckpts}
    print("checkpoints:", len(ckpts), "| sha matches:", sum(c["sha256_matches_metrics_json"] for c in ckpts))
    print("training fingerprints:", fps, "| current:", record["current_code_fingerprint"])
    print("extra keys:", {tuple(c["state_dict_keys_outside_backbone_adapter"]) for c in ckpts})
    print("trainable recorded:", {c["trainable_parameters_recorded"] for c in ckpts},
          {tuple(c["trainable_parameter_names_recorded"]) for c in ckpts})
    print("backbone params:", {c["backbone_parameters"] for c in ckpts}, "adapter:", {c["adapter_parameters"] for c in ckpts})
    for m in MODELS:
        cs = [c for c in ckpts if c["model_id"] == m]
        print(m, {(c["method"], c["metric"], c["local_mode"], c["local_k"], c["local_weight"], c["fusion_scale"]) for c in cs},
              "best_epochs", [c["best_epoch"] for c in cs])
    print("CSV mismatches:", len(record["overall_csv_mismatches"]))
    print("episode rows:", len(ep_rows))
    print(json.dumps(pooled, indent=1))
    for r in results:
        print(f'{r["plan_split"]:17s} {r["shot"]}s {r["model_id"]:32s} eps={r["episodes_per_seed"]} '
              f'seeds={r["per_seed_acc_pp"]} mean={r["mean_acc_pp"]:.2f}±{r["seed_std_pp"]:.2f} '
              f'F1={r["mean_macro_f1_pp"]:.2f} NLL={r["mean_nll"]:.4f} ECE={r["mean_ece"]:.4f} '
              f'zNLL={r["mean_zscore_nll"]:.4f} zECE={r["mean_zscore_ece"]:.4f} '
              f'dM1={r["paired_delta_vs_M1_pp"]:+.2f}{r["paired_delta_vs_M1_seed_ci95_pp"]} ep{r["paired_delta_vs_M1_episode_ci95_pp"]} '
              f'dM2a={r["paired_delta_vs_M2a_pp"]:+.2f}{r["paired_delta_vs_M2a_seed_ci95_pp"]} ep{r["paired_delta_vs_M2a_episode_ci95_pp"]}')


if __name__ == "__main__":
    main()
