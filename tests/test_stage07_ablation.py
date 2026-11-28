"""Unit tests for Stage 07 statistical tests, species confusion reconstruction, and D-drive guards."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats
import torch

from pattern_recognition_coursework.engine.stage07_data_and_eval import (
    ROOT,
    compute_species_macro_f1,
    enforce_d_drive_environment,
    evaluate_episodes_from_features,
    matches_text_hash,
    sha256_bytes,
)
from pattern_recognition_coursework.engine.stage07_figures import DualCanvas
from pattern_recognition_coursework.engine.stage07_stats_and_plots import (
    _paired_test_records,
    format_p_from_log,
    holm_adjust,
    holm_adjust_log,
)
from pattern_recognition_coursework.models.metrics.shared_covariance import (
    pooled_diagonal_covariance,
    shared_diagonal_mahalanobis_scores,
)


def test_d_drive_environment_guard():
    env_map = enforce_d_drive_environment()
    for key in ("TMP", "TEMP", "TORCH_HOME", "HF_HOME", "PIP_CACHE_DIR", "UV_CACHE_DIR"):
        assert env_map[key].lower().startswith("d:"), f"{key} must point to D: drive, got {env_map[key]}"


def test_crlf_normalized_text_hash(tmp_path: Path):
    lf_bytes = b"001.Black_footed_Albatross\n002.Laysan_Albatross\n"
    crlf_bytes = b"001.Black_footed_Albatross\r\n002.Laysan_Albatross\r\n"
    expected_lf_sha = sha256_bytes(lf_bytes)
    p = tmp_path / "classes.txt"
    p.write_bytes(crlf_bytes)
    assert matches_text_hash(p, expected_lf_sha) is True
    assert matches_text_hash(p, "0" * 64) is False


def test_holm_step_down_adjustment():
    raw_p = [0.04, 0.01, 0.20, 0.018]
    adj = holm_adjust(raw_p)
    # Sorted: 0.01 * 4 = 0.04; 0.018 * 3 = 0.054; 0.04 * 2 = 0.08; 0.20 * 1 = 0.20
    assert math.isclose(adj[1], 0.04, rel_tol=1e-9)
    assert math.isclose(adj[3], 0.054, rel_tol=1e-9)
    assert math.isclose(adj[0], 0.08, rel_tol=1e-9)
    assert math.isclose(adj[2], 0.20, rel_tol=1e-9)


def test_paired_hypothesis_tests():
    base = [70.0, 72.0, 71.0]
    cand = [78.0, 80.5, 79.0]
    records = _paired_test_records(
        ablation_group="test_grp",
        dataset="CUB-200-2011",
        shot=1,
        unit="training_seed",
        baseline_name="base",
        candidate_name="cand",
        base_pct=base,
        cand_pct=cand,
    )
    assert len(records) == 2
    t_rec = next(r for r in records if r["test_method"] == "paired_t_test_two_sided")
    assert t_rec["sample_size"] == 3
    assert t_rec["mean_difference_pp"] > 8.0
    assert t_rec["ci95_lower"] > 0.0
    assert float(t_rec["p_value"]) < 0.01
    assert t_rec["significant"] is True


def test_log_space_p_value_and_holm_no_underflow():
    # Extreme t-statistic where linear float64 sf would underflow or round to 0.0
    log_p_extreme = math.log(2.0) + float(stats.t.logsf(50.0, df=599))
    sci, log10_p, disp = format_p_from_log(log_p_extreme)
    assert sci not in ("0", "0.0", "0.000000e+00")
    assert log10_p < -100.0
    assert disp not in ("0", "0.0", "0.0000")

    # Below 1e-300 threshold must format as "<1e-300", never "0.0"
    sci_tiny, log10_tiny, disp_tiny = format_p_from_log(-350.0 * math.log(10.0))
    assert sci_tiny == "<1e-300"
    assert disp_tiny == "<1e-300"
    assert math.isclose(log10_tiny, -350.0, rel_tol=1e-6)

    # Holm adjustment in log-space matches linear space and preserves extreme log-p ordering
    raw_p = [0.04, 0.01, 0.20, 0.018]
    adj_lin = holm_adjust(raw_p)
    adj_log = [math.exp(lp) for lp in holm_adjust_log([math.log(p) for p in raw_p])]
    for a, b in zip(adj_lin, adj_log):
        assert math.isclose(a, b, rel_tol=1e-9)

    extreme_logs = [-800.0, -750.0, -10.0]
    extreme_adj = holm_adjust_log(extreme_logs)
    assert extreme_adj[0] < extreme_adj[1] < extreme_adj[2] < 0.0
    assert math.isclose(extreme_adj[0], -800.0 + math.log(3.0), rel_tol=1e-12)


def test_c0_fixed_baseline_one_sample_t_test():
    # C0 = 0 Episodes is a deterministic frozen baseline (not 3 independent training seeds)
    cand = [78.67, 79.16, 78.89]
    records = _paired_test_records(
        ablation_group="C_training_budget",
        dataset="NABirds",
        shot=1,
        unit="candidate_training_seeds_vs_fixed_baseline",
        baseline_name="C_budget_0ep",
        candidate_name="C_budget_800ep",
        base_pct=[],
        cand_pct=cand,
        fixed_baseline_value=73.28,
    )
    assert len(records) == 2
    t_rec = next(r for r in records if r["test_method"] == "one_sample_t_test_against_fixed_baseline")
    assert t_rec["baseline_type"] == "deterministic_frozen_baseline"
    assert t_rec["statistical_unit"] == "candidate_training_seeds_vs_fixed_baseline"
    assert t_rec["sample_size"] == 3
    assert math.isclose(t_rec["mean_difference_pp"], float(np.mean(cand) - 73.28), abs_tol=1e-3)
    assert float(t_rec["p_value"]) < 0.005


def test_stage07_significance_csv_consistency():
    sig_path = ROOT / "outputs" / "stage07_ablation" / "significance_tests.csv"
    budget_path = ROOT / "outputs" / "stage07_ablation" / "training_budget_ablation.csv"
    if not sig_path.is_file() or not budget_path.is_file():
        return

    with sig_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 240
    c0_seed_rows = 0
    for r in rows:
        assert r["p_value"] not in ("0", "0.0", "0.000000", "0.000000e+00")
        assert r["adjusted_p_value"] not in ("0", "0.0", "0.000000", "0.000000e+00")
        assert r["p_value_display"] not in ("0", "0.0", "0.0000")
        assert r["adjusted_p_value_display"] not in ("0", "0.0", "0.0000")
        assert r["log10_p_value"] != ""
        assert r["log10_adjusted_p_value"] != ""
        if r["baseline"] == "C_budget_0ep" and not r["statistical_unit"].startswith("paired_episode"):
            c0_seed_rows += 1
            assert r["baseline_type"] == "deterministic_frozen_baseline"
            assert r["statistical_unit"] == "candidate_training_seeds_vs_fixed_baseline"
            assert "against_fixed_baseline" in r["test_method"]
    assert c0_seed_rows == 24

    with budget_path.open(encoding="utf-8") as f:
        b_rows = list(csv.DictReader(f))
    c0_rows = [r for r in b_rows if r["variant_id"] == "C_budget_0ep"]
    assert len(c0_rows) == 4
    for r in c0_rows:
        assert r["num_training_seeds"] == "0"
        assert r["baseline_type"] == "deterministic_frozen_baseline"
        assert r["sd_accuracy_pp"] == ""


def test_species_confusion_reconstructs_true_species_not_local_slots(tmp_path: Path):
    # 6 global species (0..5), 2 episodes of 3-way 1-shot 2-query with permuted species order!
    class_names = [f"Species_{i}" for i in range(6)]
    samples = [(tmp_path / f"img_{i}.jpg", i // 3) for i in range(18)]
    image_ids = [f"id_{i}" for i in range(18)]
    # Orthogonal prototypes per global species so cosine classification is 100% deterministic
    gap = torch.zeros((18, 512), dtype=torch.float32)
    for idx, (_, sp) in enumerate(samples):
        gap[idx, sp] = 1.0

    # Episode 0 uses species [5, 2, 0] in slots [0, 1, 2]
    ep0 = [15, 6, 0, 16, 17, 7, 8, 1, 2]
    # Episode 1 uses species [1, 4, 2] in slots [0, 1, 2]
    ep1 = [3, 12, 6, 4, 5, 13, 14, 7, 8]
    plan = {"batches": [ep0, ep1]}
    row_map = {i: i for i in range(18)}

    summary = evaluate_episodes_from_features(
        dataset_samples=samples,
        image_ids=image_ids,
        class_names=class_names,
        plan=plan,
        row_for_index=row_map,
        gap_features=gap,
        local_features=None,
        mode="cosine",
        n_way=3,
        k_shot=1,
        n_query=2,
        device=torch.device("cpu"),
        save_dir=tmp_path / "eval_out",
        save_predictions_jsonl=True,
    )
    assert math.isclose(summary["mean_accuracy"], 1.0)
    assert math.isclose(summary["pooled_species_macro_f1_active"], 1.0)
    # Species 3 was never sampled -> active F1 is 1.0, all-6-species F1 is 5/6
    assert math.isclose(summary["pooled_species_macro_f1_all"], 5.0 / 6.0, rel_tol=1e-6)


def test_1shot_within_class_degeneracy_vs_shared_train_covariance():
    # In 1-shot, each support class has 1 vector -> within-class residual (x - mean_c) is identically zero!
    support_1shot = torch.randn(5, 512)
    prototypes = support_1shot.reshape(5, 1, 512).mean(1)
    residuals_1shot = support_1shot - prototypes
    assert float(residuals_1shot.abs().max()) == 0.0

    # Shared Train covariance on N=40, C=4 has df=36 > 0 and strictly positive diagonal
    train_x = torch.randn(40, 512)
    train_y = torch.arange(4, dtype=torch.int64).repeat_interleave(10)
    diag, _, meta = pooled_diagonal_covariance(train_x, train_y, shrinkage=0.1)
    assert meta["degrees_of_freedom"] == 36
    assert bool((diag > 0).all())
    scores = shared_diagonal_mahalanobis_scores(support_1shot, torch.randn(10, 512), 5, 1, diag)
    assert scores.shape == (10, 5)
    assert bool(torch.isfinite(scores).all())


def test_dual_canvas_exports_svg_png_pdf(tmp_path: Path):
    c = DualCanvas(320, 200, scale=1)
    c.rect(20, 20, 100, 60, fill="#1f5aa6", outline="#0f172a")
    c.text(70, 50, "Stage07", size=12, color="#ffffff", bold=True, anchor="middle")
    paths = c.save(tmp_path / "smoke_chart")
    assert len(paths) == 3
    for p in paths:
        assert p.is_file() and p.stat().st_size > 100
