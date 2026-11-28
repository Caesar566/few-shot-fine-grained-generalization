"""Execute Section II DN4 local matching diagnostics and Section III single-factor ablations.

Strictly operates on CUB validation classes only (using train_images.txt only for
class disjointness checks). Never reads test_images.txt or NABirds.
Separates the parameter selection plan (val_selection, seed+10000) from the
independent confirmation plan (val_confirmation, seed+20000).
Uses PIL + NumPy to render deterministic, dependency-free PNG visualizations.
"""

import argparse
import csv
import gc
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import t as student_t
import torch
import torch.nn.functional as F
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
from pattern_recognition_coursework.models.metrics.local import (
    diagnose_local_episode,
    local_descriptor_scores,
)


def _inside_project(relative: str | Path) -> Path:
    return project_output(PROJECT_ROOT / relative)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _ci95(values: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, 0.0, mean, mean
    std = float(arr.std(ddof=1))
    half = float(student_t.ppf(0.975, len(arr) - 1) * std / math.sqrt(len(arr)))
    return mean, std, mean - half, mean + half


def _colormap_rgb(t: float, kind: str = "viridis") -> tuple[int, int, int]:
    """Map normalized scalar t in [0, 1] to an RGB tuple."""
    t = float(np.clip(t, 0.0, 1.0))
    if kind == "rdbu":
        # Diverging: blue (0.0) -> white (0.5) -> red (1.0)
        if t < 0.5:
            u = t / 0.5
            r = int(33 + u * (247 - 33))
            g = int(102 + u * (247 - 102))
            b = int(172 + u * (247 - 172))
        else:
            u = (t - 0.5) / 0.5
            r = int(247 + u * (178 - 247))
            g = int(247 + u * (24 - 247))
            b = int(247 + u * (43 - 247))
        return (r, g, b)
    if kind == "magma":
        # Dark purple -> orange -> pale yellow
        stops = [
            (0.0, (15, 12, 45)),
            (0.35, (115, 32, 105)),
            (0.7, (220, 82, 55)),
            (1.0, (252, 235, 150)),
        ]
    elif kind == "ylgn":
        stops = [
            (0.0, (247, 252, 185)),
            (0.5, (120, 198, 121)),
            (1.0, (0, 104, 55)),
        ]
    else:  # viridis-like
        stops = [
            (0.0, (68, 1, 84)),
            (0.33, (49, 104, 142)),
            (0.66, (53, 183, 121)),
            (1.0, (253, 231, 37)),
        ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1 or i == len(stops) - 2:
            u = (t - t0) / max(t1 - t0, 1e-8)
            return tuple(int(c0[k] + u * (c1[k] - c0[k])) for k in range(3))
    return stops[-1][1]


def _draw_heatmap_panel(
    canvas: Image.Image,
    x0: int,
    y0: int,
    cell_px: int,
    matrix: np.ndarray,
    title_lines: list[str],
    cmap: str,
    fmt: str,
    diverging: bool = False,
):
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for idx, line in enumerate(title_lines):
        draw.text((x0, y0 + idx * 14), line, fill=(20, 20, 20), font=font)
    grid_y = y0 + len(title_lines) * 14 + 6
    if diverging:
        vmax = max(abs(float(matrix.min())), abs(float(matrix.max())), 1e-4)
        vmin = -vmax
    else:
        vmin = float(matrix.min())
        vmax = max(float(matrix.max()), vmin + 1e-4)

    for r in range(7):
        for c in range(7):
            val = float(matrix[r, c])
            norm_t = (val - vmin) / max(vmax - vmin, 1e-8)
            rgb = _colormap_rgb(norm_t, cmap)
            rx1 = x0 + c * cell_px
            ry1 = grid_y + r * cell_px
            rx2 = rx1 + cell_px
            ry2 = ry1 + cell_px
            draw.rectangle([rx1, ry1, rx2, ry2], fill=rgb, outline=(220, 220, 220))
            lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            txt_col = (255, 255, 255) if lum < 130 else (15, 15, 15)
            txt = fmt.format(val)
            draw.text((rx1 + 3, ry1 + cell_px // 2 - 5), txt, fill=txt_col, font=font)


def _load_cub_val_bbox_coverage(data_root: Path, val_split_file: Path, image_size: int = 224) -> dict[int, dict]:
    """Compute nominal 7x7 grid cell overlap with CUB ground-truth bird bounding boxes."""
    raw_bboxes = {}
    with (data_root / "bounding_boxes.txt").open("r", encoding="utf-8") as stream:
        for line in stream:
            parts = line.strip().split()
            if len(parts) == 5:
                raw_bboxes[int(parts[0])] = tuple(float(v) for v in parts[1:])

    val_lines = [
        line.strip().split(maxsplit=2)
        for line in val_split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    resize_short = int(image_size * 1.15)  # 257 for 224px
    cell_size = image_size / 7.0           # 32.0 for 224px
    info = {}
    for idx, parts in enumerate(val_lines):
        img_id = int(parts[0])
        cname, rel_path = parts[1], parts[2]
        img_path = data_root / "images" / rel_path
        with Image.open(img_path) as im:
            w_orig, h_orig = im.size
        x, y, bw, bh = raw_bboxes[img_id]
        if w_orig < h_orig:
            new_w = resize_short
            new_h = int(resize_short * h_orig / w_orig)
        else:
            new_h = resize_short
            new_w = int(resize_short * w_orig / h_orig)
        sx, sy = new_w / w_orig, new_h / h_orig
        crop_top = int(round((new_h - image_size) / 2.0))
        crop_left = int(round((new_w - image_size) / 2.0))
        x1 = float(np.clip(x * sx - crop_left, 0.0, image_size))
        x2 = float(np.clip((x + bw) * sx - crop_left, 0.0, image_size))
        y1 = float(np.clip(y * sy - crop_top, 0.0, image_size))
        y2 = float(np.clip((y + bh) * sy - crop_top, 0.0, image_size))

        grid = np.zeros((7, 7), dtype=np.float32)
        for r in range(7):
            cy1, cy2 = r * cell_size, (r + 1) * cell_size
            iy = max(0.0, min(y2, cy2) - max(y1, cy1))
            for c in range(7):
                cx1, cx2 = c * cell_size, (c + 1) * cell_size
                ix = max(0.0, min(x2, cx2) - max(x1, cx1))
                grid[r, c] = (ix * iy) / (cell_size * cell_size)
        info[idx] = {
            "image_id": img_id,
            "class_name": cname,
            "rel_path": rel_path,
            "crop_bbox": (x1, y1, x2, y2),
            "coverage_7x7": torch.from_numpy(grid),
            "coverage_flat": torch.from_numpy(grid.flatten()),
        }
    return info


def _spatial_ring_labels() -> tuple[torch.Tensor, list[str]]:
    ring_ids = np.zeros((7, 7), dtype=np.int64)
    names = []
    for r in range(7):
        for c in range(7):
            cheb = max(abs(r - 3), abs(c - 3))
            if cheb <= 1:
                ring_ids[r, c] = 0
                names.append("center_3x3")
            elif cheb == 2:
                ring_ids[r, c] = 1
                names.append("middle_ring")
            else:
                ring_ids[r, c] = 2
                names.append("outer_border")
    return torch.from_numpy(ring_ids.flatten()), names


def run_diagnostics(
    embeddings: dict[int, torch.Tensor],
    bbox_info: dict[int, dict],
    selection_plans: dict[tuple[int, int], tuple[dict, Path, str]],
    val_dataset: CUBFewShotDataset,
    output_dir: Path,
    device: torch.device,
) -> dict:
    """Run Section II diagnostics on val_selection for 1-shot and 5-shot."""
    ring_flat, ring_names = _spatial_ring_labels()
    grid_rows = []
    region_rows = []
    topk_dist_rows = []
    sup_qry_rows = []
    case_rows = []
    case_details = {}
    spatial_plot_data = {}

    for shot in (1, 5):
        q_norms_list, s_norms_list = [], []
        q_cov_list, s_cov_list = [], []
        q_weights_norm_list, q_weights_gate_list = [], []
        true_patch_sim_list, false_max_patch_sim_list, false_mean_patch_sim_list = [], [], []
        matched_sup_cov_true_list, matched_sup_cov_false_list = [], []
        matched_sup_border_true_list, matched_sup_border_false_list = [], []

        class_scores_by_rank = defaultdict(list)
        fg_topk_sims_true, bg_topk_sims_true = [], []
        fg_topk_sims_false, bg_topk_sims_false = [], []

        episode_mean_cos_list = []
        sup_to_sup_cos_list, qry_to_sup_cos_list = [], []
        sup_nonzero_frac_list, qry_nonzero_frac_list = [], []
        channel_mean_corr_list = []

        s_ring_rep = ring_flat.repeat(shot)

        for seed in (42, 43, 44):
            plan, _, _ = selection_plans[(shot, seed)]
            for episode_id, batch in enumerate(plan["batches"]):
                sup_ids = batch[:5 * shot]
                qry_ids = batch[5 * shot:]
                sup = torch.stack([embeddings[i] for i in sup_ids]).to(device)
                qry = torch.stack([embeddings[i] for i in qry_ids]).to(device)

                g_scores = prototype_scores(sup.mean((-1, -2)), qry.mean((-1, -2)), 5, shot, "cosine")
                diag_base = diagnose_local_episode(sup, qry, 5, shot, local_k=3, local_mode="baseline")
                diag_norm = diagnose_local_episode(sup, qry, 5, shot, local_k=3, local_mode="query_norm_weighted")
                diag_cent = diagnose_local_episode(sup, qry, 5, shot, local_k=3, local_mode="support_centered")
                diag_gate = diagnose_local_episode(sup, qry, 5, shot, local_k=3, local_mode="support_norm_gate")

                s_flat = sup.flatten(2).transpose(1, 2).cpu()
                q_flat = qry.flatten(2).transpose(1, 2).cpu()
                s_all = s_flat.reshape(-1, 512)
                q_all = q_flat.reshape(-1, 512)
                sup_nonzero_frac_list.append(float((s_all > 0).float().mean()))
                qry_nonzero_frac_list.append(float((q_all > 0).float().mean()))
                s_ch_mean = s_all.mean(dim=0)
                q_ch_mean = q_all.mean(dim=0)
                corr = float(torch.corrcoef(torch.stack([s_ch_mean, q_ch_mean]))[0, 1])
                channel_mean_corr_list.append(corr)

                s_unit_all = F.normalize(s_all, dim=-1)
                q_unit_all = F.normalize(q_all, dim=-1)
                ep_mean_dir = F.normalize(s_all.mean(dim=0, keepdim=True), dim=-1)
                episode_mean_cos_list.append(float((q_unit_all @ ep_mean_dir.T).mean()))
                sup_to_sup_cos_list.append(float((s_unit_all @ s_unit_all.T).mean()))
                qry_to_sup_cos_list.append(float((q_unit_all @ s_unit_all.T).mean()))

                q_norms_cpu = diag_base["query_norms"].cpu()
                s_norms_cpu = diag_base["support_norms"].cpu()
                q_norms_list.append(q_norms_cpu)
                s_norms_list.append(s_norms_cpu)
                q_weights_norm_list.append(diag_norm["query_weights"].cpu())
                q_weights_gate_list.append(diag_gate["query_weights"].cpu())

                sup_cov = torch.stack([bbox_info[i]["coverage_flat"] for i in sup_ids]).reshape(5, shot * 49)
                qry_cov = torch.stack([bbox_info[i]["coverage_flat"] for i in qry_ids])
                q_cov_list.append(qry_cov)
                s_cov_list.append(sup_cov.reshape(-1, 49))

                patch_scores = diag_base["patch_class_scores"].cpu()
                topk_inds = diag_base["topk_indices"].cpu()
                l_scores_base = diag_base["scores"].cpu()
                l_scores_norm = diag_norm["scores"].cpu()
                l_scores_cent = diag_cent["scores"].cpu()
                l_scores_gate = diag_gate["scores"].cpu()
                g_scores_cpu = g_scores.cpu()

                for q_slot in range(5):
                    p_sc = patch_scores[q_slot]
                    t_sc = p_sc[:, q_slot]
                    f_sc = torch.cat([p_sc[:, :q_slot], p_sc[:, q_slot + 1:]], dim=-1)
                    true_patch_sim_list.append(t_sc)
                    false_max_patch_sim_list.append(f_sc.max(dim=-1).values)
                    false_mean_patch_sim_list.append(f_sc.mean(dim=-1))

                    q_c = qry_cov[q_slot]
                    fg_cells = q_c >= 0.5
                    bg_cells = q_c == 0.0
                    if fg_cells.any():
                        fg_topk_sims_true.extend(t_sc[fg_cells].tolist())
                        fg_topk_sims_false.extend(f_sc.max(dim=-1).values[fg_cells].tolist())
                    if bg_cells.any():
                        bg_topk_sims_true.extend(t_sc[bg_cells].tolist())
                        bg_topk_sims_false.extend(f_sc.max(dim=-1).values[bg_cells].tolist())

                    c_sc = l_scores_base[q_slot]
                    class_scores_by_rank["true_class"].append(float(c_sc[q_slot]))
                    f_cls = sorted([float(c_sc[c]) for c in range(5) if c != q_slot], reverse=True)
                    for rank_idx, val in enumerate(f_cls, start=1):
                        class_scores_by_rank[f"non_target_rank{rank_idx}"].append(val)

                    m_cov_t = sup_cov[q_slot][topk_inds[q_slot, :, q_slot, :]].mean(dim=-1)
                    m_bor_t = (s_ring_rep[topk_inds[q_slot, :, q_slot, :]] == 2).float().mean(dim=-1)
                    matched_sup_cov_true_list.append(m_cov_t)
                    matched_sup_border_true_list.append(m_bor_t)

                    for c_slot in range(5):
                        if c_slot != q_slot:
                            m_cov_f = sup_cov[c_slot][topk_inds[q_slot, :, c_slot, :]].mean(dim=-1)
                            m_bor_f = (s_ring_rep[topk_inds[q_slot, :, c_slot, :]] == 2).float().mean(dim=-1)
                            matched_sup_cov_false_list.append(m_cov_f)
                            matched_sup_border_false_list.append(m_bor_f)

                    g_pred = int(g_scores_cpu[q_slot].argmax())
                    b_pred = int(l_scores_base[q_slot].argmax())
                    n_pred = int(l_scores_norm[q_slot].argmax())
                    c_pred = int(l_scores_cent[q_slot].argmax())
                    gate_pred = int(l_scores_gate[q_slot].argmax())
                    q_img_idx = qry_ids[q_slot]
                    q_meta = bbox_info[q_img_idx]
                    class_img_ids = [sup_ids[c * shot] for c in range(5)]
                    class_names = [bbox_info[i]["class_name"] for i in class_img_ids]

                    margin_map = t_sc - f_sc.max(dim=-1).values
                    border_mask = ring_flat == 2
                    center_mask = ring_flat == 0
                    if g_pred == q_slot and b_pred == q_slot:
                        disagreement_type = "both_correct"
                    elif g_pred == q_slot and b_pred != q_slot:
                        disagreement_type = "global_right_dn4_wrong"
                    elif g_pred != q_slot and b_pred == q_slot:
                        disagreement_type = "dn4_right_global_wrong"
                    else:
                        disagreement_type = "both_wrong"

                    case_rows.append({
                        "shot": shot,
                        "seed": seed,
                        "episode_id": episode_id,
                        "query_slot": q_slot,
                        "query_dataset_index": q_img_idx,
                        "query_image": q_meta["rel_path"],
                        "true_class": class_names[q_slot],
                        "global_pred_class": class_names[g_pred],
                        "dn4_baseline_pred_class": class_names[b_pred],
                        "dn4_norm_weighted_pred_class": class_names[n_pred],
                        "dn4_centered_pred_class": class_names[c_pred],
                        "dn4_norm_gate_pred_class": class_names[gate_pred],
                        "disagreement_type": disagreement_type,
                        "fixed_by_norm_gate": int(b_pred != q_slot and gate_pred == q_slot),
                        "fixed_by_norm_weighted": int(b_pred != q_slot and n_pred == q_slot),
                        "global_margin": float(g_scores_cpu[q_slot, q_slot] - max(g_scores_cpu[q_slot, c] for c in range(5) if c != q_slot)),
                        "dn4_baseline_margin": float(l_scores_base[q_slot, q_slot] - max(l_scores_base[q_slot, c] for c in range(5) if c != q_slot)),
                        "dn4_norm_gate_margin": float(l_scores_gate[q_slot, q_slot] - max(l_scores_gate[q_slot, c] for c in range(5) if c != q_slot)),
                        "center_3x3_mean_margin": float(margin_map[center_mask].mean()),
                        "outer_border_mean_margin": float(margin_map[border_mask].mean()),
                        "query_bbox_coverage": float(q_c.mean()),
                    })

        q_norms = torch.cat(q_norms_list, dim=0)
        s_norms = torch.cat(s_norms_list, dim=0)
        q_cov = torch.cat(q_cov_list, dim=0)
        s_cov = torch.cat(s_cov_list, dim=0)
        q_w_norm = torch.cat(q_weights_norm_list, dim=0)
        q_w_gate = torch.cat(q_weights_gate_list, dim=0)
        true_sim = torch.stack(true_patch_sim_list, dim=0)
        false_max = torch.stack(false_max_patch_sim_list, dim=0)
        false_mean = torch.stack(false_mean_patch_sim_list, dim=0)
        m_cov_t = torch.stack(matched_sup_cov_true_list, dim=0)
        m_cov_f = torch.stack(matched_sup_cov_false_list, dim=0)
        m_bor_t = torch.stack(matched_sup_border_true_list, dim=0)
        m_bor_f = torch.stack(matched_sup_border_false_list, dim=0)
        margin = true_sim - false_max
        cell_acc = (margin > 0).float()

        spatial_plot_data[shot] = {
            "bbox_cov": q_cov.mean(dim=0).reshape(7, 7).numpy(),
            "q_norm": q_norms.mean(dim=0).reshape(7, 7).numpy(),
            "margin": margin.mean(dim=0).reshape(7, 7).numpy(),
            "cell_acc": cell_acc.mean(dim=0).reshape(7, 7).numpy(),
            "w_norm": q_w_norm.mean(dim=0).reshape(7, 7).numpy(),
            "w_gate": q_w_gate.mean(dim=0).reshape(7, 7).numpy(),
            "fg_true_sims": np.asarray(fg_topk_sims_true),
            "bg_true_sims": np.asarray(bg_topk_sims_true),
            "fg_false_sims": np.asarray(fg_topk_sims_false),
            "bg_false_sims": np.asarray(bg_topk_sims_false),
            "class_scores_by_rank": {k: np.asarray(v) for k, v in class_scores_by_rank.items()},
        }

        for cell_idx in range(49):
            r, c = divmod(cell_idx, 7)
            grid_rows.append({
                "shot": shot,
                "cell_index": cell_idx,
                "row": r,
                "col": c,
                "spatial_ring": ring_names[cell_idx],
                "mean_bbox_coverage": float(q_cov[:, cell_idx].mean()),
                "mean_query_norm": float(q_norms[:, cell_idx].mean()),
                "std_query_norm": float(q_norms[:, cell_idx].std()),
                "mean_support_norm": float(s_norms[:, cell_idx].mean()),
                "mean_true_topk_sim": float(true_sim[:, cell_idx].mean()),
                "mean_false_max_topk_sim": float(false_max[:, cell_idx].mean()),
                "mean_false_avg_topk_sim": float(false_mean[:, cell_idx].mean()),
                "mean_margin_true_minus_false_max": float(margin[:, cell_idx].mean()),
                "single_cell_accuracy": float(cell_acc[:, cell_idx].mean()),
                "matched_support_bbox_cov_true": float(m_cov_t[:, cell_idx].mean()),
                "matched_support_bbox_cov_false": float(m_cov_f[:, cell_idx].mean()),
                "matched_support_border_frac_true": float(m_bor_t[:, cell_idx].mean()),
                "matched_support_border_frac_false": float(m_bor_f[:, cell_idx].mean()),
                "uniform_weight": 1.0 / 49.0,
                "mean_query_norm_weight": float(q_w_norm[:, cell_idx].mean()),
                "mean_support_norm_gate_weight": float(q_w_gate[:, cell_idx].mean()),
            })

        for ring_id, r_label in [(0, "center_3x3 (9 cells)"), (1, "middle_ring (16 cells)"), (2, "outer_border (24 cells)")]:
            m = ring_flat == ring_id
            region_rows.append({
                "shot": shot,
                "group_type": "spatial_ring",
                "group_name": r_label,
                "cell_fraction": float(m.float().mean()),
                "mean_bbox_coverage": float(q_cov[:, m].mean()),
                "mean_query_norm": float(q_norms[:, m].mean()),
                "mean_true_topk_sim": float(true_sim[:, m].mean()),
                "mean_false_max_topk_sim": float(false_max[:, m].mean()),
                "mean_margin": float(margin[:, m].mean()),
                "single_cell_accuracy": float(cell_acc[:, m].mean()),
                "matched_support_border_frac_true": float(m_bor_t[:, m].mean()),
                "matched_support_border_frac_false": float(m_bor_f[:, m].mean()),
                "uniform_total_weight_share": float(m.sum()) / 49.0,
                "norm_weighted_total_share": float(q_w_norm[:, m].mean(dim=0).sum()),
                "norm_gate_total_share": float(q_w_gate[:, m].mean(dim=0).sum()),
            })

        for g_name, mask_2d in [
            ("pure_background (bbox_cov == 0)", q_cov == 0.0),
            ("partial_boundary (0 < bbox_cov < 0.5)", (q_cov > 0.0) & (q_cov < 0.5)),
            ("bird_foreground (bbox_cov >= 0.5)", q_cov >= 0.5),
            ("low_norm_bottom50", q_norms < q_norms.median(dim=-1, keepdim=True).values),
            ("high_norm_top50", q_norms >= q_norms.median(dim=-1, keepdim=True).values),
        ]:
            region_rows.append({
                "shot": shot,
                "group_type": "content_or_norm_stratum",
                "group_name": g_name,
                "cell_fraction": float(mask_2d.float().mean()),
                "mean_bbox_coverage": float(q_cov[mask_2d].mean()),
                "mean_query_norm": float(q_norms[mask_2d].mean()),
                "mean_true_topk_sim": float(true_sim[mask_2d].mean()),
                "mean_false_max_topk_sim": float(false_max[mask_2d].mean()),
                "mean_margin": float(margin[mask_2d].mean()),
                "single_cell_accuracy": float(cell_acc[mask_2d].mean()),
                "matched_support_border_frac_true": float(m_bor_t[mask_2d].mean()),
                "matched_support_border_frac_false": float("nan"),
                "uniform_total_weight_share": float(mask_2d.float().mean()),
                "norm_weighted_total_share": float((q_w_norm * mask_2d.float()).sum(dim=-1).mean()),
                "norm_gate_total_share": float((q_w_gate * mask_2d.float()).sum(dim=-1).mean()),
            })

        for dist_name, arr in [
            ("patch_topk_true_all", true_sim.flatten().numpy()),
            ("patch_topk_false_max_all", false_max.flatten().numpy()),
            ("patch_topk_true_fg", np.asarray(fg_topk_sims_true)),
            ("patch_topk_false_max_fg", np.asarray(fg_topk_sims_false)),
            ("patch_topk_true_pure_bg", np.asarray(bg_topk_sims_true)),
            ("patch_topk_false_max_pure_bg", np.asarray(bg_topk_sims_false)),
            *[(f"image_score_{k}", np.asarray(v)) for k, v in class_scores_by_rank.items()],
        ]:
            q10, q25, q50, q75, q90 = np.percentile(arr, [10, 25, 50, 75, 90])
            topk_dist_rows.append({
                "shot": shot,
                "distribution": dist_name,
                "count": int(len(arr)),
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)),
                "q10": float(q10),
                "q25": float(q25),
                "median": float(q50),
                "q75": float(q75),
                "q90": float(q90),
            })

        s_n_flat = s_norms.flatten().numpy()
        q_n_flat = q_norms.flatten().numpy()
        sup_qry_rows.append({
            "shot": shot,
            "support_norm_mean": float(s_n_flat.mean()),
            "support_norm_std": float(s_n_flat.std(ddof=1)),
            "support_norm_median": float(np.median(s_n_flat)),
            "query_norm_mean": float(q_n_flat.mean()),
            "query_norm_std": float(q_n_flat.std(ddof=1)),
            "query_norm_median": float(np.median(q_n_flat)),
            "norm_mean_diff_query_minus_support": float(q_n_flat.mean() - s_n_flat.mean()),
            "support_bbox_coverage_mean": float(s_cov.mean()),
            "query_bbox_coverage_mean": float(q_cov.mean()),
            "support_positive_activation_frac": float(np.mean(sup_nonzero_frac_list)),
            "query_positive_activation_frac": float(np.mean(qry_nonzero_frac_list)),
            "channel_mean_correlation": float(np.mean(channel_mean_corr_list)),
            "mean_cos_to_episode_support_mean": float(np.mean(episode_mean_cos_list)),
            "mean_pairwise_support_support_cos": float(np.mean(sup_to_sup_cos_list)),
            "mean_pairwise_query_support_cos": float(np.mean(qry_to_sup_cos_list)),
        })

    _write_csv(output_dir / "spatial_grid_7x7_stats.csv", grid_rows)
    _write_csv(output_dir / "region_and_bbox_summary.csv", region_rows)
    _write_csv(output_dir / "topk_similarity_distribution.csv", topk_dist_rows)
    _write_csv(output_dir / "support_query_distribution_stats.csv", sup_qry_rows)
    _write_csv(output_dir / "case_analysis_samples.csv", case_rows)

    disagreement_summary = {}
    for shot in (1, 5):
        sub = [r for r in case_rows if r["shot"] == shot]
        counts = defaultdict(int)
        for r in sub:
            counts[r["disagreement_type"]] += 1
        g_right_l_wrong = [r for r in sub if r["disagreement_type"] == "global_right_dn4_wrong"]
        fixed_gate = sum(r["fixed_by_norm_gate"] for r in g_right_l_wrong)
        fixed_norm = sum(r["fixed_by_norm_weighted"] for r in g_right_l_wrong)
        disagreement_summary[f"{shot}shot"] = {
            "total_queries": len(sub),
            "counts": dict(counts),
            "global_right_dn4_wrong_fixed_by_norm_gate": fixed_gate,
            "global_right_dn4_wrong_fixed_by_norm_weighted": fixed_norm,
            "global_right_dn4_wrong_fix_rate_gate": fixed_gate / max(len(g_right_l_wrong), 1),
        }
    case_details["disagreement_summary"] = disagreement_summary
    (output_dir / "case_analysis_details.json").write_text(
        json.dumps(case_details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _render_fig1_heatmaps(spatial_plot_data, fig_dir / "fig1_spatial_7x7_heatmaps.png")
    _render_fig2_distributions(spatial_plot_data, fig_dir / "fig2_topk_similarity_distributions.png")
    _render_fig4_case_studies(case_rows, embeddings, bbox_info, selection_plans, val_dataset, fig_dir / "fig4_case_studies_grid.png", device)
    return disagreement_summary


def _render_fig1_heatmaps(spatial_plot_data: dict, save_path: Path):
    canvas = Image.new("RGB", (1080, 690), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((20, 12), "DN4 7x7 Local Descriptor Spatial Diagnostics on CUB val_selection (90 Episodes/Shot)", fill=(10, 10, 10), font=font)
    d1, d5 = spatial_plot_data[1], spatial_plot_data[5]
    panels = [
        (20, 42, d1["bbox_cov"] * 100, ["a) Bird BBox Coverage (%)", "(Coarse 7x7 Grid on 224x224 Crop)"], "ylgn", "{:.0f}", False),
        (370, 42, d1["q_norm"], ["b) Layer4 Feature L2 Norm ||q_u||_2", "(Foreground Energy vs. Border)"], "magma", "{:.1f}", False),
        (720, 42, d1["margin"], ["c) 1-Shot Baseline DN4 Margin", "(True - Max False Top-3 Sim)"], "rdbu", "{:+.2f}", True),
        (20, 362, d5["margin"], ["d) 5-Shot Baseline DN4 Margin", "(True - Max False Top-3 Sim)"], "rdbu", "{:+.2f}", True),
        (370, 362, d1["w_norm"] * 100, ["e) C: Query Norm Weight w_u (%)", "(Uniform = 2.04% per cell)"], "viridis", "{:.2f}", False),
        (720, 362, d1["w_gate"] * 100, ["f) D2: Support Norm Gate Weight (%)", "(Suppresses Border Background)"], "viridis", "{:.2f}", False),
    ]
    for x0, y0, mat, titles, cmap, fmt, div in panels:
        _draw_heatmap_panel(canvas, x0, y0, 38, mat, titles, cmap, fmt, diverging=div)
    canvas.save(save_path)


def _render_fig2_distributions(spatial_plot_data: dict, save_path: Path):
    canvas = Image.new("RGB", (1040, 420), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((20, 10), "Top-3 Local Patch Cosine Similarity Distributions: Foreground (cov>=0.5) vs Pure Background (cov==0)", fill=(15, 15, 15), font=font)
    bins = np.linspace(0.35, 0.90, 36)
    centers = 0.5 * (bins[:-1] + bins[1:])

    for idx_s, shot in enumerate((1, 5)):
        ox = 45 + idx_s * 500
        oy = 48
        pw, ph = 440, 310
        draw.rectangle([ox, oy, ox + pw, oy + ph], outline=(80, 80, 80), fill=(250, 250, 252))
        draw.text((ox + 10, oy - 16), f"{shot}-Shot Patch Top-3 Cosine Similarity Density", fill=(20, 20, 20), font=font)
        ds = spatial_plot_data[shot]
        curves = [
            ("FG -> True Class", ds["fg_true_sims"], (27, 158, 119)),
            ("FG -> Best False", ds["fg_false_sims"], (102, 166, 30)),
            ("Pure BG -> True Class", ds["bg_true_sims"], (117, 112, 179)),
            ("Pure BG -> Best False", ds["bg_false_sims"], (217, 95, 2)),
        ]
        max_d = 12.0
        for leg_i, (label, arr, col) in enumerate(curves):
            hist, _ = np.histogram(arr, bins=bins, density=True)
            pts = []
            for c_val, h_val in zip(centers, hist):
                px = ox + int((c_val - 0.35) / (0.90 - 0.35) * pw)
                py = oy + ph - int(min(h_val / max_d, 1.0) * (ph - 20))
                pts.append((px, py))
            if len(pts) > 1:
                draw.line(pts, fill=col, width=2)
            draw.rectangle([ox + 12, oy + 10 + leg_i * 16, ox + 24, oy + 20 + leg_i * 16], fill=col)
            draw.text((ox + 30, oy + 9 + leg_i * 16), f"{label} (mean={arr.mean():.3f})", fill=(20, 20, 20), font=font)
        for xv in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            px = ox + int((xv - 0.35) / (0.90 - 0.35) * pw)
            draw.line([(px, oy + ph), (px, oy + ph + 4)], fill=(40, 40, 40))
            draw.text((px - 10, oy + ph + 6), f"{xv:.1f}", fill=(40, 40, 40), font=font)
        draw.text((ox + pw // 2 - 60, oy + ph + 22), "Top-3 Cosine Similarity", fill=(20, 20, 20), font=font)
    canvas.save(save_path)


def _render_fig3_ablation(overall_rows: list[dict], save_path: Path):
    key_variants = [
        ("R0_global_cosine", "Global"),
        ("A_dn4_baseline_k3", "A:DN4(k3)"),
        ("B_dn4_baseline_k5", "B:DN4(k5)"),
        ("C_dn4_query_norm_weighted_k3", "C:NormW"),
        ("D1_dn4_support_centered_k3", "D1:Center"),
        ("D2_dn4_support_norm_gate_k3", "D2:NormGate"),
        ("E0_fusion_baseline_k3_w025_zscore", "E0:FuseBase"),
        ("E3_fusion_support_norm_gate_k3_w050_raw", "E3:FuseGate"),
    ]
    canvas = Image.new("RGB", (1120, 440), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((20, 10), "Single-Factor Local Matching Ablation Progression: Selection Plan (Blue) vs Independent Confirmation Plan (Orange)", fill=(15, 15, 15), font=font)

    for idx_s, shot in enumerate((1, 5)):
        ox = 45 + idx_s * 540
        oy = 45
        pw, ph = 500, 320
        ymin, ymax = (55.0, 82.0) if shot == 1 else (78.0, 96.0)
        draw.rectangle([ox, oy, ox + pw, oy + ph], outline=(80, 80, 80), fill=(250, 250, 252))
        draw.text((ox + 10, oy - 16), f"{shot}-Shot 3-Seed Mean Accuracy (%) [Frozen Features]", fill=(20, 20, 20), font=font)

        sel_map = {r["variant_id"]: r for r in overall_rows if r["plan_split"] == "val_selection" and r["shot"] == shot}
        conf_map = {r["variant_id"]: r for r in overall_rows if r["plan_split"] == "val_confirmation" and r["shot"] == shot}

        # Horizontal reference line for Global Cosine on Selection
        g_sel = sel_map["R0_global_cosine"]["mean_acc_pp"]
        gy = oy + ph - int((g_sel - ymin) / (ymax - ymin) * ph)
        draw.line([(ox, gy), (ox + pw, gy)], fill=(43, 92, 143), width=1)

        step = pw // len(key_variants)
        bw = 18
        for i, (vid, short_lbl) in enumerate(key_variants):
            v_sel = sel_map[vid]["mean_acc_pp"]
            v_conf = conf_map[vid]["mean_acc_pp"]
            cx = ox + i * step + step // 2
            h_sel = int(np.clip((v_sel - ymin) / (ymax - ymin), 0.02, 0.98) * ph)
            h_conf = int(np.clip((v_conf - ymin) / (ymax - ymin), 0.02, 0.98) * ph)
            draw.rectangle([cx - bw - 1, oy + ph - h_sel, cx - 1, oy + ph], fill=(43, 92, 143))
            draw.rectangle([cx + 1, oy + ph - h_conf, cx + bw + 1, oy + ph], fill=(217, 95, 2))
            draw.text((cx - bw - 4, oy + ph - h_sel - 13), f"{v_sel:.1f}", fill=(25, 60, 110), font=font)
            draw.text((cx + 1, oy + ph - h_conf - 13), f"{v_conf:.1f}", fill=(170, 65, 0), font=font)
            draw.text((cx - 24, oy + ph + 8), short_lbl, fill=(20, 20, 20), font=font)

        draw.rectangle([ox + 14, oy + 10, ox + 26, oy + 20], fill=(43, 92, 143))
        draw.text((ox + 32, oy + 9), "Selection Plan (seed+10000)", fill=(20, 20, 20), font=font)
        draw.rectangle([ox + 230, oy + 10, ox + 242, oy + 20], fill=(217, 95, 2))
        draw.text((ox + 248, oy + 9), "Confirmation Plan (seed+20000)", fill=(20, 20, 20), font=font)
    canvas.save(save_path)


def _render_fig4_case_studies(case_rows, embeddings, bbox_info, selection_plans, val_dataset, save_path: Path, device: torch.device):
    c1_candidates = [r for r in case_rows if r["shot"] == 1 and r["disagreement_type"] == "global_right_dn4_wrong" and r["fixed_by_norm_gate"] == 1]
    c1 = max(c1_candidates, key=lambda r: r["dn4_norm_gate_margin"] - r["dn4_baseline_margin"])
    c2_candidates = [r for r in case_rows if r["shot"] == 1 and r["disagreement_type"] == "dn4_right_global_wrong"]
    c2 = max(c2_candidates, key=lambda r: r["dn4_baseline_margin"] - r["global_margin"])
    c3_candidates = [r for r in case_rows if r["shot"] == 1 and r["disagreement_type"] == "both_correct"]
    c3 = max(c3_candidates, key=lambda r: r["dn4_norm_gate_margin"])

    selected = [
        ("Case 1: Global Right / Base DN4 Wrong -> Fixed by Norm Gate", c1),
        ("Case 2: Local DN4 Right / Global Cosine Wrong (Part Match)", c2),
        ("Case 3: Both Correct (Strong Center Foreground Match)", c3),
    ]

    canvas = Image.new("RGB", (1180, 860), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((20, 10), "Validation Case Analysis (Coarse 7x7 Layer4 Grid Overlay; Note: Stride 32 with Broad Receptive Fields)", fill=(10, 10, 10), font=font)

    mean_rgb = np.array([0.485, 0.456, 0.406])
    std_rgb = np.array([0.229, 0.224, 0.225])

    for row_idx, (title, rec) in enumerate(selected):
        plan, _, _ = selection_plans[(rec["shot"], rec["seed"])]
        batch = plan["batches"][rec["episode_id"]]
        sup_ids = batch[:5 * rec["shot"]]
        qry_ids = batch[5 * rec["shot"]:]
        sup = torch.stack([embeddings[i] for i in sup_ids]).to(device)
        qry = torch.stack([embeddings[i] for i in qry_ids]).to(device)

        diag_base = diagnose_local_episode(sup, qry, 5, rec["shot"], local_k=3, local_mode="baseline")
        diag_gate = diagnose_local_episode(sup, qry, 5, rec["shot"], local_k=3, local_mode="support_norm_gate")

        q_slot = rec["query_slot"]
        q_idx = rec["query_dataset_index"]
        img_tensor, _ = val_dataset[q_idx]
        img_np = (np.clip(img_tensor.permute(1, 2, 0).numpy() * std_rgb + mean_rgb, 0, 1) * 255).astype(np.uint8)
        pil_crop = Image.fromarray(img_np)
        crop_draw = ImageDraw.Draw(pil_crop)
        for g in range(1, 7):
            crop_draw.line([(g * 32, 0), (g * 32, 224)], fill=(230, 230, 230), width=1)
            crop_draw.line([(0, g * 32), (224, g * 32)], fill=(230, 230, 230), width=1)
        x1, y1, x2, y2 = bbox_info[q_idx]["crop_bbox"]
        crop_draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 120), width=2)

        y0 = 38 + row_idx * 270
        draw.text((20, y0), f"{title} | True: {rec['true_class'][:24]}", fill=(15, 15, 15), font=font)
        draw.text((20, y0 + 14), f"Global: {rec['global_pred_class'][:20]} | BaseDN4: {rec['dn4_baseline_pred_class'][:20]} | GateDN4: {rec['dn4_norm_gate_pred_class'][:20]}", fill=(60, 60, 60), font=font)
        canvas.paste(pil_crop, (20, y0 + 32))

        p_sc = diag_base["patch_class_scores"][q_slot].cpu()
        t_sc = p_sc[:, q_slot]
        f_sc = torch.cat([p_sc[:, :q_slot], p_sc[:, q_slot + 1:]], dim=-1).max(dim=-1).values
        raw_margin_map = (t_sc - f_sc).reshape(7, 7).numpy()
        norm_map = diag_base["query_norms"][q_slot].cpu().reshape(7, 7).numpy()
        gate_w_map = diag_gate["query_weights"][q_slot].cpu().reshape(7, 7).numpy()
        weighted_margin_map = raw_margin_map * (gate_w_map * 49.0)

        _draw_heatmap_panel(canvas, 275, y0, 32, norm_map, ["Layer4 Norm ||q_u||_2", f"BBox Cov={rec['query_bbox_coverage']*100:.0f}%"], "magma", "{:.0f}", diverging=False)
        _draw_heatmap_panel(canvas, 575, y0, 32, raw_margin_map, ["Baseline DN4 Cell Margin", f"Mean Margin={rec['dn4_baseline_margin']:+.3f}"], "rdbu", "{:+.2f}", diverging=True)
        _draw_heatmap_panel(canvas, 875, y0, 32, weighted_margin_map, ["Norm-Gated Cell Contrib", f"Gated Margin={rec['dn4_norm_gate_margin']:+.3f}"], "rdbu", "{:+.2f}", diverging=True)

    canvas.save(save_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/dn4_diagnostics_ablation_v2.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)

    config_path = project_output(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = _inside_project(config["output_dir"])
    records_dir = _inside_project(config["records_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    torch.backends.cudnn.benchmark = False

    data_root = _inside_project(config["data_root"])
    splits_dir = _inside_project(config["splits_dir"])
    train_ds = CUBFewShotDataset(data_root, splits_dir / "train_images.txt")
    val_ds = CUBFewShotDataset(data_root, splits_dir / "val_images.txt", get_cub_transforms(config["image_size"], False))
    if set(train_ds.classes) & set(val_ds.classes):
        raise ValueError("CUB train/val classes overlap")

    torch.hub.set_dir(str(_inside_project("data/cache/torch")))
    manifest_hashes = {split: sha256_file(splits_dir / f"{split}_images.txt") for split in ("train", "val")}
    val_short_hash = manifest_hashes["val"][:12]

    episodes = config["episodes_per_seed"]
    seeds = config["seeds"]
    sel_offset = config["selection_seed_offset"]
    conf_offset = config["confirmation_seed_offset"]

    selection_plans = {}
    confirmation_plans = {}
    needed_indices = set()
    overlap_checks = {}

    for shot in config["shots"]:
        sel_batches_set = set()
        conf_batches_set = set()
        for seed in seeds:
            sel_seed = seed + sel_offset
            conf_seed = seed + conf_offset
            sel_name = f"cub_val_5way_{shot}shot_{config['n_query']}query_{episodes}ep_seed{sel_seed}_{val_short_hash}.json"
            conf_name = f"cub_val_5way_{shot}shot_{config['n_query']}query_{episodes}ep_seed{conf_seed}_{val_short_hash}.json"
            sel_path = output_dir / "episodes" / sel_name
            conf_path = output_dir / "episodes" / conf_name
            sel_plan = load_or_create_plan(sel_path, val_ds, 5, shot, config["n_query"], episodes, sel_seed)
            conf_plan = load_or_create_plan(conf_path, val_ds, 5, shot, config["n_query"], episodes, conf_seed)
            selection_plans[(shot, seed)] = (sel_plan, sel_path, plan_hash(sel_plan))
            confirmation_plans[(shot, seed)] = (conf_plan, conf_path, plan_hash(conf_plan))
            for b in sel_plan["batches"]:
                needed_indices.update(b)
                sel_batches_set.add(tuple(b))
                sel_batches_set.add(frozenset(b))
            for b in conf_plan["batches"]:
                needed_indices.update(b)
                conf_batches_set.add(tuple(b))
                conf_batches_set.add(frozenset(b))
        overlap_checks[f"{shot}shot_exact_or_unordered_batch_overlap"] = len(sel_batches_set & conf_batches_set)
        if overlap_checks[f"{shot}shot_exact_or_unordered_batch_overlap"] != 0:
            raise ValueError(f"Selection and confirmation plans overlap for {shot}-shot!")

    backbone = make_backbone(pretrained=True).to(device).eval()
    weight_info = backbone.backbone_load_info
    sorted_indices = sorted(needed_indices)
    loader = DataLoader(Subset(val_ds, sorted_indices), batch_size=config["batch_size"], shuffle=False)
    embeddings = {}
    pos = 0
    with torch.inference_mode():
        for images, _ in loader:
            feat_batch = spatial_features(backbone, images.to(device)).cpu()
            for feat in feat_batch:
                embeddings[sorted_indices[pos]] = feat
                pos += 1
    del backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bbox_info = _load_cub_val_bbox_coverage(data_root, splits_dir / "val_images.txt", config["image_size"])
    disagreement_summary = run_diagnostics(embeddings, bbox_info, selection_plans, val_ds, output_dir, device)

    ablation_specs = [
        {"group": "Ref", "variant_id": "R0_global_cosine", "method": "protonet", "local_mode": "", "local_k": 0, "local_weight": 0.0, "fusion_scale": "raw", "factor_changed": "Global average pooled cosine baseline"},
        {"group": "A", "variant_id": "A_dn4_baseline_k3", "method": "dn4", "local_mode": "baseline", "local_k": 3, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Original DN4 uniform 1/49 top-3 local cosine"},
        {"group": "B", "variant_id": "B_dn4_baseline_k1", "method": "dn4", "local_mode": "baseline", "local_k": 1, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Top-k parameter k=1"},
        {"group": "B", "variant_id": "B_dn4_baseline_k5", "method": "dn4", "local_mode": "baseline", "local_k": 5, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Top-k parameter k=5"},
        {"group": "B", "variant_id": "B_dn4_baseline_k10", "method": "dn4", "local_mode": "baseline", "local_k": 10, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Top-k parameter k=10"},
        {"group": "C", "variant_id": "C_dn4_query_norm_weighted_k1", "method": "dn4", "local_mode": "query_norm_weighted", "local_k": 1, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Query L2-norm descriptor weighting (k=1)"},
        {"group": "C", "variant_id": "C_dn4_query_norm_weighted_k3", "method": "dn4", "local_mode": "query_norm_weighted", "local_k": 3, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Query L2-norm descriptor weighting (k=3)"},
        {"group": "C", "variant_id": "C_dn4_query_norm_weighted_k5", "method": "dn4", "local_mode": "query_norm_weighted", "local_k": 5, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Query L2-norm descriptor weighting (k=5)"},
        {"group": "D", "variant_id": "D1_dn4_support_centered_k3", "method": "dn4", "local_mode": "support_centered", "local_k": 3, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Support-set mean descriptor centering (k=3)"},
        {"group": "D", "variant_id": "D2_dn4_support_norm_gate_k1", "method": "dn4", "local_mode": "support_norm_gate", "local_k": 1, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Support-median norm background gating (k=1)"},
        {"group": "D", "variant_id": "D2_dn4_support_norm_gate_k3", "method": "dn4", "local_mode": "support_norm_gate", "local_k": 3, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Support-median norm background gating (k=3)"},
        {"group": "D", "variant_id": "D2_dn4_support_norm_gate_k5", "method": "dn4", "local_mode": "support_norm_gate", "local_k": 5, "local_weight": 1.0, "fusion_scale": "raw", "factor_changed": "Support-median norm background gating (k=5)"},
        {"group": "E", "variant_id": "E0_fusion_baseline_k3_w025_zscore", "method": "global_local", "local_mode": "baseline", "local_k": 3, "local_weight": 0.25, "fusion_scale": "class_zscore", "factor_changed": "Fusion with baseline DN4 (w=0.25, zscore)"},
        {"group": "E", "variant_id": "E0_fusion_baseline_k3_w025_raw", "method": "global_local", "local_mode": "baseline", "local_k": 3, "local_weight": 0.25, "fusion_scale": "raw", "factor_changed": "Fusion with baseline DN4 (w=0.25, raw)"},
        {"group": "E", "variant_id": "E1_fusion_norm_weighted_k3_w025_raw", "method": "global_local", "local_mode": "query_norm_weighted", "local_k": 3, "local_weight": 0.25, "fusion_scale": "raw", "factor_changed": "Fusion with C query_norm_weighted (w=0.25, raw)"},
        {"group": "E", "variant_id": "E1_fusion_norm_weighted_k3_w050_raw", "method": "global_local", "local_mode": "query_norm_weighted", "local_k": 3, "local_weight": 0.50, "fusion_scale": "raw", "factor_changed": "Fusion with C query_norm_weighted (w=0.50, raw)"},
        {"group": "E", "variant_id": "E2_fusion_support_centered_k3_w025_raw", "method": "global_local", "local_mode": "support_centered", "local_k": 3, "local_weight": 0.25, "fusion_scale": "raw", "factor_changed": "Fusion with D1 support_centered (w=0.25, raw)"},
        {"group": "E", "variant_id": "E3_fusion_support_norm_gate_k3_w015_raw", "method": "global_local", "local_mode": "support_norm_gate", "local_k": 3, "local_weight": 0.15, "fusion_scale": "raw", "factor_changed": "Fusion with D2 support_norm_gate (w=0.15, raw)"},
        {"group": "E", "variant_id": "E3_fusion_support_norm_gate_k3_w025_raw", "method": "global_local", "local_mode": "support_norm_gate", "local_k": 3, "local_weight": 0.25, "fusion_scale": "raw", "factor_changed": "Fusion with D2 support_norm_gate (w=0.25, raw)"},
        {"group": "E", "variant_id": "E3_fusion_support_norm_gate_k3_w050_raw", "method": "global_local", "local_mode": "support_norm_gate", "local_k": 3, "local_weight": 0.50, "fusion_scale": "raw", "factor_changed": "Fusion with D2 support_norm_gate (w=0.50, raw)"},
        {"group": "E", "variant_id": "E3_fusion_support_norm_gate_k3_w025_zscore", "method": "global_local", "local_mode": "support_norm_gate", "local_k": 3, "local_weight": 0.25, "fusion_scale": "class_zscore", "factor_changed": "Fusion with D2 support_norm_gate (w=0.25, zscore)"},
    ]

    default_temp = config["default_temperature"]
    zscore_temp = config["zscore_temperature"]

    episode_rows = []
    with torch.inference_mode():
        for plan_split, plan_map in [("val_selection", selection_plans), ("val_confirmation", confirmation_plans)]:
            for (shot, seed), (plan, _, digest) in plan_map.items():
                labels = torch.arange(5, device=device)
                for episode_id, batch in enumerate(plan["batches"]):
                    features = torch.stack([embeddings[idx] for idx in batch]).to(device)
                    sup_cnt = 5 * shot
                    sup, qry = features[:sup_cnt], features[sup_cnt:]
                    g_raw = prototype_scores(sup.mean((-1, -2)), qry.mean((-1, -2)), 5, shot, "cosine")
                    local_cache = {}
                    for spec in ablation_specs:
                        if spec["method"] == "protonet":
                            raw_scores = g_raw
                            logits = raw_scores / default_temp
                        elif spec["method"] == "dn4":
                            key = (spec["local_mode"], spec["local_k"])
                            if key not in local_cache:
                                local_cache[key] = local_descriptor_scores(sup, qry, 5, shot, spec["local_k"], spec["local_mode"])
                            raw_scores = local_cache[key]
                            logits = raw_scores / default_temp
                        else:
                            key = (spec["local_mode"], spec["local_k"])
                            if key not in local_cache:
                                local_cache[key] = local_descriptor_scores(sup, qry, 5, shot, spec["local_k"], spec["local_mode"])
                            l_raw = local_cache[key]
                            w = spec["local_weight"]
                            if spec["fusion_scale"] == "class_zscore":
                                raw_scores = (1.0 - w) * FewShotModel._align_class_scores(g_raw) + w * FewShotModel._align_class_scores(l_raw)
                                logits = raw_scores / zscore_temp
                            else:
                                raw_scores = (1.0 - w) * g_raw + w * l_raw
                                logits = raw_scores / default_temp
                        m_std = evaluation_metrics(logits, labels)
                        m_z = evaluation_metrics(FewShotModel._align_class_scores(raw_scores), labels)
                        episode_rows.append({
                            "plan_split": plan_split,
                            "shot": shot,
                            "seed": seed,
                            "episode_id": episode_id,
                            "group": spec["group"],
                            "variant_id": spec["variant_id"],
                            "method": spec["method"],
                            "local_mode": spec["local_mode"],
                            "local_k": spec["local_k"],
                            "local_weight": spec["local_weight"],
                            "fusion_scale": spec["fusion_scale"],
                            "plan_sha256": digest,
                            "accuracy": m_std["accuracy"],
                            "macro_f1": m_std["macro_f1"],
                            "nll": m_std["nll"],
                            "ece": m_std["ece"],
                            "zscore_nll": m_z["nll"],
                            "zscore_ece": m_z["ece"],
                        })

    grouped_seed = defaultdict(list)
    for r in episode_rows:
        grouped_seed[(r["plan_split"], r["shot"], r["seed"], r["variant_id"])].append(r)

    spec_by_id = {s["variant_id"]: s for s in ablation_specs}
    seed_rows = []
    for (plan_split, shot, seed, vid), items in sorted(grouped_seed.items()):
        spec = spec_by_id[vid]
        seed_rows.append({
            "plan_split": plan_split,
            "shot": shot,
            "seed": seed,
            "group": spec["group"],
            "variant_id": vid,
            "method": spec["method"],
            "local_mode": spec["local_mode"],
            "local_k": spec["local_k"],
            "local_weight": spec["local_weight"],
            "fusion_scale": spec["fusion_scale"],
            "episodes": len(items),
            "plan_sha256": items[0]["plan_sha256"],
            **{m: sum(x[m] for x in items) / len(items) for m in ("accuracy", "macro_f1", "nll", "ece", "zscore_nll", "zscore_ece")},
        })

    grouped_overall = defaultdict(list)
    for r in seed_rows:
        grouped_overall[(r["plan_split"], r["shot"], r["variant_id"])].append(r)

    overall_rows = []
    for plan_split in ("val_selection", "val_confirmation"):
        for shot in config["shots"]:
            for spec in ablation_specs:
                vid = spec["variant_id"]
                s_items = sorted(grouped_overall[(plan_split, shot, vid)], key=lambda x: x["seed"])
                ep_items = [r for r in episode_rows if r["plan_split"] == plan_split and r["shot"] == shot and r["variant_id"] == vid]
                acc_mean, acc_std, ci_lo, ci_hi = _ci95([x["accuracy"] * 100.0 for x in s_items])
                _, _, ep_ci_lo, ep_ci_hi = _ci95([x["accuracy"] * 100.0 for x in ep_items])
                f1_mean = sum(x["macro_f1"] * 100.0 for x in s_items) / len(s_items)
                nll_mean = sum(x["nll"] for x in s_items) / len(s_items)
                ece_mean = sum(x["ece"] for x in s_items) / len(s_items)
                znll_mean = sum(x["zscore_nll"] for x in s_items) / len(s_items)
                zece_mean = sum(x["zscore_ece"] for x in s_items) / len(s_items)
                overall_rows.append({
                    "plan_split": plan_split,
                    "shot": shot,
                    "group": spec["group"],
                    "variant_id": vid,
                    "factor_changed": spec["factor_changed"],
                    "method": spec["method"],
                    "local_mode": spec["local_mode"],
                    "local_k": spec["local_k"],
                    "local_weight": spec["local_weight"],
                    "fusion_scale": spec["fusion_scale"],
                    "seed42_acc_pp": round(s_items[0]["accuracy"] * 100.0, 2),
                    "seed43_acc_pp": round(s_items[1]["accuracy"] * 100.0, 2),
                    "seed44_acc_pp": round(s_items[2]["accuracy"] * 100.0, 2),
                    "mean_acc_pp": round(acc_mean, 2),
                    "seed_std_pp": round(acc_std, 2),
                    "seed_ci95_low_pp": round(ci_lo, 2),
                    "seed_ci95_high_pp": round(ci_hi, 2),
                    "episode_ci95_low_pp": round(ep_ci_lo, 2),
                    "episode_ci95_high_pp": round(ep_ci_hi, 2),
                    "mean_macro_f1_pp": round(f1_mean, 2),
                    "mean_nll": round(nll_mean, 4),
                    "mean_ece": round(ece_mean, 4),
                    "mean_zscore_nll": round(znll_mean, 4),
                    "mean_zscore_ece": round(zece_mean, 4),
                })

    _write_csv(output_dir / "ablation_episode_metrics.csv", episode_rows)
    _write_csv(output_dir / "ablation_seed_summary.csv", seed_rows)
    _write_csv(output_dir / "ablation_overall_summary.csv", overall_rows)
    _write_csv(records_dir / "dn4_v2_ablation_seed_summary.csv", seed_rows)
    _write_csv(records_dir / "dn4_v2_ablation_overall_summary.csv", overall_rows)

    _render_fig3_ablation(overall_rows, output_dir / "figures/fig3_ablation_progression.png")

    record = {
        "schema_version": 2,
        "experiment": config["experiment_name"],
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "code_fingerprint_sha256": code_fingerprint(),
        "split_sha256": manifest_hashes,
        "backbone_load_info": weight_info,
        "plan_disjointness_check": overlap_checks,
        "disagreement_summary": disagreement_summary,
        "outputs": {
            "spatial_grid_7x7_stats": str(output_dir / "spatial_grid_7x7_stats.csv"),
            "region_and_bbox_summary": str(output_dir / "region_and_bbox_summary.csv"),
            "topk_similarity_distribution": str(output_dir / "topk_similarity_distribution.csv"),
            "support_query_distribution_stats": str(output_dir / "support_query_distribution_stats.csv"),
            "case_analysis_samples": str(output_dir / "case_analysis_samples.csv"),
            "ablation_episode_metrics": str(output_dir / "ablation_episode_metrics.csv"),
            "ablation_seed_summary": str(output_dir / "ablation_seed_summary.csv"),
            "ablation_overall_summary": str(output_dir / "ablation_overall_summary.csv"),
        },
    }
    (output_dir / "diagnostics_run_record.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (records_dir / "dn4_v2_diagnostics_run_record.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "completed", "output_dir": str(output_dir), "overlap_checks": overlap_checks}, ensure_ascii=False))
    return record


if __name__ == "__main__":
    main()
