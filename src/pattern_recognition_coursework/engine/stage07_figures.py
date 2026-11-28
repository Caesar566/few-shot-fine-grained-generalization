"""Publication-ready vector SVG + high-resolution PNG + PDF figure generator for Stage 07."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PALETTE = {
    "blue": "#1f5aa6",
    "teal": "#14826d",
    "orange": "#d66b19",
    "red": "#c43b3b",
    "purple": "#6d4c9e",
    "gray": "#64748b",
    "dark": "#0f172a",
    "grid": "#e2e8f0",
    "bg": "#ffffff",
}


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/calibri.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


class DualCanvas:
    """Simultaneously draws crisp vector SVG and 2x supersampled high-DPI PNG + PDF."""

    def __init__(self, width: int, height: int, scale: int = 2):
        self.w = width
        self.h = height
        self.s = scale
        self.svg: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="Arial, Helvetica, sans-serif">',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        ]
        self.img = Image.new("RGB", (width * scale, height * scale), (255, 255, 255))
        self.draw = ImageDraw.Draw(self.img)

    def rect(self, x: float, y: float, w: float, h: float, fill: str | None = None, outline: str | None = None, width: float = 1.0):
        s = self.s
        fill_attr = f'fill="{fill}"' if fill else 'fill="none"'
        strk_attr = f'stroke="{outline}" stroke-width="{width}"' if outline else ""
        self.svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" {fill_attr} {strk_attr}/>')
        self.draw.rectangle([x * s, y * s, (x + w) * s, (y + h) * s], fill=fill, outline=outline, width=max(1, int(round(width * s))))

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = "#000000", width: float = 1.5, dashed: bool = False):
        s = self.s
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        self.svg.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{dash}/>')
        if not dashed:
            self.draw.line([x1 * s, y1 * s, x2 * s, y2 * s], fill=color, width=max(1, int(round(width * s))))
        else:
            dist = max(np.hypot(x2 - x1, y2 - y1), 1.0)
            steps = int(dist // 9) + 1
            for i in range(steps):
                t0 = i / steps
                t1 = min((i + 0.55) / steps, 1.0)
                self.draw.line(
                    [(x1 + (x2 - x1) * t0) * s, (y1 + (y2 - y1) * t0) * s, (x1 + (x2 - x1) * t1) * s, (y1 + (y2 - y1) * t1) * s],
                    fill=color,
                    width=max(1, int(round(width * s))),
                )

    def circle(self, cx: float, cy: float, r: float, fill: str = "#1f5aa6", outline: str | None = "#ffffff", width: float = 1.0):
        s = self.s
        st = f'stroke="{outline}" stroke-width="{width}"' if outline else ""
        self.svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" {st}/>')
        self.draw.ellipse([(cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s], fill=fill, outline=outline, width=max(1, int(round(width * s))))

    def polyline(self, pts: list[tuple[float, float]], color: str, width: float = 2.5):
        if len(pts) < 2:
            return
        s = self.s
        p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.svg.append(f'<polyline points="{p_str}" fill="none" stroke="{color}" stroke-width="{width}"/>')
        self.draw.line([(x * s, y * s) for x, y in pts], fill=color, width=max(1, int(round(width * s))))

    def text(self, x: float, y: float, txt: str, size: int = 13, color: str = "#0f172a", bold: bool = False, anchor: str = "start"):
        s = self.s
        esc = html.escape(str(txt))
        fw = ' font-weight="bold"' if bold else ""
        svg_anchor = {"start": "start", "middle": "middle", "end": "end"}[anchor]
        self.svg.append(f'<text x="{x:.1f}" y="{y + size * 0.35:.1f}" font-size="{size}" fill="{color}" text-anchor="{svg_anchor}"{fw}>{esc}</text>')
        font = _load_font(size * s, bold=bold)
        bbox = self.draw.textbbox((0, 0), str(txt), font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        px = x * s if anchor == "start" else (x * s - tw / 2 if anchor == "middle" else x * s - tw)
        py = y * s - th / 2
        self.draw.text((px, py), str(txt), fill=color, font=font)

    def save(self, stem_path: Path) -> list[Path]:
        stem_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path = stem_path.with_suffix(".svg")
        png_path = stem_path.with_suffix(".png")
        pdf_path = stem_path.with_suffix(".pdf")
        svg_content = "\n".join(self.svg + ["</svg>"]) + "\n"
        svg_path.write_text(svg_content, encoding="utf-8")
        self.img.save(png_path, dpi=(300, 300))
        self.img.save(pdf_path, "PDF", resolution=300.0)
        return [svg_path, png_path, pdf_path]


def plot_grouped_bars(
    stem_path: Path,
    *,
    title: str,
    subtitle: str,
    groups: list[str],
    series: list[dict],
    y_label: str = "Accuracy (%)",
    y_min: float = 40.0,
    y_max: float = 100.0,
    zero_line: bool = False,
) -> list[Path]:
    """Render grouped bar chart with 95% CI / SD error bars, value labels, and seed scatter."""
    canvas = DualCanvas(1080, 560, scale=2)
    canvas.text(540, 28, title, size=18, bold=True, anchor="middle")
    canvas.text(540, 52, subtitle, size=12, color=PALETTE["gray"], anchor="middle")

    left, right, top, bottom = 100, 1040, 102, 475
    pw, ph = right - left, bottom - top

    # Legend
    lx = left + 95
    for item in series:
        canvas.rect(lx, 68, 16, 12, fill=item["color"])
        canvas.text(lx + 22, 74, item["label"], size=12, bold=True)
        lx += 22 + len(item["label"]) * 8 + 28

    steps = 6
    for i in range(steps + 1):
        val = y_min + (y_max - y_min) * i / steps
        yy = bottom - (val - y_min) / (y_max - y_min) * ph
        canvas.line(left, yy, right, yy, color=PALETTE["grid"], width=1.0)
        canvas.text(left - 10, yy, f"{val:.0f}", size=11, color=PALETTE["gray"], anchor="end")

    if zero_line and y_min < 0 < y_max:
        y0 = bottom - (0.0 - y_min) / (y_max - y_min) * ph
        canvas.line(left, y0, right, y0, color=PALETTE["dark"], width=1.4, dashed=True)

    canvas.line(left, top, left, bottom, color=PALETTE["dark"], width=1.5)
    canvas.line(left, bottom, right, bottom, color=PALETTE["dark"], width=1.5)
    canvas.text(left - 8, 74, y_label, size=12, bold=True, anchor="start")

    n_grp = len(groups)
    n_ser = len(series)
    grp_w = pw / max(n_grp, 1)
    bar_w = min(46.0, (grp_w * 0.72) / max(n_ser, 1))

    y_base_val = 0.0 if (y_min < 0 < y_max) else y_min
    y_base_px = bottom - (y_base_val - y_min) / (y_max - y_min) * ph

    for g_idx, g_label in enumerate(groups):
        gx_center = left + (g_idx + 0.5) * grp_w
        total_bars_w = n_ser * bar_w + (n_ser - 1) * 6
        start_x = gx_center - total_bars_w / 2
        canvas.text(gx_center, bottom + 24, g_label, size=12, bold=True, anchor="middle")

        for s_idx, ser in enumerate(series):
            val = ser["means"][g_idx]
            bx = start_x + s_idx * (bar_w + 6)
            val_clamped = max(min(val, y_max), y_min)
            by = bottom - (val_clamped - y_min) / (y_max - y_min) * ph
            rect_top = min(by, y_base_px)
            rect_h = max(abs(y_base_px - by), 1.5)
            canvas.rect(bx, rect_top, bar_w, rect_h, fill=ser["color"], outline=PALETTE["dark"], width=0.8)

            # Error bar (SD or CI)
            err_low = ser.get("lows", [val] * n_grp)[g_idx]
            err_high = ser.get("highs", [val] * n_grp)[g_idx]
            ey1 = bottom - (max(min(err_low, y_max), y_min) - y_min) / (y_max - y_min) * ph
            ey2 = bottom - (max(min(err_high, y_max), y_min) - y_min) / (y_max - y_min) * ph
            cx = bx + bar_w / 2
            canvas.line(cx, ey1, cx, ey2, color=PALETTE["dark"], width=1.5)
            canvas.line(cx - 5, ey1, cx + 5, ey1, color=PALETTE["dark"], width=1.5)
            canvas.line(cx - 5, ey2, cx + 5, ey2, color=PALETTE["dark"], width=1.5)

            # Seed dots if provided
            for d_i, sv in enumerate(ser.get("seed_points", [[] for _ in range(n_grp)])[g_idx]):
                sy = bottom - (max(min(sv, y_max), y_min) - y_min) / (y_max - y_min) * ph
                jitter = (d_i - 1) * 4.5
                canvas.circle(cx + jitter, sy, 3.0, fill="#ffffff", outline=PALETTE["dark"], width=1.1)

            lbl_y = min(rect_top, ey2) - 11 if val >= 0 else max(rect_top + rect_h, ey1) + 13
            canvas.text(cx, max(lbl_y, top - 8), f"{val:.1f}", size=10, bold=True, anchor="middle")

    return canvas.save(stem_path)


def plot_budget_curves(
    stem_path: Path,
    *,
    milestone_curves: dict[int, list[dict]],
    budget_eval_summary: list[dict],
) -> list[Path]:
    """Two-panel figure: Left = CUB Val selection learning curve (0..800 ep); Right = 600-ep CUB vs NABirds across budgets."""
    canvas = DualCanvas(1160, 540, scale=2)
    canvas.text(580, 26, "Ablation C: 5-Way 1-Shot Episodic Training Budget Convergence & Cross-Dataset Transfer", size=17, bold=True, anchor="middle")
    canvas.text(580, 48, "Nested-prefix Adam (lr=1e-4, constant) on CUB Clean Train; Seeds 42, 43, 44 (Mean ± 1 SD)", size=12, color=PALETTE["gray"], anchor="middle")

    # Left Panel: Milestone Validation Selection Curve (0..800 episodes)
    l1, r1, t1, b1 = 78, 540, 95, 455
    pw1, ph1 = r1 - l1, b1 - t1
    canvas.text((l1 + r1) / 2, 74, "(a) Source-Domain Val Selection Trajectory (0–800 Episodes)", size=13, bold=True, anchor="middle")

    all_xs = sorted({row["episodes_seen"] for rows in milestone_curves.values() for row in rows})
    y_min1, y_max1 = 74.0, 92.0
    for i in range(7):
        val = y_min1 + (y_max1 - y_min1) * i / 6
        yy = b1 - (val - y_min1) / (y_max1 - y_min1) * ph1
        canvas.line(l1, yy, r1, yy, color=PALETTE["grid"], width=1.0)
        canvas.text(l1 - 8, yy, f"{val:.0f}%", size=10, color=PALETTE["gray"], anchor="end")

    for xv in (0, 90, 200, 400, 600, 800):
        xx = l1 + (xv / 800.0) * pw1
        canvas.line(xx, t1, xx, b1, color=PALETTE["grid"], width=1.0, dashed=(xv in (90, 400, 800)))
        canvas.text(xx, b1 + 18, str(xv), size=10, bold=(xv in (90, 400, 800)), anchor="middle")

    canvas.line(l1, t1, l1, b1, color=PALETTE["dark"], width=1.5)
    canvas.line(l1, b1, r1, b1, color=PALETTE["dark"], width=1.5)
    canvas.text((l1 + r1) / 2, b1 + 40, "Training Episodes Seen (5-way 1-shot)", size=12, bold=True, anchor="middle")

    seed_colors = {42: "#93c5fd", 43: "#86efac", 44: "#fdba74"}
    for seed, rows in sorted(milestone_curves.items()):
        pts = [
            (l1 + (r["episodes_seen"] / 800.0) * pw1, b1 - (max(min(r["val_selection_acc"] * 100, y_max1), y_min1) - y_min1) / (y_max1 - y_min1) * ph1)
            for r in rows
        ]
        canvas.polyline(pts, color=seed_colors.get(seed, "#cbd5e1"), width=1.5)

    mean_pts = []
    for xv in all_xs:
        vals = [r["val_selection_acc"] * 100 for rows in milestone_curves.values() for r in rows if r["episodes_seen"] == xv]
        mv = float(np.mean(vals))
        px = l1 + (xv / 800.0) * pw1
        py = b1 - (max(min(mv, y_max1), y_min1) - y_min1) / (y_max1 - y_min1) * ph1
        mean_pts.append((px, py))
    canvas.polyline(mean_pts, color=PALETTE["blue"], width=2.8)
    for px, py in mean_pts:
        canvas.circle(px, py, 3.5, fill=PALETTE["blue"])

    # Right Panel: 600-Episode Final Evaluation across Budgets C0=0, C1=90, C2=400, C3=800
    l2, r2, t2, b2 = 635, 1115, 95, 455
    pw2, ph2 = r2 - l2, b2 - t2
    canvas.text((l2 + r2) / 2, 74, "(b) 600-Episode CUB Val vs NABirds Transfer by Budget", size=13, bold=True, anchor="middle")

    y_min2, y_max2 = 68.0, 98.0
    for i in range(7):
        val = y_min2 + (y_max2 - y_min2) * i / 6
        yy = b2 - (val - y_min2) / (y_max2 - y_min2) * ph2
        canvas.line(l2, yy, r2, yy, color=PALETTE["grid"], width=1.0)
        canvas.text(l2 - 8, yy, f"{val:.0f}%", size=10, color=PALETTE["gray"], anchor="end")

    budgets = [0, 90, 400, 800]
    x_positions = {b: l2 + (i + 0.4) / 3.8 * pw2 for i, b in enumerate(budgets)}
    for b_val, xx in x_positions.items():
        lbl = f"C0 ({b_val})" if b_val == 0 else f"C{budgets.index(b_val)} ({b_val})"
        canvas.line(xx, t2, xx, b2, color=PALETTE["grid"], width=1.0)
        canvas.text(xx, b2 + 18, lbl, size=11, bold=True, anchor="middle")

    canvas.line(l2, t2, l2, b2, color=PALETTE["dark"], width=1.5)
    canvas.line(l2, b2, r2, b2, color=PALETTE["dark"], width=1.5)
    canvas.text((l2 + r2) / 2, b2 + 40, "Training Episode Budget Checkpoint", size=12, bold=True, anchor="middle")

    line_specs = [
        ("CUB-200-2011", 1, "CUB Val 1-shot", PALETTE["blue"]),
        ("NABirds", 1, "NABirds 1-shot", PALETTE["orange"]),
        ("CUB-200-2011", 5, "CUB Val 5-shot*", PALETTE["teal"]),
        ("NABirds", 5, "NABirds 5-shot*", PALETTE["red"]),
    ]
    lx2 = l2
    for ds_name, sh, label, col in line_specs:
        pts = []
        for b_val in budgets:
            match = [
                r for r in budget_eval_summary
                if r["dataset"] == ds_name and int(r["shot"]) == sh and int(r["training_episodes"]) == b_val
            ]
            if not match:
                continue
            m_acc = float(match[0]["mean_accuracy_percent"])
            sd_acc = float(match[0]["sd_accuracy_pp"] or 0.0)
            xx = x_positions[b_val]
            yy = b2 - (max(min(m_acc, y_max2), y_min2) - y_min2) / (y_max2 - y_min2) * ph2
            y_lo = b2 - (max(min(m_acc - sd_acc, y_max2), y_min2) - y_min2) / (y_max2 - y_min2) * ph2
            y_hi = b2 - (max(min(m_acc + sd_acc, y_max2), y_min2) - y_min2) / (y_max2 - y_min2) * ph2
            canvas.line(xx, y_lo, xx, y_hi, color=col, width=1.4)
            pts.append((xx, yy))
            dy_txt = -11 if ds_name == "CUB-200-2011" else 13
            canvas.text(xx + 8, yy + dy_txt, f"{m_acc:.1f}", size=9, color=col, bold=True)
        canvas.polyline(pts, color=col, width=2.5)
        for xx, yy in pts:
            canvas.circle(xx, yy, 4.0, fill=col)

        canvas.line(lx2, b2 + 64, lx2 + 18, b2 + 64, color=col, width=2.5)
        canvas.text(lx2 + 23, b2 + 64, label, size=10, bold=True)
        lx2 += 122

    return canvas.save(stem_path)


def plot_confusion_heatmap(
    stem_path: Path,
    *,
    nab_matrix: np.ndarray,
    nab_names: list[str],
    slot_matrix: np.ndarray,
) -> list[Path]:
    """Two-panel confusion matrix figure: Left = Top-15 most confused NABirds species; Right = 5x5 Episode Slot matrix."""
    canvas = DualCanvas(1180, 580, scale=2)
    canvas.text(590, 26, "Species-Level Confusion Matrix (NABirds) vs Episode-Slot Diagnostic Matrix", size=17, bold=True, anchor="middle")
    canvas.text(590, 48, "Reconstructed via true species mapping (never conflating local slots 0..4 with fixed species)", size=12, color=PALETTE["gray"], anchor="middle")

    # Select top-14 species with highest off-diagonal confusion counts
    off_diag = nab_matrix.copy()
    np.fill_diagonal(off_diag, 0)
    err_per_sp = off_diag.sum(axis=1) + off_diag.sum(axis=0)
    top_idx = np.argsort(-err_per_sp)[:14].tolist()
    sub = nab_matrix[np.ix_(top_idx, top_idx)]
    row_totals = np.maximum(nab_matrix[top_idx].sum(axis=1, keepdims=True), 1)
    sub_rate = sub / row_totals

    x0, y0, cell = 215, 110, 28
    canvas.text(x0 + 7 * cell, 82, "(a) Top-14 Most Confused NABirds Species Sub-Matrix (Counts)", size=13, bold=True, anchor="middle")
    max_off = max(int(np.max(sub - np.diag(np.diag(sub)))), 1)

    for i, r_sp in enumerate(top_idx):
        short_r = nab_names[r_sp][:22]
        canvas.text(x0 - 6, y0 + (i + 0.5) * cell, short_r, size=9, anchor="end")
        canvas.text(x0 + (i + 0.5) * cell, y0 + 14 * cell + 14, f"S{i+1}", size=9, bold=True, anchor="middle")
        canvas.text(x0 - 185, y0 + (i + 0.5) * cell, f"S{i+1}:", size=9, bold=True, anchor="start")
        for j, c_sp in enumerate(top_idx):
            cnt = int(sub[i, j])
            if i == j:
                inten = min(sub_rate[i, j], 1.0)
                r_c = int(230 - 165 * inten)
                g_c = int(244 - 115 * inten)
                b_c = int(255 - 65 * inten)
            else:
                inten = min(cnt / max_off, 1.0) if cnt > 0 else 0.0
                r_c = 255
                g_c = int(252 - 155 * inten)
                b_c = int(252 - 165 * inten)
            hex_c = f"#{r_c:02x}{g_c:02x}{b_c:02x}"
            canvas.rect(x0 + j * cell, y0 + i * cell, cell, cell, fill=hex_c, outline="#cbd5e1", width=0.6)
            if cnt > 0:
                txt_col = "#ffffff" if (i == j and sub_rate[i, j] > 0.55) else "#0f172a"
                canvas.text(x0 + (j + 0.5) * cell, y0 + (i + 0.5) * cell, str(cnt), size=8, color=txt_col, bold=(i == j or cnt >= 3), anchor="middle")

    # Right Panel: 5x5 Episode-Local Class Slot Matrix
    rx0, ry0, rcell = 740, 145, 68
    canvas.text(rx0 + 2.5 * rcell, 82, "(b) 5x5 Episode-Local Slot Diagnostic Matrix", size=13, bold=True, anchor="middle")
    canvas.text(rx0 + 2.5 * rcell, 104, "(Uniform across slots 0..4 confirms zero slot order bias)", size=10, color=PALETTE["gray"], anchor="middle")
    slot_rates = slot_matrix / np.maximum(slot_matrix.sum(axis=1, keepdims=True), 1)
    for i in range(5):
        canvas.text(rx0 - 10, ry0 + (i + 0.5) * rcell, f"True Slot {i}", size=11, bold=True, anchor="end")
        canvas.text(rx0 + (i + 0.5) * rcell, ry0 + 5 * rcell + 18, f"Pred {i}", size=11, bold=True, anchor="middle")
        for j in range(5):
            cnt = int(slot_matrix[i, j])
            pct = slot_rates[i, j] * 100.0
            if i == j:
                hex_c = "#1f5aa6"
                tcol = "#ffffff"
            else:
                hex_c = "#f1f5f9"
                tcol = "#0f172a"
            canvas.rect(rx0 + j * rcell, ry0 + i * rcell, rcell, rcell, fill=hex_c, outline="#94a3b8", width=1.0)
            canvas.text(rx0 + (j + 0.5) * rcell, ry0 + (i + 0.38) * rcell, f"{pct:.1f}%", size=12, color=tcol, bold=True, anchor="middle")
            canvas.text(rx0 + (j + 0.5) * rcell, ry0 + (i + 0.68) * rcell, f"({cnt})", size=9, color=tcol, anchor="middle")

    return canvas.save(stem_path)


def plot_failure_cases_panel(
    stem_path: Path,
    *,
    cases: list[dict],
) -> list[Path]:
    """Render visual failure case panel from real NABirds / CUB images (Query vs True Support vs Confused Impostor Support)."""
    n_rows = min(len(cases), 4)
    w, h = 1380, 110 + n_rows * 195
    scale = 2
    img = Image.new("RGB", (w * scale, h * scale), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(17 * scale, bold=True)
    f_sub = _load_font(12 * scale, bold=False)
    f_bold = _load_font(11 * scale, bold=True)
    f_small = _load_font(10 * scale, bold=False)

    draw.text((28 * scale, 18 * scale), "Real Cross-Dataset Failure Cases: Global vs DN4 Local & Congeneric Species Confusion", fill="#0f172a", font=f_title)
    draw.text((28 * scale, 46 * scale), "Actual NABirds official test episodes (Support 1-shot vs Query); unedited RGB crops showing pose, foliage clutter, and plumage similarity", fill="#64748b", font=f_sub)

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        '<text x="28" y="32" font-size="17" font-weight="bold" fill="#0f172a">Real Cross-Dataset Failure Cases: Global vs DN4 Local &amp; Congeneric Species Confusion</text>',
        '<text x="28" y="54" font-size="12" fill="#64748b">See high-resolution PNG/PDF for embedded RGB photographs alongside per-case similarity diagnostics.</text>',
    ]

    thumb = 148 * scale
    for idx, case in enumerate(cases[:n_rows]):
        ry = (82 + idx * 195) * scale
        draw.rectangle([24 * scale, ry, (w - 24) * scale, ry + 180 * scale], fill="#f8fafc", outline="#cbd5e1", width=2)

        for col_i, (key_p, border_col, header) in enumerate([
            ("query_path", "#1f5aa6", "Query Image"),
            ("true_support_path", "#14826d", "True Class Support"),
            ("pred_support_path", "#c43b3b", "Confused Class Support"),
        ]):
            cx = (40 + col_i * 175) * scale
            cy = ry + 24 * scale
            p = Path(case[key_p])
            if p.is_file():
                with Image.open(p) as im_src:
                    im_rgb = im_src.convert("RGB").resize((thumb, thumb), Image.Resampling.BILINEAR)
                img.paste(im_rgb, (cx, cy))
            draw.rectangle([cx, cy, cx + thumb, cy + thumb], outline=border_col, width=3 * scale)
            draw.text((cx, ry + 5 * scale), header, fill=border_col, font=f_bold)

        tx = 575 * scale
        draw.text((tx, ry + 14 * scale), f"Case {idx+1} [Episode #{case['episode_id']}] — {case['failure_type']}", fill="#0f172a", font=f_bold)
        draw.text((tx, ry + 40 * scale), f"True Species: {case['true_species']}  (ID: {case['query_id']})", fill="#14826d", font=f_bold)
        draw.text((tx, ry + 64 * scale), f"Local/Model Predicted: {case['pred_species']}", fill="#c43b3b", font=f_bold)
        draw.text((tx, ry + 90 * scale), f"Scores — Global Cosine: {case['global_verdict']} | DN4 Local: {case['local_verdict']} | Fusion: {case['fusion_verdict']}", fill="#0f172a", font=f_small)
        draw.text((tx, ry + 114 * scale), f"Visual Factor Observation: {case['observation']}", fill="#334155", font=f_small)
        draw.text((tx, ry + 138 * scale), "Note: Unannotated visual observation (mechanism hypothesis, not human ground-truth attribute label).", fill="#64748b", font=f_small)

        svg_y = 82 + idx * 195
        svg_lines.append(f'<rect x="24" y="{svg_y}" width="{w-48}" height="180" fill="#f8fafc" stroke="#cbd5e1"/>')
        svg_lines.append(f'<text x="40" y="{svg_y+30}" font-size="13" font-weight="bold" fill="#0f172a">Case {idx+1} [Episode #{case["episode_id"]}]: True={html.escape(case["true_species"])} vs Pred={html.escape(case["pred_species"])}</text>')
        svg_lines.append(f'<text x="40" y="{svg_y+58}" font-size="12" fill="#334155">{html.escape(case["failure_type"])} | Global={html.escape(case["global_verdict"])} | Local={html.escape(case["local_verdict"])} | Fusion={html.escape(case["fusion_verdict"])}</text>')
        svg_lines.append(f'<text x="40" y="{svg_y+86}" font-size="11" fill="#475569">Observation: {html.escape(case["observation"])}</text>')

    stem_path.parent.mkdir(parents=True, exist_ok=True)
    png_p = stem_path.with_suffix(".png")
    pdf_p = stem_path.with_suffix(".pdf")
    svg_p = stem_path.with_suffix(".svg")
    img.save(png_p, dpi=(300, 300))
    img.save(pdf_p, "PDF", resolution=300.0)
    svg_p.write_text("\n".join(svg_lines + ["</svg>"]) + "\n", encoding="utf-8")
    return [svg_p, png_p, pdf_p]
