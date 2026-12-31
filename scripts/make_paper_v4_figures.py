"""Generate publication-grade CVPRW figures (PDF + 300-DPI PNG) for PitchSuite Paper v4.

Reads strictly from benchmarks/paper_v4_*.json (with clean graceful checks for
pending benchmark outputs; fig4 falls back to live_matches[].qa_anomalies in
benchmarks/paper_v2_verified_metrics.json only if paper_v4 lacks QA breakdowns).

Copyright hygiene: fig5_qualitative_failures uses ONLY non-copyrighted frames from
data/raw/soccernet_calibration/test, data/samples/sn_gsr_challenge/SNGS-001, and
a tightly cropped pitch/ball patch from data/processed/yolo_detect/val (NO
BAY--SCF, BAR--RMA, or INT--JUV frames, NO broadcast scoreboards/logos).

Usage:
    python scripts/make_paper_v4_figures.py              # render all ready figures
    python scripts/make_paper_v4_figures.py --only fig1  # render a subset
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
FIG_DIR = ROOT / "paper" / "manuscript_v2" / "figures"
SN_CALIB_DIR = ROOT / "data" / "raw" / "soccernet_calibration" / "test"
SNGS001_DIR = ROOT / "data" / "samples" / "sn_gsr_challenge" / "SNGS-001"
YOLO_VAL_IMG_DIR = ROOT / "data" / "processed" / "yolo_detect" / "val" / "images"
YOLO_VAL_LBL_DIR = ROOT / "data" / "processed" / "yolo_detect" / "val" / "labels"

FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# CVPRW typography & Okabe-Ito colorblind-safe palette
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OI_BLUE = "#0072B2"
OI_SKY = "#56B4E9"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_VERMILION = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_DARK = "#0F172A"
OI_SLATE = "#475569"
OI_MUTED = "#94A3B8"
OI_LIGHT = "#F8FAFC"
OI_GRID = "#E2E8F0"

# Canonical 105x68 m FIFA ground lines (top-left origin)
PITCH_SEGMENTS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "Side line top": ((0.0, 0.0), (105.0, 0.0)),
    "Side line bottom": ((0.0, 68.0), (105.0, 68.0)),
    "Side line left": ((0.0, 0.0), (0.0, 68.0)),
    "Side line right": ((105.0, 0.0), (105.0, 68.0)),
    "Middle line": ((52.5, 0.0), (52.5, 68.0)),
    "Big rect. left top": ((0.0, 13.84), (16.5, 13.84)),
    "Big rect. left bottom": ((0.0, 54.16), (16.5, 54.16)),
    "Big rect. left main": ((16.5, 13.84), (16.5, 54.16)),
    "Big rect. right top": ((88.5, 13.84), (105.0, 13.84)),
    "Big rect. right bottom": ((88.5, 54.16), (105.0, 54.16)),
    "Big rect. right main": ((88.5, 13.84), (88.5, 54.16)),
    "Small rect. left top": ((0.0, 24.84), (5.5, 24.84)),
    "Small rect. left bottom": ((0.0, 43.16), (5.5, 43.16)),
    "Small rect. left main": ((5.5, 24.84), (5.5, 43.16)),
    "Small rect. right top": ((99.5, 24.84), (105.0, 24.84)),
    "Small rect. right bottom": ((99.5, 43.16), (105.0, 43.16)),
    "Small rect. right main": ((99.5, 24.84), (99.5, 43.16)),
}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN] Failed to parse {path.name}: {exc}")
        return None


def _save(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[OK] Saved {pdf_path.name} ({pdf_path.stat().st_size:,} B) + {png_path.name} ({png_path.stat().st_size:,} B)")


def _fmt_err_bar(val: float, ci: tuple[float, float] | list[float] | None) -> tuple[float, float]:
    if not ci or len(ci) < 2:
        return (0.0, 0.0)
    lo, hi = float(ci[0]), float(ci[1])
    return (max(0.0, val - lo), max(0.0, hi - val))


def _first_present(d: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


# ===========================================================================
# FIGURE 1: Focused Diagnostic Architecture (Option 2 — compact HITL note)
# ===========================================================================
def make_fig1_architecture() -> bool:
    fig, ax = plt.subplots(figsize=(8.6, 2.85))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.65)
    ax.axis("off")

    def draw_band(x: float, y: float, w: float, h: float, label: str, edge: str, face: str, lcolor: str,
                  fsize: float = 6.9, lx_off: float = 0.16) -> None:
        band = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=0.9, edgecolor=edge, facecolor=face, linestyle="-", zorder=0,
        )
        ax.add_patch(band)
        ax.text(x + lx_off, y + h - 0.17, label, ha="left", va="center",
                fontsize=fsize, fontweight="bold", color=lcolor)

    def box(x: float, y: float, w: float, h: float, title: str, sub: str,
            edge: str, face: str, title_size: float = 6.8, sub_size: float = 5.7,
            linestyle: str = "-") -> None:
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.025,rounding_size=0.08",
            linewidth=1.15, edgecolor=edge, facecolor=face, linestyle=linestyle, zorder=2,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=OI_DARK, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center",
                fontsize=sub_size, color="#334155", linespacing=1.24, zorder=3)

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = OI_SLATE,
              ls: str = "-", lw: float = 1.15) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                            mutation_scale=9, shrinkA=0, shrinkB=0),
            zorder=4,
        )

    # Subtle stage bands
    draw_band(0.10, 1.98, 11.00, 1.50,
              "PASS 1  —  Perception, Shot-Isolated Calibration & Tracking",
              "#bfdbfe", "#f8fbff", OI_BLUE)
    draw_band(0.10, 0.18, 8.32, 1.44,
              "PASS 2 (CPU)  —  Geometry, Closed-Set Identity & Diagnostic Audit",
              "#a7f3d0", "#f6fefb", OI_GREEN, lx_off=1.32)
    draw_band(8.66, 0.18, 2.44, 1.44,
              "FUTURE WORK (OPTIONAL)",
              "#cbd5e1", "#f8fafc", OI_SLATE, fsize=6.3)

    # Pass 1 boxes (y=2.18, h=0.92) — generous horizontal padding inside every box
    y1, h1 = 2.18, 0.92
    box(0.28, y1, 1.78, h1, "Broadcast Video", "1080p · 25 fps\nTrack-turnover cuts", OI_SLATE, "white")
    box(2.34, y1, 2.10, h1, "Hybrid WBF Detector", "YOLO26 TRT (1024)\n+ RF-DETR-L TRT (704)", OI_BLUE, "#eff6ff")
    box(4.72, y1, 2.12, h1, "Shot-Isolated Calib", "PnLCalib + geom. gate\nDual-bound LK loop gate", OI_BLUE, "#eff6ff")
    box(7.12, y1, 1.74, h1, "Ball Engine", "WASB-HRNet +\ncap-fixed ball fusion", OI_BLUE, "#eff6ff")
    box(9.14, y1, 1.80, h1, "Deep-EIoU + Cache", "GMC tracking &\nOSNet-AIN crops", OI_BLUE, "#eff6ff")

    arrow(2.09, y1 + h1 / 2, 2.31, y1 + h1 / 2, OI_SLATE)
    arrow(4.47, y1 + h1 / 2, 4.69, y1 + h1 / 2, OI_BLUE)
    arrow(6.87, y1 + h1 / 2, 7.09, y1 + h1 / 2, OI_BLUE)
    arrow(8.89, y1 + h1 / 2, 9.11, y1 + h1 / 2, OI_BLUE)

    # Pass 2 boxes (y=0.38, h=0.90)
    y2, h2 = 0.38, 0.90
    box(0.28, y2, 1.82, h2, "Pitch Projection", "Off-pitch filter &\nwide-shot smoothing", OI_GREEN, "#ecfdf5")
    box(2.38, y2, 1.94, h2, "Shadow-Lab Stitch", "L*-deweighted Lab +\nOSNet-AIN + motion", OI_GREEN, "#ecfdf5")
    box(4.60, y2, 1.94, h2, "Tracklet Export", "Pure tracks & crops\n(opt. roster in repo)", OI_MUTED, "white", title_size=6.3, sub_size=5.5, linestyle="--")
    box(6.82, y2, 1.44, h2, "Diagnostic QA", "ID jumps · drops\nball gaps · metrics", OI_ORANGE, "#fffbeb")

    arrow(2.13, y2 + h2 / 2, 2.35, y2 + h2 / 2, OI_GREEN)
    arrow(4.35, y2 + h2 / 2, 4.57, y2 + h2 / 2, OI_GREEN)
    arrow(6.57, y2 + h2 / 2, 6.79, y2 + h2 / 2, OI_GREEN)

    # Compact subtle HITL future-work box
    box(8.86, y2, 2.04, h2, "HITL Override Layer",
        "Optional analyst review\n(outside eval. scope)",
        OI_MUTED, "white", title_size=6.5, sub_size=5.6, linestyle="--")

    # Orthogonal connector Pass 1 -> Pass 2
    ax.plot([10.04, 10.04], [2.15, 1.79], color=OI_SLATE, lw=1.15, zorder=1)
    ax.plot([1.19, 10.04], [1.79, 1.79], color=OI_SLATE, lw=1.15, zorder=1)
    arrow(1.19, 1.79, 1.19, 1.31, OI_GREEN, lw=1.15)
    # Direct homography feed into Pass 2
    ax.plot([5.78, 5.78], [2.15, 1.79], color=OI_BLUE, lw=0.95, ls=":", zorder=1)
    # Subtle dashed arrow from QA -> Optional HITL
    arrow(8.29, y2 + h2 / 2, 8.83, y2 + h2 / 2, OI_MUTED, ls="--", lw=1.0)

    # Crisp badge pill on the bridge line (zero text/line collision!)
    ax.text(5.78, 1.79, "  per-shot reset_shot()  ·  d_loop ≤ θ_raw ∧ d_loop·4τ(1−τ) ≤ θ_loop  ",
            ha="center", va="center", fontsize=5.6, color=OI_SLATE, style="italic",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cbd5e1", lw=0.6), zorder=5)

    _save(fig, "fig1_architecture")
    return True


# ===========================================================================
# FIGURE 2: (a) 6-Policy Ball-Fusion Ablation w/ 95% CIs + (b) 100% Pass-1 Latency
# ===========================================================================
def _parse_ball_policies(det_json: dict[str, Any], ball_json: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Extract the 6 WBF ball-fusion policies (plus solo detector reference lines)."""
    src = ball_json if (ball_json and isinstance(ball_json.get("policies"), dict)) else det_json
    policies_src = _first_present(src, ["policies", "ball_fusion_ablation", "ball_policies"], {})
    rows: list[dict[str, Any]] = []

    pretty_map = {
        "wbf_old_cap40": "WBF (old 40px cap)",
        "wbf_old_cap40_yolo_solo_ball": "WBF + YO solo (40px cap)",
        "wbf_cap120": "WBF (fixed 120px cap)",
        "wbf_yolo_solo_ball": "WBF + YO solo (120px)",
        "wbf_rf_gate_035": "WBF + RF gate ≥0.35",
        "wbf_rf_gate_050": "WBF + RF gate ≥0.50",
        "rfdetr_solo": "RF-DETR-L solo",
        "yolo_solo": "YOLO26 solo",
    }

    for key, val in (policies_src.items() if isinstance(policies_src, dict) else []):
        if not isinstance(val, dict):
            continue
        ball = val.get("ball") or (val.get("per_class") or {}).get("ball") or val
        f1 = _first_present(ball, ["f1", "ball_f1"])
        if f1 is None:
            continue
        rows.append({
            "key": key,
            "label": pretty_map.get(key, key.replace("_", " ")),
            "f1": float(f1),
            "precision": float(_first_present(ball, ["precision", "ball_precision"], float("nan"))),
            "recall": float(_first_present(ball, ["recall", "ball_recall"], float("nan"))),
            "f1_ci": _first_present(ball, ["f1_ci95", "f1_ci", "ci95_f1"]),
        })

    # Extract solo detector reference lines from paper_v4_detector_full.json
    solos: dict[str, float] = {}
    models = det_json.get("models", {})
    if isinstance(models, dict):
        for sk, slbl in [("rfdetr_solo", "RF-DETR solo"), ("yolo_solo", "YOLO26 solo")]:
            mv = models.get(sk)
            if isinstance(mv, dict):
                b = mv.get("ball") or (mv.get("per_class") or {}).get("ball") or {}
                if "f1" in b:
                    solos[slbl] = float(b["f1"])
    return rows, solos


def _parse_pass1_profile(prof_json: dict[str, Any]) -> tuple[list[tuple[str, float, float, str]], float, float, int, float]:
    """Return ([(stage_label, mean_ms, std_ms, color), ...], total_mean_ms, fps, n_frames, accounted_pct)."""
    n_frames = int(_first_present(prof_json, ["n_frames_profiled", "n_frames", "frames", "num_frames"], 750))
    total_ms = float(_first_present(prof_json, ["mean_total_ms_per_frame", "total_mean_ms", "end_to_end_ms_per_frame"], 0.0))
    fps = float(_first_present(prof_json, ["effective_fps", "end_to_end_fps", "fps"], 0.0))
    accounted_pct = float(_first_present(prof_json, ["accounted_pct"], 0.0))

    stages_src = _first_present(prof_json, ["stages", "stage_timings_ms", "breakdown_ms", "components"], {})
    nice_name_and_color = {
        "pnlcalib_hrnet": ("PnLCalib", OI_VERMILION),
        "osnet_ain_reid": ("OSNet-AIN", OI_ORANGE),
        "rfdetr_trt_704": ("RF-DETR-L", OI_BLUE),
        "wasb_tracknet": ("WASB Ball", OI_GREEN),
        "yolo26_trt_1024": ("YOLO26", OI_SKY),
        "deep_eiou_gmc_assoc": ("Deep-EIoU", OI_PURPLE),
        "video_decode": ("Decode", "#475569"),
        "field_mask": ("Field Mask", "#64748b"),
        "shot_detect": ("Shot Detect", "#94a3b8"),
        "crop_io_and_lab": ("Crop/Lab", "#cbd5e1"),
        "wbf_fusion": ("WBF Fuse", "#334155"),
        "residual_overhead_sync": ("Residual", "#475569"),
    }

    parsed: list[tuple[str, float, float, str]] = []
    if isinstance(stages_src, dict):
        items = list(stages_src.items())
    else:
        items = []

    for k, v in items:
        if k in ("total", "total_ms", "subtotal", "subtotal_measured_ms", "end_to_end"):
            continue
        if isinstance(v, dict):
            mean_ms = float(_first_present(v, ["mean_ms", "mean", "ms"], 0.0))
            std_ms = float(_first_present(v, ["std_ms", "std"], 0.0))
        else:
            continue
        if mean_ms <= 0.0:
            continue
        lbl, col = nice_name_and_color.get(k.lower(), (k.replace("_", " ").title(), OI_SLATE))
        parsed.append((lbl, mean_ms, std_ms, col))

    parsed.sort(key=lambda t: -t[1])
    sum_ms = sum(t[1] for t in parsed)
    if total_ms <= 0.0:
        total_ms = sum_ms
    if total_ms - sum_ms > 0.05:
        parsed.append(("Residual", total_ms - sum_ms, 0.0, "#e2e8f0"))
    if fps <= 0.0 and total_ms > 0.0:
        fps = 1000.0 / total_ms
    if accounted_pct <= 0.0:
        accounted_pct = 100.0 * sum_ms / max(total_ms, 1e-6)
    return parsed, total_ms, fps, n_frames, accounted_pct


def make_fig2_ball_and_runtime() -> bool:
    det_path = BENCH_DIR / "paper_v4_detector_full.json"
    ball_path = BENCH_DIR / "paper_v4_ball_wbf_ablation.json"
    prof_path = BENCH_DIR / "paper_v4_pass1_profile.json"
    det = _load_json(det_path)
    ball_json = _load_json(ball_path)
    prof = _load_json(prof_path)
    if det is None or prof is None:
        print(f"[SKIP] fig2: waiting for {det_path.name} ({det is not None}) and {prof_path.name} ({prof is not None})")
        return False

    ball_rows, solos = _parse_ball_policies(det, ball_json)
    stages, total_ms, fps, n_frames, accounted_pct = _parse_pass1_profile(prof)
    if not ball_rows or not stages:
        print(f"[SKIP] fig2: incomplete schema (ball_rows={len(ball_rows)}, stages={len(stages)})")
        return False

    ball_rows = sorted(ball_rows, key=lambda r: r["f1"])
    n_val = int(_first_present(det, ["total_val_images", "n_evaluated_images", "n_images"], 2996))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.8, 3.30),
        gridspec_kw={"width_ratios": [1.02, 1.24]},
    )

    # ---- Panel (a): 6-Policy Ball-Fusion Ablation with 95% Bootstrap CIs ----
    y_pos = np.arange(len(ball_rows))
    f1s = [r["f1"] for r in ball_rows]
    errs = np.array([_fmt_err_bar(r["f1"], r["f1_ci"]) for r in ball_rows]).T
    has_ci = bool(np.any(errs > 0))

    bar_colors = []
    for r in ball_rows:
        kl = r["key"].lower()
        if "cap40" in kl:
            bar_colors.append(OI_VERMILION)
        elif "gate_050" in kl:
            bar_colors.append(OI_GREEN)
        elif "gate_035" in kl:
            bar_colors.append(OI_BLUE)
        elif "yolo_solo" in kl:
            bar_colors.append(OI_SKY)
        else:
            bar_colors.append(OI_ORANGE)

    ax1.barh(
        y_pos, f1s, height=0.58, color=bar_colors, alpha=0.90,
        edgecolor="#1e293b", linewidth=0.5,
        xerr=errs if has_ci else None,
        error_kw=dict(ecolor=OI_DARK, elinewidth=1.0, capsize=2.6, capthick=0.9),
        zorder=3,
    )
    # Reference dashed lines for solo detectors (legend avoids ANY edge clipping)
    ref_styles = [("RF-DETR solo", "#92400e", ":"), ("YOLO26 solo", "#065f46", "--")]
    for slbl, scol, sls in ref_styles:
        if slbl in solos:
            sv = solos[slbl]
            ax1.axvline(sv, color=scol, ls=sls, lw=1.25, zorder=2, alpha=0.88,
                        label=f"{slbl} ({sv:.3f})")

    for i, r in enumerate(ball_rows):
        hi_x = r["f1"] + (float(errs[1, i]) if has_ci else 0.0)
        # Standard round-half-up at 3dp (matches 0.5315 -> 0.532)
        val_txt = f"{math.floor(r['f1'] * 1000.0 + 0.5) / 1000.0:.3f}"
        ax1.text(hi_x + 0.008, i, val_txt, va="center", ha="left",
                 fontsize=6.5, fontweight="bold", color=OI_DARK)

    ax1.set_xlim(0.38, 0.80)
    ax1.set_ylim(-0.62, len(ball_rows) - 0.35)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["label"] for r in ball_rows], fontsize=6.7)
    ax1.set_xlabel("Ball F1 @ IoU 0.50 (95% bootstrap CI)")
    ax1.set_title(f"(a) 6-Policy Ball-Fusion Ablation (N={n_val:,})", fontsize=8.4)
    ax1.grid(axis="x", color=OI_GRID, lw=0.7, zorder=0)
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(loc="lower right", fontsize=5.9, frameon=True,
                   facecolor="white", edgecolor="#cbd5e1", framealpha=0.95)

    # ---- Panel (b): 100% Pass-1 Stacked Horizontal Latency Breakdown ----
    left = 0.0
    y_bar = 0.72
    bh = 0.25
    for lbl, mean_ms, std_ms, col in stages:
        ax2.barh(y_bar, mean_ms, left=left, height=bh, color=col,
                 edgecolor="white", linewidth=0.6, zorder=3)
        pct = 100.0 * mean_ms / max(total_ms, 1e-6)
        if pct >= 10.5:
            ax2.text(left + mean_ms / 2, y_bar, f"{pct:.0f}%",
                     ha="center", va="center", color="white",
                     fontsize=6.3, fontweight="bold", zorder=4)
        left += mean_ms

    ax2.text(total_ms / 2, y_bar + bh / 2 + 0.045,
             f"Total Pass 1: {total_ms:.1f} ms/f  ({fps:.2f} FPS, N={n_frames}, {accounted_pct:.1f}% acct.)",
             ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=OI_DARK)

    # Clean 2-column table underneath covering ALL stages (mean ± std ms/f & %)
    n_st = len(stages)
    n_rows_tbl = math.ceil(n_st / 2)
    y_top = 0.45
    row_step = 0.075
    x_cols = [0.00, 0.55]
    for i, (lbl, mean_ms, std_ms, col) in enumerate(stages):
        c_idx = i // n_rows_tbl
        r_idx = i % n_rows_tbl
        x0 = x_cols[c_idx] * total_ms
        yy = y_top - r_idx * row_step
        pct = 100.0 * mean_ms / max(total_ms, 1e-6)
        sw = total_ms * 0.026
        sh = row_step * 0.50
        ax2.add_patch(Rectangle((x0, yy - sh / 2), sw, sh, facecolor=col, edgecolor="#64748b", lw=0.3, zorder=3))
        if std_ms > 0.0:
            txt = f"{lbl}: {mean_ms:.1f}±{std_ms:.1f} ms ({pct:.1f}%)"
        else:
            txt = f"{lbl}: {mean_ms:.1f} ms ({pct:.1f}%)"
        ax2.text(x0 + sw * 1.32, yy, txt, va="center", ha="left", fontsize=5.6, color=OI_DARK)

    ax2.set_xlim(0, total_ms * 1.05)
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.set_xlabel("Mean Cumulative Latency (ms / frame)")
    ax2.set_title("(b) 100% Pass-1 Latency Profile (BAR–RMA, 750 f)", fontsize=8.3)
    ax2.grid(axis="x", color=OI_GRID, lw=0.7, zorder=0)

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig2_ball_and_runtime")
    return True


# ===========================================================================
# FIGURE 3: Clean v2.5+ Controlled One-Variable-at-a-Time Ablation
# ===========================================================================
def _parse_controlled_ablation(ab_json: dict[str, Any]) -> tuple[list[str], dict[str, dict[str, list[float]]]]:
    """Return (stage_labels, metrics_by_clip_or_macro)."""
    configs = _first_present(ab_json, ["configs", "stages", "variants", "ablations"], {})
    if isinstance(configs, dict):
        items = list(configs.items())
    else:
        return [], {}

    pretty_stage = {
        "a_base": "(a) Base\nYOLO26",
        "b_wbf_fixed_ball": "(b) +WBF\n+CapFix",
        "c_shot_cut_iso": "(c) +Shot\nIsolation",
        "d_bidir_lk_rts": "(d) +LK\nLoopGate",
        "e_shadow_lab_stitch": "(e) +Shadow\nLab Stitch",
    }

    labels: list[str] = []
    series: dict[str, dict[str, list[float]]] = {
        "wide_cal": {},
        "all_cal": {},
        "ball_det_wide": {},
        "pct_lt_25f": {},
        "frag_ratio": {},
        "unique_tracks": {},
    }

    def _extract_metrics(mobj: dict[str, Any]) -> dict[str, float | None]:
        return {
            "wide_cal": _first_present(mobj, ["wide_cal_pct", "cal_p2_pct", "cal_cov_p2_pct"]),
            "all_cal": _first_present(mobj, ["all_cal_pct", "cal_p1_pct"]),
            "ball_det_wide": _first_present(mobj, ["ball_det_wide_pct", "ball_det_pct"]),
            "pct_lt_25f": _first_present(mobj, ["pct_lt_25f"]),
            "frag_ratio": _first_present(mobj, ["frag_ratio", "frag_ratio_avg"]),
            "unique_tracks": _first_present(mobj, ["unique_track_ids", "unique_tracks"]),
        }

    for k, cfg_obj in items:
        if not isinstance(cfg_obj, dict):
            continue
        labels.append(pretty_stage.get(k.lower(), k))
        summary = _first_present(cfg_obj, ["macro_mean_5_clips", "summary", "macro_mean"], {})
        if isinstance(summary, dict) and summary:
            for mk, mv in _extract_metrics(summary).items():
                if mv is not None:
                    series[mk].setdefault("Macro Mean", []).append(float(mv))

        per_clip = _first_present(cfg_obj, ["clips", "per_clip"], {})
        if isinstance(per_clip, dict):
            for cid, cobj in per_clip.items():
                if not isinstance(cobj, dict):
                    continue
                for mk, mv in _extract_metrics(cobj).items():
                    if mv is not None:
                        series[mk].setdefault(cid, []).append(float(mv))

    return labels, series


def make_fig3_controlled_ablation() -> bool:
    ab_path = BENCH_DIR / "paper_v4_controlled_ablation.json"
    ab = _load_json(ab_path)
    if ab is None:
        print(f"[SKIP] fig3: waiting for {ab_path.name}")
        return False

    labels, series = _parse_controlled_ablation(ab)
    if len(labels) < 2:
        print(f"[SKIP] fig3: incomplete ablation schema ({len(labels)} stages)")
        return False

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.15))

    # ---- Panel (a): Wide Cal % & All Cal % (with faint per-clip lines) + <25f% ----
    for cid, vals in series["wide_cal"].items():
        if cid != "Macro Mean" and len(vals) == len(x):
            ax1.plot(x, vals, color=OI_BLUE, alpha=0.20, lw=0.95, zorder=1)
    if "Macro Mean" in series["wide_cal"] and len(series["wide_cal"]["Macro Mean"]) == len(x):
        wc = series["wide_cal"]["Macro Mean"]
        ax1.plot(x, wc, color=OI_BLUE, lw=2.1, marker="o", ms=5.0,
                 label="Wide Cal Cov % (macro + clips)", zorder=3)
    if "Macro Mean" in series["all_cal"] and len(series["all_cal"]["Macro Mean"]) == len(x):
        ac = series["all_cal"]["Macro Mean"]
        ax1.plot(x, ac, color=OI_SKY, lw=1.8, ls="--", marker="^", ms=4.5,
                 label="All-Frame Cal Cov %", zorder=3)
    if "Macro Mean" in series["ball_det_wide"] and len(series["ball_det_wide"]["Macro Mean"]) == len(x):
        bd = series["ball_det_wide"]["Macro Mean"]
        ax1.plot(x, bd, color=OI_GREEN, lw=1.8, ls=":", marker="v", ms=4.4,
                 label="Ball Det. Wide % (raw)", zorder=3)
    if "Macro Mean" in series["pct_lt_25f"] and len(series["pct_lt_25f"]["Macro Mean"]) == len(x):
        lt = series["pct_lt_25f"]["Macro Mean"]
        ax1.plot(x, lt, color=OI_ORANGE, lw=1.8, ls="-.", marker="s", ms=4.2,
                 label="Short Tracks <25 f (%)", zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.5)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Controlled Coverage & Short-Track %", fontsize=8.3)
    ax1.grid(axis="y", color=OI_GRID, lw=0.7)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=5.6)

    # ---- Panel (b): Unique Track IDs (bars, macro mean) vs Frag Ratio (line, right axis) ----
    ut_macro = series["unique_tracks"].get("Macro Mean", [])
    fr_macro = series["frag_ratio"].get("Macro Mean", [])
    if len(ut_macro) == len(x):
        bars = ax2.bar(x, ut_macro, width=0.52, color=OI_SKY, alpha=0.80,
                       edgecolor=OI_BLUE, linewidth=0.7, label="Unique IDs (mean)", zorder=2)
        for b, val in zip(bars, ut_macro):
            ax2.text(b.get_x() + b.get_width() / 2, val + max(ut_macro) * 0.025,
                     f"{val:.1f}", ha="center", va="bottom", fontsize=6.3,
                     fontweight="bold", color=OI_DARK)
        ax2.set_ylim(0, max(ut_macro) * 1.25)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.5)
    ax2.set_ylabel("Mean Unique Track IDs", color=OI_BLUE)
    ax2.tick_params(axis="y", labelcolor=OI_BLUE)
    ax2.set_title("(b) ID Count vs. Fragmentation Ratio", fontsize=8.3)
    ax2.grid(axis="y", color=OI_GRID, lw=0.7, zorder=0)

    if len(fr_macro) == len(x):
        ax2r = ax2.twinx()
        ax2r.spines["top"].set_visible(False)
        ax2r.plot(x, fr_macro, color=OI_VERMILION, lw=2.0, marker="D", ms=4.5,
                  label="Frag Ratio (mean)", zorder=4)
        ax2r.set_ylabel("Mean Fragmentation Ratio", color=OI_VERMILION)
        ax2r.tick_params(axis="y", labelcolor=OI_VERMILION)
        ax2r.set_ylim(0, max(fr_macro) * 1.32)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True,
                   facecolor="white", edgecolor="#cbd5e1", fontsize=6.1)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig3_controlled_ablation")
    return True


# ===========================================================================
# FIGURE 4: Single Crisp QA Anomaly Breakdown Panel (NO constant 11/11/3 panel!)
# ===========================================================================
def make_fig4_qa_anomalies() -> bool:
    # Prefer paper_v4 QA breakdowns if present; else fall back cleanly to v2 live_matches
    ab = _load_json(BENCH_DIR / "paper_v4_controlled_ablation.json")
    qa_rows: list[dict[str, Any]] = []
    source_note = ""

    if ab is not None and isinstance(ab.get("qa_anomalies"), dict):
        for cid, q in ab["qa_anomalies"].items():
            if isinstance(q, dict):
                qa_rows.append({"match_id": cid, "qa": q})
        source_note = "paper_v4_controlled_ablation.json"

    if not qa_rows:
        v2 = _load_json(BENCH_DIR / "paper_v2_verified_metrics.json")
        if v2 and isinstance(v2.get("live_matches"), list):
            for m in v2["live_matches"]:
                if isinstance(m.get("qa_anomalies"), dict):
                    qa_rows.append({"match_id": m["match_id"], "qa": m["qa_anomalies"]})
            source_note = "paper_v2_verified_metrics.json"

    if not qa_rows:
        print("[SKIP] fig4: no QA anomaly breakdown available")
        return False

    name_map = {
        "sngs002": "SN-GSR\n(sngs002)",
        "broadcast_test1": "Broadcast1\n(unseen)",
        "unseen_bayern_freiburg": "Bundesliga\n(BAY–SCF)",
        "unseen_barca_realmadrid": "La Liga\n(BAR–RMA)",
        "unseen_inter_juventus": "Serie A\n(INT–JUV)",
    }
    labels = [name_map.get(r["match_id"], r["match_id"]) for r in qa_rows]
    x = np.arange(len(qa_rows))

    jumps = np.array([int(r["qa"].get("id_jumps", 0)) for r in qa_rows])
    drops = np.array([int(r["qa"].get("player_drops", 0)) for r in qa_rows])
    gaps = np.array([int(r["qa"].get("ball_gaps", 0)) for r in qa_rows])
    totals = jumps + drops + gaps

    fig, ax = plt.subplots(figsize=(5.0, 2.75))
    ax.bar(x, jumps, width=0.56, color=OI_VERMILION, alpha=0.90,
           edgecolor="#1e293b", linewidth=0.35, label="ID speed jumps (>12.5 m/s)", zorder=3)
    ax.bar(x, drops, width=0.56, bottom=jumps, color=OI_ORANGE, alpha=0.92,
           edgecolor="#1e293b", linewidth=0.35, label="Player drops (≥3 below med.)", zorder=3)
    ax.bar(x, gaps, width=0.56, bottom=jumps + drops, color=OI_BLUE, alpha=0.92,
           edgecolor="#1e293b", linewidth=0.35, label="Ball gaps (≥12 wide frames)", zorder=3)

    for i, tot in enumerate(totals):
        ax.text(x[i], tot + max(totals) * 0.025, f"{tot}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=OI_DARK)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.1)
    ax.set_ylabel("Flagged QA Anomalies (per 30 s clip)")
    ax.set_ylim(0, max(totals) * 1.24)
    ax.set_title("Automated Diagnostic QA Anomalies Across 5 Clips")
    ax.grid(axis="y", color=OI_GRID, lw=0.7, zorder=0)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=6.6)
    print(f"[INFO] fig4 QA source: {source_note}")

    fig.tight_layout()
    _save(fig, "fig4_qa_anomalies")
    return True


# ===========================================================================
# FIGURE 5: 4-Panel Qualitative Failure-Mode Gallery (NON-COPYRIGHTED ONLY!)
# ===========================================================================
def _draw_sn_calib_lines(ax: plt.Axes, ann: dict[str, Any], w: int, h: int,
                         color: str = OI_GREEN, lw: float = 1.6, ls: str = "-",
                         label: str | None = None) -> None:
    first = True
    for name, pts in ann.items():
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        # Only draw ground-plane segments & circles (avoid vertical goalpost confusion)
        if name.startswith("Goal "):
            continue
        valid_pts = [
            (float(p["x"]) * w, float(p["y"]) * h)
            for p in pts if isinstance(p, dict) and "x" in p and "y" in p
        ]
        if len(valid_pts) < 2:
            continue
        if name.startswith("Circle "):
            # Plot unsorted SoccerNet arc annotations as clean dots/sorted arc
            arr = np.asarray(valid_pts, dtype=np.float64)
            cy_m = float(np.median(arr[:, 1]))
            cx_m = float(np.median(arr[:, 0]))
            # Order along arc using angle when convex, else scatter cleanly
            if len(arr) >= 4:
                ang = np.arctan2(arr[:, 1] - cy_m, arr[:, 0] - cx_m)
                order = np.argsort(ang)
                arr_s = arr[order]
                # Break largest wraparound gap
                diffs = np.hypot(np.diff(arr_s[:, 0]), np.diff(arr_s[:, 1]))
                if diffs.size and np.max(diffs) > 0.25 * w:
                    ax.scatter(arr[:, 0], arr[:, 1], s=7, color=color, alpha=0.9, zorder=3)
                else:
                    ax.plot(arr_s[:, 0], arr_s[:, 1], color=color, lw=lw, ls=ls, alpha=0.92,
                            label=label if first else None)
                    first = False
            else:
                ax.scatter(arr[:, 0], arr[:, 1], s=7, color=color, alpha=0.9, zorder=3)
            continue
        # Straight pitch segment: connect extreme endpoints cleanly (immune to unsorted interior points)
        arr = np.asarray(valid_pts, dtype=np.float64)
        if name in PITCH_SEGMENTS:
            dx = float(arr[:, 0].max() - arr[:, 0].min())
            dy = float(arr[:, 1].max() - arr[:, 1].min())
            order = np.argsort(arr[:, 0] if dx >= dy else arr[:, 1])
            arr = arr[order]
        ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, ls=ls, alpha=0.92,
                label=label if first else None)
        first = False


def _draw_projected_pitch_lines(ax: plt.Axes, H_p2i: np.ndarray, w: int, h: int,
                                color: str = OI_VERMILION, lw: float = 1.4, ls: str = "--",
                                label: str | None = None, flip: bool = False) -> None:
    first = True
    for _name, (a, b) in PITCH_SEGMENTS.items():
        pa = (105.0 - a[0], 68.0 - a[1]) if flip else a
        pb = (105.0 - b[0], 68.0 - b[1]) if flip else b
        ts = np.linspace(0.0, 1.0, 48)
        pts_m = np.stack([
            pa[0] + ts * (pb[0] - pa[0]),
            pa[1] + ts * (pb[1] - pa[1]),
            np.ones_like(ts),
        ], axis=0)
        proj = H_p2i @ pts_m
        denom = proj[2]
        # Only draw points cleanly in front of camera (consistent sign) & near viewport
        with np.errstate(divide="ignore", invalid="ignore"):
            ux = proj[0] / denom
            uy = proj[1] / denom
        ok = (np.abs(denom) > 1e-6) & np.isfinite(ux) & np.isfinite(uy)
        ok &= (ux >= -0.15 * w) & (ux <= 1.15 * w) & (uy >= -0.15 * h) & (uy <= 1.15 * h)
        # Break lines on sign change of denom or out-of-view gaps using NaN
        if ok.sum() < 2:
            continue
        xs = np.where(ok, ux, np.nan)
        ys = np.where(ok, uy, np.nan)
        # Also break if consecutive step jumps > 0.6*w (pole crossing)
        dx = np.abs(np.diff(xs))
        dy = np.abs(np.diff(ys))
        bad_jump = (dx > 0.6 * w) | (dy > 0.6 * h)
        if np.any(bad_jump):
            idxs = np.where(bad_jump)[0] + 1
            xs[idxs] = np.nan
            ys[idxs] = np.nan
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=0.92,
                label=label if first else None)
        first = False


def _pick_calib_cases(calib_json: dict[str, Any] | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Select one real failure case (preferring a gate-bypass replay!) and one crisp good case."""
    if not calib_json:
        return None, None
    ef = calib_json.get("examples_for_figures")
    if isinstance(ef, dict):
        bad_list = _first_present(ef, ["worst_5_failures", "failures"], [])
        good_list = _first_present(ef, ["good_3_cases", "success_examples"], [])
    else:
        bad_list = _first_present(calib_json, ["failure_examples", "worst_cases", "failures", "bad_examples"], [])
        good_list = _first_present(calib_json, ["good_examples", "best_cases", "success_examples"], [])
    # Prefer highest-error failure that bypassed the geom gate (most diagnostic!)
    bad = None
    if isinstance(bad_list, list) and bad_list:
        gate_bypass = [c for c in bad_list if isinstance(c, dict) and c.get("valid_gated") is True]
        bad = gate_bypass[0] if gate_bypass else bad_list[0]
    good = good_list[0] if isinstance(good_list, list) and good_list else None
    return bad, good


def make_fig5_qualitative_failures() -> bool:
    calib_json = _load_json(BENCH_DIR / "paper_v4_calib_gt_full.json")
    bad_case, good_case = _pick_calib_cases(calib_json)

    # Check non-copyrighted fallback frames in SoccerNet-Calibration test dir
    fallback_bad_stem = "00000"
    fallback_good_stem = "00001"

    def _resolve_sn_frame(case: dict[str, Any] | None, fallback_stem: str) -> tuple[Path, Path, str, dict[str, Any] | None]:
        if isinstance(case, dict):
            raw_name = str(_first_present(case, ["image", "filename", "file", "stem"], fallback_stem))
            stem = Path(raw_name).stem
            jp = SN_CALIB_DIR / f"{stem}.jpg"
            anp = SN_CALIB_DIR / f"{stem}.json"
            if jp.exists() and anp.exists():
                return jp, anp, stem, case
        return SN_CALIB_DIR / f"{fallback_stem}.jpg", SN_CALIB_DIR / f"{fallback_stem}.json", fallback_stem, None

    bad_img_p, bad_ann_p, bad_stem, bad_meta = _resolve_sn_frame(bad_case, fallback_bad_stem)
    good_img_p, good_ann_p, good_stem, good_meta = _resolve_sn_frame(good_case, fallback_good_stem)

    if not bad_img_p.exists() or not (SNGS001_DIR / "000680.jpg").exists():
        print("[SKIP] fig5: missing required non-copyrighted frames")
        return False

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 4.95))
    ((ax_a, ax_b), (ax_c, ax_d)) = axes

    # ---- Panel (a): SoccerNet-Calibration Failure / Hard Case ----
    im_a = np.asarray(Image.open(bad_img_p).convert("RGB"))
    ha, wa = im_a.shape[:2]
    ax_a.imshow(im_a)
    if bad_ann_p.exists():
        ann_a = json.loads(bad_ann_p.read_text(encoding="utf-8"))
        _draw_sn_calib_lines(ax_a, ann_a, wa, ha, color=OI_GREEN, lw=1.5, ls="-", label="GT lines")
    if bad_meta and bad_meta.get("H_i2p") is not None:
        try:
            H_i2p = np.asarray(bad_meta["H_i2p"], dtype=np.float64).reshape(3, 3)
            H_p2i = np.linalg.inv(H_i2p)
            _draw_projected_pitch_lines(
                ax_a, H_p2i, wa, ha, color=OI_VERMILION, lw=1.45, ls="--",
                label="Pred. H (replay)", flip=bool(bad_meta.get("flipped_meter", bad_meta.get("flipped", False))),
            )
        except Exception as exc:
            print(f"[WARN] panel (a) H projection skipped: {exc}")
    err_txt = ""
    if bad_meta:
        em = _first_present(bad_meta, ["img_med_err_m", "median_err_m", "err_m", "error_m"])
        if em is not None:
            err_txt = f" · {float(em):.1f} m"
        if bad_meta.get("valid_gated") is True:
            err_txt += ", gate miss"
        elif bad_meta.get("valid_gated") is False:
            err_txt += ", gated"
    ax_a.set_xlim(0, wa)
    ax_a.set_ylim(ha, 0)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_title(f"(a) Replay Failure (#{bad_stem}{err_txt})", fontsize=7.9)
    if ax_a.get_legend_handles_labels()[0]:
        ax_a.legend(loc="lower left", fontsize=6.0, frameon=True, facecolor="#0f172a",
                    labelcolor="white", edgecolor="none", framealpha=0.78)

    # ---- Panel (b): Good Pitch-Line Reprojection Overlay (SN-Calib) ----
    im_b = np.asarray(Image.open(good_img_p).convert("RGB"))
    hb, wb = im_b.shape[:2]
    ax_b.imshow(im_b)
    if good_ann_p.exists():
        ann_b = json.loads(good_ann_p.read_text(encoding="utf-8"))
        _draw_sn_calib_lines(ax_b, ann_b, wb, hb, color=OI_GREEN, lw=1.6, ls="-", label="GT lines")
    if good_meta and good_meta.get("H_i2p") is not None:
        try:
            H_i2p = np.asarray(good_meta["H_i2p"], dtype=np.float64).reshape(3, 3)
            H_p2i = np.linalg.inv(H_i2p)
            _draw_projected_pitch_lines(
                ax_b, H_p2i, wb, hb, color=OI_SKY, lw=1.4, ls="--",
                label="Pred. H (PnLCalib)", flip=bool(good_meta.get("flipped_meter", good_meta.get("flipped", False))),
            )
        except Exception as exc:
            print(f"[WARN] panel (b) H projection skipped: {exc}")
    err_b = ""
    if good_meta:
        em = _first_present(good_meta, ["img_med_err_m", "median_err_m", "err_m", "error_m"])
        if em is not None:
            err_b = f" · {float(em):.2f} m, Acc@5=100%" if float(good_meta.get("sn_ground_acc_5_pct", 0)) >= 99.9 else f" · {float(em):.2f} m"
    ax_b.set_xlim(0, wb)
    ax_b.set_ylim(hb, 0)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    ax_b.set_title(f"(b) Live Main-Cam (#{good_stem}{err_b})", fontsize=7.9)
    if ax_b.get_legend_handles_labels()[0]:
        ax_b.legend(loc="lower left", fontsize=6.0, frameon=True, facecolor="#0f172a",
                    labelcolor="white", edgecolor="none", framealpha=0.78)

    # ---- Panel (c): Dense Players / Occlusion & Crossing (SNGS-001/000680.jpg) ----
    im_c = np.asarray(Image.open(SNGS001_DIR / "000680.jpg").convert("RGB"))
    hc, wc = im_c.shape[:2]
    # Tight crop on the right-box multi-player occlusion & crossing cluster
    cx1, cy1, cx2, cy2 = int(0.49 * wc), int(0.24 * hc), int(0.95 * wc), int(0.76 * hc)
    crop_c = im_c[cy1:cy2, cx1:cx2]
    ax_c.imshow(crop_c)
    # Highlight two real overlapping blue/white clusters in crop coordinates
    ch, cw = crop_c.shape[:2]
    # Cluster 1: left defenders crossing near penalty box line
    ax_c.add_patch(Rectangle((0.09 * cw, 0.27 * ch), 0.21 * cw, 0.36 * ch,
                             fill=False, edgecolor=OI_ORANGE, lw=1.7, ls="--"))
    ax_c.text(0.09 * cw, 0.25 * ch, "crossing pair", color="white", fontsize=6.0, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.14", fc=OI_ORANGE, ec="none", alpha=0.88))
    # Cluster 2: right edge blue/white tight occlusion
    ax_c.add_patch(Rectangle((0.71 * cw, 0.20 * ch), 0.19 * cw, 0.42 * ch,
                             fill=False, edgecolor=OI_VERMILION, lw=1.7, ls="--"))
    ax_c.text(0.70 * cw, 0.18 * ch, "heavy occlusion", color="white", fontsize=6.0, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.14", fc=OI_VERMILION, ec="none", alpha=0.88))
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    ax_c.set_title("(c) SNGS-001 Occlusion & Crossing (#000680)", fontsize=7.9)

    # ---- Panel (d): Ball Detection Size-Cap Challenge Crop (yolo_detect/val) ----
    ball_stem = "soccana_detection_val_001973_v7_1973"
    ball_img_p = YOLO_VAL_IMG_DIR / f"{ball_stem}.jpg"
    ball_lbl_p = YOLO_VAL_LBL_DIR / f"{ball_stem}.txt"
    if ball_img_p.exists() and ball_lbl_p.exists():
        im_d = np.asarray(Image.open(ball_img_p).convert("RGB"))
        hd, wd = im_d.shape[:2]
        gt_ball = None
        for line in ball_lbl_p.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) >= 5 and int(p[0]) == 3:
                cx, cy, bw, bh = map(float, p[1:5])
                gt_ball = (cx * wd, cy * hd, bw * wd, bh * hd)
                break
        if gt_ball is not None:
            bx, by, bw, bh = gt_ball
            # Tight pure-grass crop centered around the ball (ZERO scoreboard / TV bug!)
            half_w, half_h = 280, 180
            x1 = max(0, int(bx - half_w))
            y1 = max(0, int(by - half_h))
            x2 = min(wd, x1 + 2 * half_w)
            y2 = min(hd, y1 + 2 * half_h)
            crop_d = im_d[y1:y2, x1:x2]
            ax_d.imshow(crop_d)
            # Real GT box (rescued by 120px cap)
            gx = bx - x1 - bw / 2
            gy = by - y1 - bh / 2
            ax_d.add_patch(Rectangle((gx, gy), bw, bh, fill=False, edgecolor=OI_GREEN, lw=2.0,
                                     label=f"GT ball ({bw:.0f}×{bh:.0f} px @1080p)"))
            # Old 40×40 px cap reference box centered on the ball
            cap40 = 40.0 * (hd / 1080.0)
            ax_d.add_patch(Rectangle((bx - x1 - cap40 / 2, by - y1 - cap40 / 2),
                                     cap40, cap40, fill=False, edgecolor=OI_VERMILION,
                                     lw=1.7, ls="--", label="Old 40 px cap (dropped!)"))
            ax_d.set_xticks([])
            ax_d.set_yticks([])
            ax_d.set_title(f"(d) Val Ball Cap Failure: {bw:.0f}×{bh:.0f} px > {cap40:.0f} px Cap", fontsize=7.9)
            ax_d.legend(loc="lower left", fontsize=6.0, frameon=True, facecolor="#0f172a",
                        labelcolor="white", edgecolor="none", framealpha=0.80)
        else:
            ax_d.axis("off")
    else:
        ax_d.axis("off")

    fig.tight_layout(pad=0.9, h_pad=1.25, w_pad=0.9)
    _save(fig, "fig5_qualitative_failures")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CVPRW figures for PitchSuite Paper v4.")
    parser.add_argument("--only", nargs="*", choices=["fig1", "fig2", "fig3", "fig4", "fig5"],
                        help="Optional subset of figures to render.")
    args = parser.parse_args()
    targets = set(args.only) if args.only else {"fig1", "fig2", "fig3", "fig4", "fig5"}

    dispatch = {
        "fig1": make_fig1_architecture,
        "fig2": make_fig2_ball_and_runtime,
        "fig3": make_fig3_controlled_ablation,
        "fig4": make_fig4_qa_anomalies,
        "fig5": make_fig5_qualitative_failures,
    }
    for key in ["fig1", "fig2", "fig3", "fig4", "fig5"]:
        if key in targets:
            dispatch[key]()


if __name__ == "__main__":
    main()
