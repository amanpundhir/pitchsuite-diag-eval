"""Generate Fig. 6: Proxy Metrics vs. True GS-HOTA@5m on all 58 SN-GSR valid clips.

Reads strictly from benchmarks/paper_v4_soccernet_gsr_full.json.
Outputs paper/manuscript_v2/figures/fig6_sngsr_proxy_vs_hota.{pdf,png}.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "benchmarks" / "paper_v4_soccernet_gsr_full.json"
OUT_DIR = ROOT / "paper" / "manuscript_v2" / "figures"

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
GRAY = "#7A7A7A"
ORANGE = "#E69F00"
DARK = "#222222"


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    clips = d["per_clip"]
    corr_gs = d["proxy_vs_gshota_correlations"]["GS_HOTA_5m"]
    corr_idf = d["proxy_vs_gshota_correlations"]["IDF1"]

    gs = np.array([c["GS_HOTA_5m"] for c in clips], dtype=float)
    wide_cal = np.array([c["wide_cal_pct"] for c in clips], dtype=float)
    frag_r = np.array([c["frag_ratio_avg"] for c in clips], dtype=float)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.35), gridspec_kw={"width_ratios": [1.0, 1.0, 1.38]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.19, wspace=0.45)

    # Panel (a): Coverage proxy fails (Wide Cal % vs GS-HOTA@5m)
    ax = axes[0]
    ax.scatter(wide_cal, gs, s=26, color=VERMILION, alpha=0.82, edgecolors="white", linewidths=0.45)
    r_wc = corr_gs["wide_cal_pct"]["pearson_r"]
    p_wc = corr_gs["wide_cal_pct"]["pearson_p"]
    ax.set_title("(a) Coverage Proxy Fails", loc="left", pad=8)
    ax.set_xlabel("Wide Calibration Coverage (%)")
    ax.set_ylabel("True GS-HOTA@5m")
    ax.set_xlim(97.4, 100.3)
    ax.set_ylim(0.16, 0.68)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.04, 0.94,
        f"r = {r_wc:+.3f}, p = {p_wc:.2f} (n.s.)\n57/58 clips at 100% cov.",
        transform=ax.transAxes, va="top", fontsize=7.6, color=DARK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF4EE", ec=VERMILION, lw=0.6),
    )

    # Panel (b): Fragmentation proxy tracks true GS-HOTA@5m
    ax = axes[1]
    ax.scatter(frag_r, gs, s=26, color=BLUE, alpha=0.82, edgecolors="white", linewidths=0.45)
    m, b = np.polyfit(frag_r, gs, 1)
    xs = np.linspace(frag_r.min(), frag_r.max(), 80)
    ax.plot(xs, m * xs + b, color=DARK, linewidth=1.3, linestyle="-", alpha=0.85)
    r_fr = corr_gs["frag_ratio_avg"]["pearson_r"]
    ax.set_title("(b) Fragmentation Proxy Works", loc="left", pad=8)
    ax.set_xlabel("Avg. Track Fragmentation Ratio")
    ax.set_ylabel("True GS-HOTA@5m")
    ax.set_ylim(0.16, 0.68)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(
        0.96, 0.94,
        f"r = {r_fr:+.3f}, p < 1e-4\nstrong negative signal",
        transform=ax.transAxes, va="top", ha="right", fontsize=7.6, color=DARK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FC", ec=BLUE, lw=0.6),
    )

    # Panel (c): Pearson r across all proxies vs GS-HOTA@5m & IDF1
    ax = axes[2]
    items = [
        ("Track Len. (med.)", "track_len_med"),
        ("Ball Det. (raw)", "ball_det_pct"),
        ("Wide Cal. Cov.", "wide_cal_pct"),
        ("Pass-1 Jump p95", "h_jump_p95_m"),
        ("Short Tracks <25f", "pct_lt_25f"),
        ("Ball Traj. Cov.", "ball_traj_cov_pct"),
        ("Pass-2 Jump p95", "h_jump_p95_p2_m"),
        ("Unique Track IDs", "unique_tracks"),
        ("Frag. Ratio", "frag_ratio_avg"),
    ]
    labels = [x[0] for x in items]
    vals_gs = [corr_gs[x[1]]["pearson_r"] for x in items]
    p_gs = [corr_gs[x[1]]["pearson_p"] for x in items]
    vals_idf = [corr_idf[x[1]]["pearson_r"] for x in items]

    y = np.arange(len(items))[::-1]
    h = 0.36
    bar_colors = [BLUE if p < 0.05 else "#BBBBBB" for p in p_gs]
    ax.barh(y + h / 2, vals_gs, height=h, color=bar_colors, edgecolor="none", label="vs. GS-HOTA@5m (blue: p<0.05)")
    ax.barh(y - h / 2, vals_idf, height=h, color=ORANGE, alpha=0.80, edgecolor="none", label="vs. IDF1")
    ax.axvline(0.0, color=DARK, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlim(-0.88, 0.72)
    ax.set_xlabel("Pearson Correlation r (N = 58 SN-GSR clips)")
    ax.set_title("(c) Proxy Correlations with GS-HOTA and IDF1", loc="left", pad=8)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    fig.suptitle(
        "Empirical Validation of the Proxy-Metric Trap on Official SoccerNet-GSR (N = 58 Validation Sequences, 43,500 Frames)",
        fontsize=9.6, fontweight="bold", y=0.96, color=DARK,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / "fig6_sngsr_proxy_vs_hota.pdf"
    png_p = OUT_DIR / "fig6_sngsr_proxy_vs_hota.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {pdf_p} ({pdf_p.stat().st_size} B) and {png_p} ({png_p.stat().st_size} B)")


if __name__ == "__main__":
    main()
