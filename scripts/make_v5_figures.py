"""Generate Paper v5 figures from saved JSON artifacts.

Outputs:
  1. paper/manuscript_v2/figures/fig7_calib_risk_coverage.{pdf,png}
     - (a) Calibration Risk-Coverage curve (pooled mean error vs CR %)
     - (b) Conditional Acc@5 / micro JaC@5 vs unconditional CR x Acc@5
     - (c) Rejection-reason breakdown for the 124 gate-rejected frames
  2. paper/manuscript_v2/figures/fig8_osnet_paired_n14.{pdf,png}
     - Per-sequence paired C0 -> B-OSNet deltas across all 14 strictly held-out SN-GSR clips
       (IDF1: 14/14 wins, GS-HOTA@5m: 12/14 wins, GS-AssA: 12/14 wins, GS-DetA: 0.0000 invariant)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT_DIR = ROOT / "paper" / "manuscript_v2" / "figures"

BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
GRAY = "#7A7A7A"
DARK = "#222222"


def setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig7_calib_rc() -> None:
    d = json.loads((BENCH / "paper_v5_calib_risk_coverage.json").read_text(encoding="utf-8"))
    raw = d["raw_all"]
    gat = d["gated_matched"]
    rej = d["rejected_only"]
    ckp = d["risk_coverage_raw_kp"]
    ccond = d["risk_coverage_gated_cond"]
    cfov = d["risk_coverage_gated_fov"]
    reasons = d["rejected_by_reason"]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.4), gridspec_kw={"width_ratios": [1.08, 1.08, 1.15]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.20, wspace=0.41)

    # (a) Mean error (risk) vs Coverage (%)
    ax = axes[0]
    ax.plot([x["cr_pct"] for x in ckp], [x["pooled_mean_err_m"] for x in ckp],
            "-o", ms=3.8, lw=1.35, color=VERMILION, alpha=0.85, label="Raw PnLCalib (kp sweep)")
    ax.plot([x["cr_pct"] for x in ccond], [x["pooled_mean_err_m"] for x in ccond],
            "-s", ms=3.8, lw=1.35, color=BLUE, label="Gated (cond. SVD sweep)")
    ax.plot([x["cr_pct"] for x in cfov], [x["pooled_mean_err_m"] for x in cfov],
            "--^", ms=3.6, lw=1.2, color=GREEN, alpha=0.9, label="Gated (FOV area sweep)")
    ax.scatter([raw["cr_pct"]], [raw["pooled_mean_err_m"]], s=75, color=VERMILION, edgecolors="black", zorder=6)
    ax.scatter([gat["cr_pct"]], [gat["pooled_mean_err_m"]], s=75, color=BLUE, edgecolors="black", zorder=6)
    ax.annotate(f"Raw\n{raw['pooled_mean_err_m']:.2f} m", (raw["cr_pct"], raw["pooled_mean_err_m"]),
                xytext=(-62, -6), textcoords="offset points", fontsize=6.8, color=DARK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=VERMILION, lw=0.5, alpha=0.92),
                arrowprops=dict(arrowstyle="->", lw=0.6, color=DARK))
    ax.annotate(f"Gate\n{gat['pooled_mean_err_m']:.2f} m", (gat["cr_pct"], gat["pooled_mean_err_m"]),
                xytext=(-52, 16), textcoords="offset points", fontsize=6.8, color=DARK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=BLUE, lw=0.5, alpha=0.92),
                arrowprops=dict(arrowstyle="->", lw=0.6, color=DARK))
    ax.set_yscale("log")
    ax.set_xlabel("Coverage / Completion Rate (%)")
    ax.set_ylabel("Pooled Mean Line Error (m, log)")
    ax.set_title("(a) Risk–Coverage Trade-off", loc="left", pad=7)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=6.2, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # (b) Conditional Acc@5 & micro JaC@5 vs Unconditional CR x Acc@5
    ax = axes[1]
    ax.plot([x["cr_pct"] for x in ckp], [x["sn_g_acc_5_pct"] for x in ckp],
            "-o", ms=3.5, lw=1.25, color=VERMILION, alpha=0.85, label="Cond. Acc@5 (raw kp)")
    ax.plot([x["cr_pct"] for x in ccond], [x["sn_g_acc_5_pct"] for x in ccond],
            "-s", ms=3.5, lw=1.25, color=BLUE, label="Cond. Acc@5 (gated cond)")
    ax.plot([x["cr_pct"] for x in ckp], [x["uncond_cr_x_acc5_pct"] for x in ckp],
            ":o", ms=3.2, lw=1.15, color=ORANGE, label="Uncond. CR×Acc@5 (raw)")
    ax.plot([x["cr_pct"] for x in ccond], [x["uncond_cr_x_acc5_pct"] for x in ccond],
            ":s", ms=3.2, lw=1.15, color=GREEN, label="Uncond. CR×Acc@5 (gated)")
    ax.scatter([raw["cr_pct"]], [raw["uncond_cr_x_acc5_pct"]], s=55, color=ORANGE, edgecolors="black", zorder=6)
    ax.scatter([gat["cr_pct"]], [gat["uncond_cr_x_acc5_pct"]], s=55, color=GREEN, edgecolors="black", zorder=6)
    ax.set_xlabel("Coverage / Completion Rate (%)")
    ax.set_ylabel("Official 5 px Metric (%)")
    ax.set_title("(b) Conditional vs. Unconditional", loc="left", pad=7)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.57), fontsize=6.1, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    # (c) Breakdown of the gate-rejected frames (n = rej["n"])
    ax = axes[2]
    nice = {
        "invalid_matrix": "norm. |det(H)| < 1e-12",
        "horizon_proj": "Horizon proj.",
        "horizon_w_ratio": "Horizon w ratio",
        "grid_out_of_bounds": "Grid OOB",
        "axis_inversion_or_collapse": "Axis invert/collapse",
        "anchor_out_of_bounds": "Anchor OOB",
        "scale_dx_bounds": "Scale dx bounds",
        "scale_dy_bounds": "Scale dy bounds",
        "det_j_nonpositive": "det(J) <= 0",
        "cond_svd_gt_16": "SVD cond > 16",
        "fov_lt_80": "FOV < 80 m²",
        "center_env_out_of_bounds": "Center OOB",
    }
    items = sorted(reasons.items(), key=lambda kv: kv[1]["count"], reverse=True)[:7]
    labels = [nice.get(k, k) for k, _ in items][::-1]
    counts = [v["count"] for _, v in items][::-1]
    replays = [v["n_replay"] for _, v in items][::-1]
    y = np.arange(len(labels))
    ax.barh(y, counts, height=0.58, color=BLUE, alpha=0.82, label="Total rejected")
    ax.barh(y, replays, height=0.58, color=VERMILION, alpha=0.85, label="Replay subset")
    for yi, c, (_, rv) in zip(y, counts, items[::-1]):
        ax.text(c + 0.8, yi, f"{c} (med {rv['median_of_med_err_m']:.1f}m)", va="center", fontsize=6.5, color=DARK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlim(0, max(counts) * 1.48 if counts else 10)
    ax.set_xlabel(f"Count among {rej['n']} Gate-Rejected Images")
    ax.set_title(f"(c) Rejected Subset (n={rej['n']})", loc="left", pad=7)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    fig.suptitle(
        f"SoccerNet-Calibration Risk–Coverage Audit (N = {d['n_total_images']:,}, per-image reset_shot()): "
        f"Gate Cuts Mean Error {raw['pooled_mean_err_m']/max(gat['pooled_mean_err_m'],1e-6):.1f}× via {rej['n']} Tail Rejections",
        fontsize=9.4, fontweight="bold", y=0.96, color=DARK,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        kw = {"dpi": 240} if ext == "png" else {}
        fig.savefig(OUT_DIR / f"fig7_calib_risk_coverage.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print("Wrote fig7_calib_risk_coverage.{pdf,png}")


def make_fig8_osnet_paired() -> None:
    d = json.loads((BENCH / "paper_v5_audit_stats.json").read_text(encoding="utf-8"))
    rows = sorted(d["run2_osnet_per_seq_n14"], key=lambda r: r["d_gs"])
    seqs = [r["seq"] for r in rows]
    d_idf = [100.0 * r["d_idf1"] for r in rows]
    d_gs = [100.0 * r["d_gs"] for r in rows]
    d_assa = [100.0 * r["d_assa"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.09, right=0.985, top=0.82, bottom=0.25, wspace=0.26)

    y = np.arange(len(seqs))
    h = 0.27
    ax = axes[0]
    ax.barh(y + h, d_idf, height=h, color=BLUE, label="ΔIDF1 (14/14, unadj. p=1.2e-4)")
    ax.barh(y, d_assa, height=h, color=GREEN, alpha=0.88, label="ΔGS-AssA (12/14, unadj. p=4.0e-3)")
    ax.barh(y - h, d_gs, height=h, color=ORANGE, alpha=0.92, label="ΔGS-HOTA@5m (12/14, unadj. p=3.1e-3)")
    ax.axvline(0.0, color=DARK, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(seqs, fontsize=7.5)
    ax.set_xlabel("Paired Change, B-OSNet minus C0 (percentage points)")
    ax.set_title("(a) Per-Sequence Paired Gains (N = 14 Train-Disjoint)", loc="left", pad=7)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=6.4, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    ax = axes[1]
    ids_a = [r["ids_a"] for r in rows]
    ids_b = [r["ids_b"] for r in rows]
    for yi, a, b in zip(y, ids_a, ids_b):
        ax.plot([a, b], [yi, yi], color=GRAY, lw=1.1, zorder=1)
    ax.scatter(ids_a, y, s=30, color=VERMILION, label="C0 (no glue, mean 57.1)", zorder=3)
    ax.scatter(ids_b, y, s=30, color=BLUE, label="B-OSNet (mean 25.8)", zorder=3)
    ax.axvline(22.0, color=DARK, ls=":", lw=0.85, label="22 players ref.")
    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in seqs])
    ax.set_xlabel("Unique Track IDs per 750-Frame Clip")
    ax.set_title("(b) Track-ID Consolidation (14/14 Reduced)", loc="left", pad=7)
    ax.grid(True, axis="x", linestyle="--", linewidth=0.45, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=6.6, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    fig.suptitle(
        "Training-Disjoint OSNet-AIN Gluing (Run 2; Ckpt-Sel. Exposure Disclosed; GS-DetA Δ = 0.0000 on 14/14)",
        fontsize=8.9, fontweight="bold", y=0.96, color=DARK,
    )
    for ext in ("pdf", "png"):
        kw = {"dpi": 240} if ext == "png" else {}
        fig.savefig(OUT_DIR / f"fig8_osnet_paired_n14.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print("Wrote fig8_osnet_paired_n14.{pdf,png}")


if __name__ == "__main__":
    setup_rc()
    if (BENCH / "paper_v5_calib_risk_coverage.json").exists():
        make_fig7_calib_rc()
    if (BENCH / "paper_v5_audit_stats.json").exists():
        make_fig8_osnet_paired()
