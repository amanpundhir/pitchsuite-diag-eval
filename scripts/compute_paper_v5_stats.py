"""Compute all Paper v5 statistical audit metrics strictly from saved JSONs.

Produces benchmarks/paper_v5_audit_stats.json containing:
  1. Full N=58 proxy-vs-GS-HOTA/IDF1 correlations (m=36 explicit BH-FDR q-values
     for BOTH Pearson and Spearman, 95% bootstrap CIs, leave-one-out ranges, and
     partial correlations controlling for median concurrent entities).
  2. Strictly held-out N=14 proxy-vs-GS-HOTA/IDF1 correlations (same protocol,
     disclosing zero-variance Wide Cal. Cov. on 14/14 clips and low power).
  3. Per-sequence paired statistics on N=14 strictly held-out sequences for
     Run 1 (A0->A1, A1->B-SigLIP) and Run 2 (C0->B-OSNet): mean delta, 95% boot CI,
     median delta, Win/Loss/Tie, and Wilcoxon signed-rank exact p-value.
  4. Exact 3-class (excl. GK FPs) vs 4-class (incl. GK FPs) Micro F1 reconciliation
     across all 7 detector/WBF policies from paper_v4_detector_full.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
OUT = BENCH / "paper_v5_audit_stats.json"


def bh_fdr(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(m, dtype=np.float64)
    q[m - 1] = min(1.0, ranked[m - 1])
    for i in range(m - 2, -1, -1):
        q[i] = min(q[i + 1], ranked[i] * m / (i + 1))
    out = np.empty(m, dtype=np.float64)
    out[order] = q
    return [float(v) for v in out]


def boot_corr_ci(x: np.ndarray, y: np.ndarray, kind: str = "pearson", B: int = 5000, seed: int = 42) -> list[float] | None:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        xi, yi = x[idx], y[idx]
        if np.std(xi) < 1e-12 or np.std(yi) < 1e-12:
            continue
        if kind == "pearson":
            vals.append(float(stats.pearsonr(xi, yi).statistic))
        else:
            vals.append(float(stats.spearmanr(xi, yi).statistic))
    if not vals:
        return None
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def compute_corr_block(rows: list[dict[str, Any]], proxies: list[tuple[str, str]]) -> dict[str, Any]:
    # Exact m=36 hypothesis family: 9 proxies x 2 targets (GS_HOTA_5m, IDF1) x 2 tests (Pearson, Spearman)
    raw_tests: list[dict[str, Any]] = []
    for pk, label in proxies:
        for tgt in ("GS_HOTA_5m", "IDF1"):
            x = np.array([r[pk] for r in rows], dtype=np.float64)
            y = np.array([r[tgt] for r in rows], dtype=np.float64)
            if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                raw_tests.append({"pk": pk, "label": label, "tgt": tgt, "kind": "pearson", "stat": None, "p": 1.0, "ci95": None, "loo": None})
                raw_tests.append({"pk": pk, "label": label, "tgt": tgt, "kind": "spearman", "stat": None, "p": 1.0, "ci95": None, "loo": None})
            else:
                pr = stats.pearsonr(x, y)
                sr = stats.spearmanr(x, y)
                loos = [float(stats.pearsonr(np.delete(x, i), np.delete(y, i)).statistic) for i in range(len(x)) if np.std(np.delete(x, i)) > 1e-12]
                raw_tests.append({
                    "pk": pk, "label": label, "tgt": tgt, "kind": "pearson",
                    "stat": round(float(pr.statistic), 4), "p": float(pr.pvalue),
                    "ci95": boot_corr_ci(x, y, "pearson"),
                    "loo": [round(min(loos), 4), round(max(loos), 4)] if loos else None,
                })
                raw_tests.append({
                    "pk": pk, "label": label, "tgt": tgt, "kind": "spearman",
                    "stat": round(float(sr.statistic), 4), "p": float(sr.pvalue),
                    "ci95": boot_corr_ci(x, y, "spearman"),
                    "loo": None,
                })
    qvals = bh_fdr([t["p"] for t in raw_tests])
    out: dict[str, Any] = {"m_hypotheses": len(raw_tests), "n_clips": len(rows), "proxies": {}}
    for t, q in zip(raw_tests, qvals):
        entry = out["proxies"].setdefault(t["pk"], {"label": t["label"]})
        entry[f"{t['tgt']}_{t['kind']}"] = {
            "stat": t["stat"],
            "p": t["p"],
            "q_bh": q,
            "ci95": t["ci95"],
            "loo_range": t["loo"],
        }
    return out


def compute_paired_block(a_vals: np.ndarray, b_vals: np.ndarray, seed: int = 42, B: int = 10000) -> dict[str, Any]:
    d = b_vals - a_vals
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(len(d) - wins - losses)
    if np.all(np.abs(d) < 1e-12):
        return {
            "mean_a": round(float(a_vals.mean()), 4),
            "mean_b": round(float(b_vals.mean()), 4),
            "mean_delta": 0.0,
            "ci95_delta": [0.0, 0.0],
            "median_delta": 0.0,
            "wins": 0, "losses": 0, "ties": len(d),
            "wilcoxon_p": 1.0,
        }
    rng = np.random.default_rng(seed)
    bs = np.array([np.mean(rng.choice(d, size=len(d), replace=True)) for _ in range(B)])
    w = stats.wilcoxon(d)
    return {
        "mean_a": round(float(a_vals.mean()), 4),
        "mean_b": round(float(b_vals.mean()), 4),
        "mean_delta": round(float(d.mean()), 4),
        "ci95_delta": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
        "median_delta": round(float(np.median(d)), 4),
        "wins": wins, "losses": losses, "ties": ties,
        "wilcoxon_p": float(w.pvalue),
    }


def main() -> None:
    gsr = json.loads((BENCH / "paper_v4_soccernet_gsr_full.json").read_text(encoding="utf-8"))
    h14 = json.loads((BENCH / "paper_v4_soccernet_gsr_heldout14_gold.json").read_text(encoding="utf-8"))
    fp2 = json.loads((BENCH / "paper_v4_soccernet_gsr_fastpath_v2.json").read_text(encoding="utf-8"))
    det = json.loads((BENCH / "paper_v4_detector_full.json").read_text(encoding="utf-8"))

    heldout_seqs = sorted(c["seq"] for c in h14["per_clip"])
    rows58 = gsr["per_clip"]
    rows14 = [r for r in rows58 if r["seq"] in heldout_seqs]

    proxies = [
        ("wide_cal_pct", "Wide Cal. Cov. (%)"),
        ("ball_traj_cov_pct", "Ball Traj. Cov. (%)"),
        ("ball_det_pct", "Ball Det. Raw (%)"),
        ("h_jump_p95_m", "Pass-1 H Jump p95 (m)"),
        ("h_jump_p95_p2_m", "Pass-2 H Jump p95 (m)"),
        ("pct_lt_25f", "Short Tracks <25f (%)"),
        ("unique_tracks", "Unique Track IDs"),
        ("frag_ratio_avg", "Frag. Ratio"),
        ("track_len_med", "Median Track Len. (f)"),
    ]

    # Partial correlations controlling for median_players_f (note n_frames == 750 for all 58)
    z = np.array([r["median_players_f"] for r in rows58], dtype=np.float64)
    partial_58 = {}
    for pk in ("unique_tracks", "frag_ratio_avg", "track_len_med", "h_jump_p95_p2_m", "pct_lt_25f"):
        x = np.array([r[pk] for r in rows58], dtype=np.float64)
        y = np.array([r["GS_HOTA_5m"] for r in rows58], dtype=np.float64)
        rx = x - np.polyval(np.polyfit(z, x, 1), z)
        ry = y - np.polyval(np.polyfit(z, y, 1), z)
        pr = stats.pearsonr(rx, ry)
        partial_58[pk] = {"partial_r_given_med_players": round(float(pr.statistic), 4), "p": float(pr.pvalue)}

    # Paired stats: Run 2 (Colab L4, C0 -> B-OSNet, N=14)
    fp2_14 = sorted([c for c in fp2["per_clip"] if c["seq"] in heldout_seqs], key=lambda c: c["seq"])
    run2_paired = {
        "Img HOTA": compute_paired_block(np.array([c["A"]["img"]["HOTA"] for c in fp2_14]), np.array([c["B"]["img"]["HOTA"] for c in fp2_14])),
        "IDF1": compute_paired_block(np.array([c["A"]["img"]["IDF1"] for c in fp2_14]), np.array([c["B"]["img"]["IDF1"] for c in fp2_14])),
        "GS-HOTA@5m": compute_paired_block(np.array([c["A"]["gs"]["HOTA"] for c in fp2_14]), np.array([c["B"]["gs"]["HOTA"] for c in fp2_14])),
        "GS-DetA": compute_paired_block(np.array([c["A"]["gs"]["DetA"] for c in fp2_14]), np.array([c["B"]["gs"]["DetA"] for c in fp2_14])),
        "GS-AssA": compute_paired_block(np.array([c["A"]["gs"]["AssA"] for c in fp2_14]), np.array([c["B"]["gs"]["AssA"] for c in fp2_14])),
        "Unique IDs": compute_paired_block(np.array([c["A_unique_tracks"] for c in fp2_14], dtype=float), np.array([c["B_unique_tracks"] for c in fp2_14], dtype=float)),
    }
    run2_per_seq = [
        {
            "seq": c["seq"],
            "merges": int(c["merges"]),
            "ids_a": int(c["A_unique_tracks"]),
            "ids_b": int(c["B_unique_tracks"]),
            "idf1_a": c["A"]["img"]["IDF1"],
            "idf1_b": c["B"]["img"]["IDF1"],
            "d_idf1": round(c["B"]["img"]["IDF1"] - c["A"]["img"]["IDF1"], 4),
            "gs_a": c["A"]["gs"]["HOTA"],
            "gs_b": c["B"]["gs"]["HOTA"],
            "d_gs": round(c["B"]["gs"]["HOTA"] - c["A"]["gs"]["HOTA"], 4),
            "d_assa": round(c["B"]["gs"]["AssA"] - c["A"]["gs"]["AssA"], 4),
            "d_deta": round(c["B"]["gs"]["DetA"] - c["A"]["gs"]["DetA"], 4),
        }
        for c in fp2_14
    ]

    # Paired stats: Run 1 (Kaggle v3, A0->A1 and A1->B-SigLIP, N=14)
    h14_s = sorted(h14["per_clip"], key=lambda c: c["seq"])
    run1_paired = {}
    for pname, k1, k2 in (("A0_to_A1", "A0_osnet_only", "A1_osnet_ema"), ("A1_to_BSigLIP", "A1_osnet_ema", "B_osnet_ema_glue")):
        run1_paired[pname] = {
            lbl: compute_paired_block(np.array([c[k1][mk] for c in h14_s], dtype=float), np.array([c[k2][mk] for c in h14_s], dtype=float))
            for lbl, mk in (("Img HOTA", "img_HOTA"), ("IDF1", "IDF1"), ("Pitch@5m", "pitch_HOTA_5m"), ("GS-HOTA@5m", "GS_HOTA_5m"), ("GS-DetA", "GS_DetA_5m"), ("GS-AssA", "GS_AssA_5m"), ("Unique IDs", "unique_tracks"))
        }

    # Exact 3-class vs 4-class Micro F1 table
    det_reconcile = {}
    for mk in ("yolo_solo", "rfdetr_solo", "wbf_old_cap40", "wbf_cap120", "wbf_yolo_solo_ball", "wbf_rf_gate_035", "wbf_rf_gate_050"):
        m = det["models"][mk]
        pc = m["per_class"]
        tp3 = pc["player"]["tp"] + pc["referee"]["tp"] + pc["ball"]["tp"]
        fp3 = pc["player"]["fp"] + pc["referee"]["fp"] + pc["ball"]["fp"]
        fn3 = pc["player"]["fn"] + pc["referee"]["fn"] + pc["ball"]["fn"]
        f1_3 = 2 * tp3 / (2 * tp3 + fp3 + fn3)
        fp_gk = pc["goalkeeper"]["fp"]
        f1_4 = 2 * tp3 / (2 * tp3 + fp3 + fp_gk + fn3)
        det_reconcile[mk] = {
            "micro_f1_4cls_incl_gk_fp": round(f1_4, 4),
            "micro_f1_3cls_excl_gk_fp": round(f1_3, 4),
            "gk_fp": int(fp_gk),
            "ball_tp": int(pc["ball"]["tp"]),
            "ball_fp": int(pc["ball"]["fp"]),
            "ball_fn": int(pc["ball"]["fn"]),
            "ball_f1": round(float(pc["ball"]["f1"]), 4),
        }

    # Separate DetA / AssA CIs for N=58 Table 6a
    agg_58 = gsr["aggregate"]

    out = {
        "heldout14_seqs": heldout_seqs,
        "n_frames_unique_58": sorted(set(int(r["n_frames"]) for r in rows58)),
        "median_players_range_58": [float(z.min()), float(z.max())],
        "table6a_separate_cis": {
            k: agg_58[k]
            for k in ("img_HOTA", "img_DetA", "img_AssA", "img_LocA", "IDF1", "pitch_HOTA_5m", "GS_HOTA_5m", "GS_DetA_5m", "GS_AssA_5m", "GS_LocA_5m", "GS_HOTA_strict_5m")
        },
        "corr_n58_m36": compute_corr_block(rows58, proxies),
        "partial_corr_n58_ctrl_med_players": partial_58,
        "corr_n14_heldout_m36": compute_corr_block(rows14, proxies),
        "run2_osnet_paired_n14": run2_paired,
        "run2_osnet_per_seq_n14": run2_per_seq,
        "run1_paired_n14": run1_paired,
        "detector_3cls_vs_4cls": det_reconcile,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED: {OUT}")
    print("3cls vs 4cls reconcile:")
    for k, v in det_reconcile.items():
        print(f"  {k:<20} 4cls={v['micro_f1_4cls_incl_gk_fp']:.4f}  3cls={v['micro_f1_3cls_excl_gk_fp']:.4f}  gk_fp={v['gk_fp']:2d}  ball_fp={v['ball_fp']:3d}")


if __name__ == "__main__":
    main()
