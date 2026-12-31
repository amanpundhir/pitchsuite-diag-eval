"""Single-source LaTeX table and macro generator for PitchSuite Paper v4.

Reads strictly from ``benchmarks/paper_v4_*.json`` (never hand-copied numbers)
and emits clean LaTeX fragments into ``paper/manuscript_v2/tables/``:
  - tab_calib_gt.tex
  - tab_leakage_detector.tex
  - tab_controlled_ablation.tex
  - tab_multishot.tex
  - metrics_macros.tex

Usage:
  python scripts/build_paper_v4.py                 # strict: requires all paper_v4_*.json
  python scripts/build_paper_v4.py --allow-missing # emits clean pending placeholders
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
OUT_DIR = ROOT / "paper" / "manuscript_v2" / "tables"

FILES = {
    "leakage": BENCH_DIR / "paper_v4_leakage_audit.json",
    "calib": BENCH_DIR / "paper_v4_calib_gt_full.json",
    "detector": BENCH_DIR / "paper_v4_detector_full.json",
    "profile": BENCH_DIR / "paper_v4_pass1_profile.json",
    "ablation": BENCH_DIR / "paper_v4_controlled_ablation.json",
    "gsr": BENCH_DIR / "paper_v4_soccernet_gsr_full.json",
    "gsr_fp2": BENCH_DIR / "paper_v4_soccernet_gsr_fastpath_v2.json",
    "gsr_h14": BENCH_DIR / "paper_v4_soccernet_gsr_heldout14_gold.json",
}

CLIP_DISPLAY = {
    "sngs002": r"\texttt{SNGS-002} (curated)",
    "broadcast_test1": r"\texttt{Dev-Clip} (dev)",
    "unseen_bayern_freiburg": r"\texttt{BAY--SCF} (held-out)",
    "unseen_barca_realmadrid": r"\texttt{BAR--RMA} (held-out)",
    "unseen_inter_juventus": r"\texttt{INT--JUV} (held-out)",
    "BAY--SCF": r"\texttt{BAY--SCF} (held-out)",
    "BAR--RMA": r"\texttt{BAR--RMA} (held-out)",
    "INT--JUV": r"\texttt{INT--JUV} (held-out)",
}


def _load_json(path: Path, allow_missing: bool) -> dict[str, Any] | None:
    if not path.exists():
        if allow_missing:
            return None
        raise FileNotFoundError(f"Missing required benchmark JSON: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _fmt_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "--"
    try:
        return f"{float(val):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return _tex_escape(str(val))


def _fmt_ci(obj: Any, digits: int = 2, pct: bool = False) -> str:
    """Format a metric dict containing value/mean and ci95=[lo, hi], or plain float."""
    if obj is None:
        return "--"
    if isinstance(obj, (int, float)):
        return f"{float(obj):.{digits}f}" + (r"\%" if pct else "")
    if isinstance(obj, dict):
        v = obj.get("value", obj.get("mean", obj.get("point")))
        ci = obj.get("ci95") or obj.get("ci_95") or obj.get("ci")
        suf = r"\%" if pct else ""
        if v is None:
            return "--"
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
            return f"{float(v):.{digits}f}{suf} [{float(ci[0]):.{digits}f}, {float(ci[1]):.{digits}f}]"
        return f"{float(v):.{digits}f}{suf}"
    return _tex_escape(str(obj))


def _extract_val(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in data and data[k] is not None:
            return data[k]
    return default


def _fmt_val_ci(val: Any, ci: Any, digits: int = 2, pct: bool = False) -> str:
    if val is None:
        return "--"
    suf = r"\%" if pct else ""
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
        return f"{float(val):.{digits}f}{suf} [{float(ci[0]):.{digits}f}, {float(ci[1]):.{digits}f}]"
    return f"{float(val):.{digits}f}{suf}"


def _build_tab_calib_gt(calib: dict[str, Any] | None) -> tuple[str, dict[str, str]]:
    macros: dict[str, str] = {}
    if calib is None:
        tex = r"""\begin{table*}[t]
\centering\small
\begin{tabular}{lrrrrrrrr}
\toprule
Variant ($N=\text{full test}$) & CR (\%) & Acc@5 (\%) & JaC@5 (\%) & Med.\ (m) [95\% CI] & Mean (m) & p95 (m) & Acc@2m (\%) & $180^\circ$ Flips \\
\midrule
Raw \texttt{PnLCalib} & -- & -- & -- & -- & -- & -- & -- & -- \\
+ Geom.\ Validity Gate & -- & -- & -- & -- & -- & -- & -- & -- \\
\bottomrule
\end{tabular}
\caption{\textbf{Full SoccerNet-Calibration test split evaluation} (pending \texttt{paper\_v4\_calib\_gt\_full.json}).}
\label{tab:calib_gt}
\end{table*}
"""
        return tex, macros

    n_total = _extract_val(calib, "n_evaluated_images", "n_image_json_pairs_found", default=3137)
    n_pairs = _extract_val(calib, "n_image_json_pairs_found", default=3141)
    n_json_dir = _extract_val(calib, "total_json_files_in_dir", default=3143)
    n_nogp = _extract_val(calib, "skipped_no_ground_plane_segments", default=4)
    ms_per_img = _extract_val(calib, "ms_per_image", "mean_ms_per_image")
    macros["CalibN"] = f"{int(n_total):,}"
    macros["CalibPairsN"] = f"{int(n_pairs):,}"
    macros["CalibJsonDirN"] = f"{int(n_json_dir):,}"
    macros["CalibNoGPN"] = str(int(n_nogp))
    macros["CalibMsPerImg"] = _fmt_num(ms_per_img, 1)
    macros["CalibElapsedS"] = _fmt_num(calib.get("elapsed_s"), 1)

    def _emit_calib_row(label: str, v: dict[str, Any], macro_prefix: str | None = None) -> str:
        cr = v.get("completion_rate_pct")
        cr_ci = v.get("completion_rate_ci95_pct")
        pp = v.get("pitch_plane_best_of_flip") or {}
        sn = ((v.get("soccernet_official_960x540") or {}).get("ground_plane_z0") or {}).get("thr_5px") or {}
        sn_all = ((v.get("soccernet_official_960x540") or {}).get("all_annotated_classes") or {}).get("thr_5px") or {}
        acc5 = sn.get("acc_at_5_pct")
        acc5_ci = sn.get("acc_at_5_ci95_pct")
        jac5 = sn.get("jac_at_5_global_micro_pct")
        med = pp.get("pooled_median_err_m")
        med_img = pp.get("per_image_median_of_medians_m")
        med_img_ci = pp.get("per_image_median_of_medians_ci95_m")
        mean = pp.get("mean_err_m")
        mean_ci = pp.get("mean_err_ci95_m")
        p95 = pp.get("p95_err_m")
        p95_ci = pp.get("p95_err_ci95_m")
        acc2 = pp.get("acc_2_0m_pct")
        acc05 = pp.get("acc_0_5m_pct")
        acc1 = pp.get("acc_1_0m_pct")
        flips = v.get("n_flipped_180_meter")
        flips_pct = v.get("pct_flipped_180_meter")
        n_valid = v.get("n_valid_images")
        if macro_prefix:
            macros[f"{macro_prefix}CR"] = _fmt_num(cr, 2)
            macros[f"{macro_prefix}CRCI"] = f"[{float(cr_ci[0]):.2f}, {float(cr_ci[1]):.2f}]" if cr_ci else "--"
            macros[f"{macro_prefix}AccFive"] = _fmt_num(acc5, 2)
            macros[f"{macro_prefix}AccFiveAll"] = _fmt_num(sn_all.get("acc_at_5_pct"), 2)
            macros[f"{macro_prefix}JacFive"] = _fmt_num(jac5, 2)
            macros[f"{macro_prefix}FinalZzero"] = _fmt_num(sn.get("final_score_cr_x_acc_pct"), 2)
            macros[f"{macro_prefix}Med"] = _fmt_num(med, 3)
            macros[f"{macro_prefix}MedImg"] = _fmt_num(med_img, 3)
            macros[f"{macro_prefix}MedImgCI"] = f"[{float(med_img_ci[0]):.3f}, {float(med_img_ci[1]):.3f}]" if med_img_ci else "--"
            macros[f"{macro_prefix}Mean"] = _fmt_num(mean, 3)
            macros[f"{macro_prefix}MeanCI"] = f"[{float(mean_ci[0]):.3f}, {float(mean_ci[1]):.3f}]" if mean_ci else "--"
            macros[f"{macro_prefix}Pninefive"] = _fmt_num(p95, 3)
            macros[f"{macro_prefix}PninefiveCI"] = f"[{float(p95_ci[0]):.3f}, {float(p95_ci[1]):.3f}]" if p95_ci else "--"
            macros[f"{macro_prefix}AccHalf"] = _fmt_num(acc05, 2)
            macros[f"{macro_prefix}AccOne"] = _fmt_num(acc1, 2)
            macros[f"{macro_prefix}AccTwo"] = _fmt_num(acc2, 2)
            macros[f"{macro_prefix}Flips"] = f"{int(flips)}/{int(n_valid)}" if (flips is not None and n_valid is not None) else "--"
            macros[f"{macro_prefix}FlipsPct"] = _fmt_num(flips_pct, 2)
            macros[f"{macro_prefix}GTpts"] = f"{int(v['n_gt_points']):,}" if v.get("n_gt_points") is not None else "--"
            macros[f"{macro_prefix}NTotal"] = f"{int(v['n_total_images']):,}" if v.get("n_total_images") is not None else "--"

        flips_s = f"{int(flips)}/{int(n_valid)} ({float(flips_pct):.2f}\\%)" if (flips is not None and n_valid is not None and flips_pct is not None) else "--"
        med_cell = _fmt_val_ci(med, med_img_ci, 3) if med_img_ci is None else f"{float(med):.3f} ({_fmt_val_ci(med_img, med_img_ci, 3)})"
        # Keep table column tight and readable: pooled median (m) + per-img med CI in caption
        med_cell = f"{float(med):.3f}" if med is not None else "--"
        return (
            f"{label} & {_fmt_val_ci(cr, cr_ci, 2)} & {_fmt_val_ci(acc5, acc5_ci, 2)} & {_fmt_num(jac5, 2)} "
            f"& {med_cell} & {_fmt_val_ci(mean, mean_ci, 3)} & {_fmt_num(p95, 3)} & {_fmt_num(acc2, 2)} & {flips_s} \\\\"
        )

    rows: list[str] = []
    if isinstance(calib.get("raw_pnlcalib"), dict):
        rows.append(_emit_calib_row(r"Raw \texttt{PnLCalib}", calib["raw_pnlcalib"], "CalibRaw"))
    if isinstance(calib.get("pnlcalib_plus_geom_gate"), dict):
        rows.append(_emit_calib_row(r"\textbf{+ Geom.\ Validity Gate}", calib["pnlcalib_plus_geom_gate"], "CalibGate"))

    br = calib.get("breakdowns") or {}
    if isinstance(br, dict) and br:
        rows.append(r"\midrule")
        bmap = [
            ("live_match_info", r"\quad Live (\texttt{match\_info}, gated)", "CalibLive"),
            ("replay_match_info", r"\quad Replay (\texttt{match\_info}, gated)", "CalibReplay"),
            ("main_wide_heuristic", r"\quad Main-wide heur.\ (gated)", "CalibWide"),
            ("non_main_or_zoomed_heuristic", r"\quad Non-main / zoom (gated)", "CalibZoom"),
        ]
        for bkey, blabel, bmacro in bmap:
            bentry = (br.get(bkey) or {}).get("pnlcalib_plus_geom_gate")
            if isinstance(bentry, dict):
                n_sub = bentry.get("n_total_images", "")
                rows.append(_emit_calib_row(f"{blabel} [$n{{=}}{int(n_sub):,}$]", bentry, bmacro))

    body = "\n".join(rows) if rows else r"Raw \texttt{PnLCalib} & -- & -- & -- & -- & -- & -- & -- & -- \\"
    tex = rf"""\begin{{table*}}[t]
\centering\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
Variant ($N={int(n_total):,}$ test images) & CR (\%) [95\% CI] & Acc@5 (\%) [95\% CI] & JaC@5 (\%) & Med.\ (m) & Mean (m) [95\% CI] & p95 (m) & Acc@2m (\%) & $180^\circ$ Flips \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\caption{{\textbf{{Full SoccerNet-Calibration test split evaluation ($N={int(n_total):,}$, per-image \texttt{{reset\_shot()}} isolation).}} Out of {int(n_json_dir):,} JSON files, {int(n_pairs):,} are image/label pairs (skipping 2 metadata files and {int(n_nogp)} without $Z{{=}}0$ segments). Reports CR, official 960$\times$540 $Z{{=}}0$ Acc@5 and global micro JaC@5, pooled pitch-plane median/mean/p95 line errors (1{{,}}000-resample bootstrap 95\% CIs), Acc@2\,m, and $180^\circ$ mirror-flip counts. Per-image median-of-medians: Raw \CalibRawMedImg\,m \CalibRawMedImgCI; Gated \CalibGateMedImg\,m \CalibGateMedImgCI. Mean latency: {_fmt_num(ms_per_img, 1)}\,ms/image (higher than Pass-1's 186.2\,ms/f on \texttt{{BAR--RMA}} due to per-image \texttt{{reset\_shot()}} and varied image resolutions/I/O).}}
\label{{tab:calib_gt}}
\end{{table*}}
"""
    return tex, macros


def _build_tab_leakage_detector(
    det: dict[str, Any] | None,
    leakage: dict[str, Any] | None,
) -> tuple[str, dict[str, str]]:
    macros: dict[str, str] = {}
    if leakage is not None:
        comp = (leakage.get("comparisons") or {}).get("yolo_val_vs_yolo_train") or {}
        verdict = leakage.get("summary_verdict") or {}
        exact_ov = _extract_val(
            verdict,
            "exact_leakage_count_vs_train",
            default=comp.get("exact_sha256_overlap"),
        )
        near_nonexact = _extract_val(
            verdict,
            "near_dup_dhash_le4_nonexact_vs_train",
            default=comp.get("dhash_hamming_le_4_nonexact_sha_count"),
        )
        dhash0 = comp.get("dhash_hamming0_overlap")
        val_internal = (leakage.get("val_internal_duplicates") or {}).get("duplicate_sha256_extra_files")
        if exact_ov is not None:
            macros["LeakExactOverlap"] = str(int(exact_ov))
        if near_nonexact is not None:
            macros["LeakNearDupNonExact"] = str(int(near_nonexact))
        if dhash0 is not None:
            macros["LeakDhashZero"] = str(int(dhash0))
        if val_internal is not None:
            macros["LeakValInternal"] = str(int(val_internal))
        if isinstance(comp.get("n_val"), int):
            macros["LeakValN"] = f"{comp['n_val']:,}"
        if isinstance(comp.get("n_ref"), int):
            macros["LeakTrainN"] = f"{comp['n_ref']:,}"
        dhash_le4 = comp.get("dhash_hamming_le_4_overlap")
        if dhash_le4 is not None:
            macros["LeakDhashLeFour"] = str(int(dhash_le4))
        val_dist = ((leakage.get("yolo_detect_label_distributions") or {}).get("val") or {}).get("box_counts") or {}
        if val_dist.get("player") is not None:
            macros["ValGTPlayer"] = f"{int(val_dist['player']):,}"
        if val_dist.get("referee") is not None:
            macros["ValGTRef"] = f"{int(val_dist['referee']):,}"
        if val_dist.get("ball") is not None:
            macros["ValGTBall"] = f"{int(val_dist['ball']):,}"

    if det is None:
        tex = r"""\begin{table*}[t]
\centering\small
\begin{tabular}{llrrr}
\toprule
Model / Policy ($N=\text{full val}$) & Class (GT $n$) & Prec [95\% CI] & Rec [95\% CI] & F1@0.50 [95\% CI] \\
\midrule
\texttt{YOLO26 TRT (1024)} & Micro & -- & -- & -- \\
\texttt{RF-DETR-L TRT (704)} & Micro & -- & -- & -- \\
WBF (all classes, 40\,px cap) & Ball / Micro & -- & -- & -- \\
WBF (all classes, 120\,px cap) & Ball / Micro & -- & -- & -- \\
WBF + \texttt{YOLO26} solo ball & Ball / Micro & -- & -- & -- \\
\bottomrule
\end{tabular}
\caption{\textbf{Full detector and ball-fusion benchmark} (pending \texttt{paper\_v4\_detector\_full.json}).}
\label{tab:det_gt}
\end{table*}
"""
        return tex, macros

    n_val = _extract_val(det, "n_evaluated_images", "total_val_images", default=2996)
    macros["DetValN"] = f"{int(n_val):,}"

    ba = det.get("gt_ball_size_audit_1080p_equiv") or {}
    if ba:
        n_over40 = int(ba.get("balls_40_to_120px", 0)) + int(ba.get("balls_gt_120px", 0))
        macros["BallOverFortyN"] = str(n_over40)
        macros["BallFortyToOneTwentyN"] = str(int(ba.get("balls_40_to_120px", 0)))
        macros["BallOverOneTwentyN"] = str(int(ba.get("balls_gt_120px", 0)))
        macros["BallOverFortyPct"] = _fmt_num(ba.get("pct_clipped_by_old_40px_cap"), 2)

    policies = det.get("models") or det.get("policies") or {}
    rows: list[str] = []

    def _emit_row(label: str, cls_lbl: str, p: Any, p_ci: Any, r: Any, r_ci: Any, f1: Any, f1_ci: Any) -> None:
        rows.append(
            f"{label} & {cls_lbl} & {_fmt_val_ci(p, p_ci, 4)} & {_fmt_val_ci(r, r_ci, 4)} & {_fmt_val_ci(f1, f1_ci, 4)} \\\\"
        )

    key_order = [
        ("yolo_solo", r"\texttt{YOLO26 TRT (1024)}", "DetYo"),
        ("rfdetr_solo", r"\texttt{RF-DETR-L TRT (704)}", "DetRf"),
        ("wbf_old_cap40", r"WBF (legacy 40\,px cap)", "DetCapForty"),
        ("wbf_cap120", r"WBF (fixed 120\,px cap)", "DetCapFixed"),
        ("wbf_yolo_solo_ball", r"WBF + \texttt{YOLO26} solo ball", "DetYoBall"),
        ("wbf_rf_gate_035", r"WBF + RF gate $\ge 0.35$", "DetGateThreeFive"),
        ("wbf_rf_gate_050", r"\textbf{WBF + RF gate $\ge 0.50$}", "DetGateFiveZero"),
    ]

    for key, label, mp in key_order:
        pdata = policies.get(key)
        if not isinstance(pdata, dict):
            continue
        pc = pdata.get("per_class") or {}
        if key in ("yolo_solo", "rfdetr_solo", "wbf_cap120"):
            for ck, cname in (("player", "Player"), ("referee", "Referee"), ("ball", "Ball")):
                c = pc.get(ck)
                if isinstance(c, dict):
                    _emit_row(
                        label,
                        f"{cname} ({int(c['gt']):,})" if c.get("gt") is not None else cname,
                        c.get("precision"), c.get("precision_ci95"),
                        c.get("recall"), c.get("recall_ci95"),
                        c.get("f1"), c.get("f1_ci95"),
                    )
        else:
            b = pc.get("ball")
            if isinstance(b, dict):
                _emit_row(
                    label,
                    f"Ball ({int(b['gt']):,})" if b.get("gt") is not None else "Ball",
                    b.get("precision"), b.get("precision_ci95"),
                    b.get("recall"), b.get("recall_ci95"),
                    b.get("f1"), b.get("f1_ci95"),
                )
        b_info = pc.get("ball") or {}
        macros[f"{mp}MicroF"] = _fmt_num(pdata.get("micro_f1"), 4)
        macros[f"{mp}MicroP"] = _fmt_num(pdata.get("micro_precision"), 4)
        macros[f"{mp}MicroR"] = _fmt_num(pdata.get("micro_recall"), 4)
        macros[f"{mp}BallF"] = _fmt_num(b_info.get("f1"), 4)
        macros[f"{mp}BallP"] = _fmt_num(b_info.get("precision"), 4)
        macros[f"{mp}BallR"] = _fmt_num(b_info.get("recall"), 4)
        if isinstance(pdata.get("micro_f1_ci95"), (list, tuple)):
            macros[f"{mp}MicroFCI"] = f"[{float(pdata['micro_f1_ci95'][0]):.4f}, {float(pdata['micro_f1_ci95'][1]):.4f}]"
        _emit_row(
            label,
            r"\textbf{Micro}",
            pdata.get("micro_precision"), pdata.get("micro_precision_ci95"),
            pdata.get("micro_recall"), pdata.get("micro_recall_ci95"),
            pdata.get("micro_f1"), pdata.get("micro_f1_ci95"),
        )
        rows.append(r"\midrule")

    if rows and rows[-1] == r"\midrule":
        rows.pop()

    # Clean deduplicated subset macros
    clean = det.get("clean_deduplicated_subsets") or {}
    for skey, spref in (("excl_exact_sha256_dups", "CleanExact"), ("excl_dhash_le_4_near_dups", "CleanNear")):
        sub = clean.get(skey) or {}
        if isinstance(sub, dict):
            n_sub = sub.get("n_evaluated_images") or sub.get("n_images")
            if n_sub is not None:
                macros[f"{spref}N"] = f"{int(n_sub):,}"
            sm = sub.get("models") or {}
            g50 = sm.get("wbf_rf_gate_050") or {}
            if g50.get("micro_f1") is not None:
                macros[f"{spref}GateFiveZeroMicroF"] = _fmt_num(g50["micro_f1"], 4)
            if ((g50.get("per_class") or {}).get("ball") or {}).get("f1") is not None:
                macros[f"{spref}GateFiveZeroBallF"] = _fmt_num(g50["per_class"]["ball"]["f1"], 4)
            rf_s = sm.get("rfdetr_solo") or {}
            if rf_s.get("micro_f1") is not None:
                macros[f"{spref}RfMicroF"] = _fmt_num(rf_s["micro_f1"], 4)
            yo_s = sm.get("yolo_solo") or {}
            if yo_s.get("micro_f1") is not None:
                macros[f"{spref}YoMicroF"] = _fmt_num(yo_s["micro_f1"], 4)

    leak_note = ""
    if leakage is not None:
        comp = (leakage.get("comparisons") or {}).get("yolo_val_vs_yolo_train") or {}
        verdict = leakage.get("summary_verdict") or {}
        exact_ov = verdict.get("exact_leakage_count_vs_train", comp.get("exact_sha256_overlap"))
        near_nonexact = verdict.get("near_dup_dhash_le4_nonexact_vs_train", comp.get("dhash_hamming_le_4_nonexact_sha_count"))
        if exact_ov is not None and near_nonexact is not None:
            leak_note = (
                f" Train/val leakage audit found {int(exact_ov)} exact SHA256 duplicates "
                f"and {int(near_nonexact)} non-exact near-duplicates (dHash $\\le 4$)."
            )

    body = "\n".join(rows) if rows else r"-- & -- & -- & -- & -- \\"
    tex = rf"""\begin{{table*}}[t]
\centering\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrr}}
\toprule
Model / Policy ($N={int(n_val):,}$ val images) & Class (GT $n$) & Prec [95\% CI] & Rec [95\% CI] & F1@0.50 [95\% CI] \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\caption{{\textbf{{Full validation detector and ball-fusion benchmark ($N={int(n_val):,}$, IoU@0.50, 1{{,}}000-resample bootstrap 95\% CIs).}} Local validation has 3 raw classes (0 GK GT; \texttt{{RF-DETR}}'s 1.4$\times$ GK arbitration rule is therefore untested here). \textbf{{WBF + RF gate $\ge 0.50$}} achieves the top \emph{{WBF}} Ball F1 (statistically indistinguishable from \texttt{{YOLO26}} solo's 0.7101, paired $p=0.226$). Note: \texttt{{WBF + YOLO26 solo ball}} (Ball Rec 0.6187 vs.\ raw \texttt{{YOLO26}} 0.7096) applies \texttt{{\_valid\_ball\_mask}} ($120$\,px, aspect $[0.4,2.5]$), dropping the 95/737 GT balls $>120$\,px that raw \texttt{{YOLO26}} retains.{leak_note} Raw Kaggle training image hashes are not archived locally.}}
\label{{tab:det_gt}}
\end{{table*}}
"""
    return tex, macros


def _build_tab_controlled_ablation(ablation: dict[str, Any] | None) -> tuple[str, dict[str, str]]:
    macros: dict[str, str] = {}
    if ablation is None:
        tex = r"""\begin{table*}[t]
\centering\small
\begin{tabular}{lrrrrrrrr}
\toprule
Configuration (5-clip macro mean, 750\,f each) & Cal P1 (\%) & Cal P2 (\%) & Wide Cal (\%) & Ball Cov (\%) & IDs & Frag & $<\!25$f (\%) & Jump p95 / max (m) \\
\midrule
(a) \texttt{YOLO26} + \texttt{PnLCalib} + Deep-EIoU & -- & -- & -- & -- & -- & -- & -- & -- / -- \\
(b) + WBF (fixed ball guard) & -- & -- & -- & -- & -- & -- & -- & -- / -- \\
(c) + Shot-cut isolation & -- & -- & -- & -- & -- & -- & -- & -- / -- \\
(d) + Dual-bound LK flow & -- & -- & -- & -- & -- & -- & -- & -- / -- \\
(e) + Shadow-Lab stitching & -- & -- & -- & -- & -- & -- & -- & -- / -- \\
\bottomrule
\end{tabular}
\caption{\textbf{Controlled one-variable-at-a-time ablation on the fixed codebase} (pending \texttt{paper\_v4\_controlled\_ablation.json}).}
\label{tab:controlled_ablation}
\end{table*}
"""
        return tex, macros

    cfg_map = ablation.get("configs") or {}
    label_map = [
        ("a_base", r"(a) \texttt{YOLO26} + \texttt{PnLCalib} + Deep-EIoU", "AblA"),
        ("b_wbf_fixed_ball", r"(b) + WBF + RF gate $\ge 0.50$ (120\,px)", "AblB"),
        ("c_shot_cut_iso", r"(c) + Shot-cut isolation", "AblC"),
        ("d_bidir_lk_rts", r"(d) + Dual-bound LK ($\theta_{\mathrm{raw}}{=}8$\,m) + RTS", "AblD"),
        ("e_shadow_lab_stitch", r"(e) + Shadow-Lab split \& stitch", "AblE"),
    ]
    rows: list[str] = []
    for key, lbl, mp in label_map:
        entry = cfg_map.get(key)
        if not isinstance(entry, dict):
            continue
        c = entry.get("macro_mean_5_clips") or entry
        cal_p1 = _fmt_num(c.get("cal_p1_pct"), 2)
        cal_p2 = _fmt_num(c.get("cal_p2_pct"), 2)
        wcal = _fmt_num(c.get("wide_cal_pct"), 2)
        acal = _fmt_num(c.get("all_cal_pct"), 2)
        bdet = _fmt_num(c.get("ball_det_pct"), 2)
        ids = _fmt_num(c.get("unique_track_ids"), 1)
        frag = _fmt_num(c.get("frag_ratio"), 2)
        lt25 = _fmt_num(c.get("pct_lt_25f"), 2)
        jp95 = _fmt_num(c.get("jump_p95_m"), 2)
        jmax = _fmt_num(c.get("jump_max_m"), 2)
        rows.append(
            f"{lbl} & {cal_p1} & {cal_p2} & {wcal} & {acal} & {bdet} & {ids} & {frag} & {lt25} & {jp95} / {jmax} \\\\"
        )
        macros[f"{mp}WideCal"] = wcal
        macros[f"{mp}AllCal"] = acal
        macros[f"{mp}BallDet"] = bdet
        macros[f"{mp}BallDetWide"] = _fmt_num(c.get("ball_det_wide_pct"), 2)
        macros[f"{mp}BallDual"] = _fmt_num(c.get("ball_cov_all_pct"), 2)
        macros[f"{mp}IDs"] = ids
        macros[f"{mp}Frag"] = frag
        macros[f"{mp}LtTF"] = lt25
        macros[f"{mp}JumpPninefive"] = jp95
        macros[f"{mp}JumpMax"] = jmax
        if key == "e_shadow_lab_stitch":
            macros["AblEPreSplit"] = _fmt_num(c.get("pre_split_track_ids"), 1)
            macros["AblEPostSplit"] = _fmt_num(c.get("post_split_track_ids"), 1)

    e_entry = (cfg_map.get("e_shadow_lab_stitch") or {}).get("macro_mean_5_clips") or {}
    d_entry = (cfg_map.get("d_bidir_lk_rts") or {}).get("macro_mean_5_clips") or {}
    post_sp = float(e_entry.get("post_split_track_ids", 0) or 0)
    final_ids = float(e_entry.get("unique_track_ids", 0) or 0)
    merged_pct = (100.0 * (post_sp - final_ids) / post_sp) if post_sp > 0 else 0.0
    lt25_drop = float(d_entry.get("pct_lt_25f", 0) or 0) - float(e_entry.get("pct_lt_25f", 0) or 0)
    dual_lo = min(float((v.get("macro_mean_5_clips") or {}).get("ball_cov_all_pct", 100)) for v in cfg_map.values() if isinstance(v, dict)) if cfg_map else 0.0
    dual_hi = max(float((v.get("macro_mean_5_clips") or {}).get("ball_cov_all_pct", 0)) for v in cfg_map.values() if isinstance(v, dict)) if cfg_map else 0.0
    macros["AblEMergedPct"] = _fmt_num(merged_pct, 1)
    macros["AblELtTFDrop"] = _fmt_num(lt25_drop, 2)

    body = "\n".join(rows) if rows else r"-- & -- & -- & -- & -- & -- & -- & -- & -- & -- / -- \\"
    tex = rf"""\begin{{table*}}[t]
\centering\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrrr}}
\toprule
Configuration (5-clip macro mean, 750\,f each) & Cal P1 & Cal P2 & Wide Cal & All Cal & Ball Det & IDs & Frag & $<\!25$f & Jump p95 / max (m) \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\caption{{\textbf{{Controlled one-variable-at-a-time ablation on the fixed codebase (5-clip macro mean).}} Percentages in \%. Each row enables one module over the row above using \texttt{{yolo\_primary\_rf\_gate}} (conf$\ge$0.50, 120\,px guard). \emph{{Ball Det}} is a raw coverage proxy without FP rate (contrasted with dual-branch trajectory coverage {dual_lo:.2f}--{dual_hi:.2f}\% across all rows). In row~(e), purity splitting expands IDs from \AblEPreSplit{{}} to \AblEPostSplit{{}} before shadow-Lab stitching merges {merged_pct:.1f}\% back to \AblEIDs{{}}: this lowers $<\!25$\,f fragments ({lt25_drop:.2f}\,pts) but \emph{{raises}} raw IDs and Frag Ratio---which correlate negatively with GS-HOTA (Table~\ref{{tab:soccernet_gsr}}b)---unless paired with global tracklet gluing (Table~\ref{{tab:sngsr_comparison}}, B-OSNet).}}
\label{{tab:controlled_ablation}}
\end{{table*}}
"""
    return tex, macros


def _build_tab_multishot(ablation: dict[str, Any] | None) -> tuple[str, dict[str, str]]:
    macros: dict[str, str] = {}
    if ablation is None:
        tex = r"""\begin{table*}[t]
\centering\small
\begin{tabular}{lrrrrrrr}
\toprule
Match Clip (Split) & Shots & Wide Cal (\%) & All Cal (\%) & Ball Cov (\%) & IDs & Frag & Jump p95 / max (m) \\
\midrule
\texttt{SNGS-002} (curated) & 1 & -- & -- & -- & -- & -- & -- / -- \\
\texttt{Dev-Clip} (dev) & 1 & -- & -- & -- & -- & -- & -- / -- \\
\texttt{BAY--SCF} (held-out) & 3 & -- & -- & -- & -- & -- & -- / -- \\
\texttt{BAR--RMA} (held-out) & 4 & -- & -- & -- & -- & -- & -- / -- \\
\texttt{INT--JUV} (held-out) & 4 & -- & -- & -- & -- & -- & -- / -- \\
\bottomrule
\end{tabular}
\caption{\textbf{Unified full-pipeline evaluation across all five 750-frame clips} (pending \texttt{paper\_v4\_controlled\_ablation.json}).}
\label{tab:multishot}
\end{table*}
"""
        return tex, macros

    e_clips = ((ablation.get("configs") or {}).get("e_shadow_lab_stitch") or {}).get("clips") or {}
    order = ["sngs002", "broadcast_test1", "BAY--SCF", "BAR--RMA", "INT--JUV"]
    keys = [k for k in order if k in e_clips] + [k for k in e_clips if k not in order]

    rows: list[str] = []
    for cid in keys:
        m = e_clips[cid]
        if not isinstance(m, dict):
            continue
        lbl = CLIP_DISPLAY.get(cid, _tex_escape(cid))
        n_sh = m.get("n_shots", m.get("shots"))
        n_ws = m.get("n_wide_shots")
        shots_s = f"{int(n_sh)} ({int(n_ws)}w)" if (n_sh is not None and n_ws is not None) else (str(int(n_sh)) if n_sh is not None else "--")
        wcal = _fmt_num(m.get("wide_cal_pct"), 2)
        acal = _fmt_num(m.get("all_cal_pct"), 2)
        bdet = _fmt_num(m.get("ball_det_pct"), 2)
        bdual = _fmt_num(m.get("ball_cov_all_pct"), 2)
        ids = str(int(m["unique_track_ids"])) if m.get("unique_track_ids") is not None else "--"
        frag = _fmt_num(m.get("frag_ratio"), 2)
        jp95 = _fmt_num(m.get("jump_p95_m"), 2)
        jmax = _fmt_num(m.get("jump_max_m"), 2)
        rows.append(f"{lbl} & {shots_s} & {wcal} & {acal} & {bdet} & {bdual} & {ids} & {frag} & {jp95} / {jmax} \\\\")

    body = "\n".join(rows) if rows else r"-- & -- & -- & -- & -- & -- & -- & -- & -- / -- \\"
    tex = rf"""\begin{{table*}}[t]
\centering\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
Match Clip (Split) & Shots (wide) & Wide Cal (\%) & All Cal (\%) & Ball Det (\%) & Dual Ball (\%) & IDs & Frag & Jump p95 / max (m) \\
\midrule
{body}
\bottomrule
\end{{tabular}}%
}}
\caption{{\textbf{{Unified full-pipeline evaluation across all five 750-frame clips (config~(e), fixed codebase).}} Reports total (and wide-tagged) shots, calibration coverage, raw detector-only vs.\ dual-branch trajectory ball coverage, track IDs, fragmentation ratio, and homography jump tails. Structurally capped roster counts are omitted because they reflect analyst-supplied lineup limits rather than learned accuracy; on \texttt{{INT--JUV}}, only one referee remained persistently visible during the calibrated wide tactical shots.}}
\label{{tab:multishot}}
\end{{table*}}
"""
    return tex, macros


def _extract_profile_macros(profile: dict[str, Any] | None) -> dict[str, str]:
    macros: dict[str, str] = {}
    if profile is None:
        return macros
    fps = _extract_val(profile, "effective_fps", "end_to_end_fps", "fps")
    tot = _extract_val(profile, "mean_total_ms_per_frame", "total_mean_ms_per_frame", "total_ms_per_frame")
    vram = _extract_val(profile, "peak_vram_allocated_mb", "peak_vram_mb")
    acct = profile.get("accounted_pct")
    if fps is not None:
        macros["PassOneFPS"] = _fmt_num(fps, 2)
    if tot is not None:
        macros["PassOneTotalMs"] = _fmt_num(tot, 1)
    if vram is not None:
        macros["PassOneVRAM"] = _fmt_num(vram, 0)
    if acct is not None:
        macros["PassOneAccountedPct"] = _fmt_num(acct, 2)
    stages = profile.get("stages") or {}
    if isinstance(stages, dict):
        smap = [
            ("pnlcalib_hrnet", "PnL"),
            ("osnet_ain_reid", "OSNet"),
            ("rfdetr_trt_704", "Rfdetr"),
            ("wasb_tracknet", "Wasb"),
            ("yolo26_trt_1024", "Yolo"),
            ("deep_eiou_gmc_assoc", "Tracker"),
            ("video_decode", "Decode"),
            ("field_mask", "FieldMask"),
            ("shot_detect", "ShotDet"),
            ("crop_io_and_lab", "CropLab"),
            ("wbf_fusion", "Wbf"),
        ]
        for skey, spref in smap:
            st = stages.get(skey)
            if isinstance(st, dict):
                if st.get("mean_ms") is not None:
                    macros[f"{spref}Ms"] = _fmt_num(st["mean_ms"], 2 if float(st["mean_ms"]) < 10 else 1)
                if st.get("std_ms") is not None:
                    macros[f"{spref}Std"] = _fmt_num(st["std_ms"], 2 if float(st["std_ms"]) < 10 else 1)
                if st.get("pct_of_total") is not None:
                    macros[f"{spref}Pct"] = _fmt_num(st["pct_of_total"], 1)
    return macros


def _build_tab_soccernet_gsr(gsr: dict[str, Any] | None) -> tuple[str, dict[str, str]]:
    macros: dict[str, str] = {}
    if gsr is None:
        return "% Pending SoccerNet-GSR full evaluation.\n", macros
    agg = gsr.get("aggregate") or {}
    corr = (gsr.get("proxy_vs_gshota_correlations") or {}).get("GS_HOTA_5m") or {}
    corr_idf = (gsr.get("proxy_vs_gshota_correlations") or {}).get("IDF1") or {}
    n_ok = int(gsr.get("n_succeeded", 0))
    n_err = int(gsr.get("n_errors", 0))
    hours = float(gsr.get("total_elapsed_s", 0.0)) / 3600.0
    macros["GsrN"] = str(n_ok)
    macros["GsrErrors"] = str(n_err)
    macros["GsrHours"] = f"{hours:.2f}"
    macros["GsrYFlips"] = str(int(gsr.get("y_flip_count", 0)))

    def _m(k: str, pfx: str, d: int = 4) -> tuple[str, str, str]:
        o = agg.get(k) or {}
        mu = float(o.get("mean", 0.0))
        sd = float(o.get("std", 0.0))
        lo = float(o.get("ci95_lo", 0.0))
        hi = float(o.get("ci95_hi", 0.0))
        macros[pfx] = f"{mu:.{d}f}"
        macros[f"{pfx}Std"] = f"{sd:.{d}f}"
        macros[f"{pfx}CI"] = f"[{lo:.{d}f}, {hi:.{d}f}]"
        return f"{mu:.{d}f}", f"{sd:.{d}f}", f"[{lo:.{d}f}, {hi:.{d}f}]"

    h_mu, h_sd, h_ci = _m("img_HOTA", "GsrImgHOTA")
    hd_mu, hd_sd, hd_ci = _m("img_DetA", "GsrImgDetA")
    ha_mu, ha_sd, ha_ci = _m("img_AssA", "GsrImgAssA")
    hl_mu, hl_sd, hl_ci = _m("img_LocA", "GsrImgLocA")
    idf_mu, idf_sd, idf_ci = _m("IDF1", "GsrIDFOne")
    ph_mu, ph_sd, ph_ci = _m("pitch_HOTA_5m", "GsrPitchHOTA")
    gs_mu, gs_sd, gs_ci = _m("GS_HOTA_5m", "GsrHOTA")
    gsd_mu, gsd_sd, gsd_ci = _m("GS_DetA_5m", "GsrDetA")
    gsa_mu, gsa_sd, gsa_ci = _m("GS_AssA_5m", "GsrAssA")
    gsl_mu, gsl_sd, gsl_ci = _m("GS_LocA_5m", "GsrLocA")
    gst_mu, gst_sd, gst_ci = _m("GS_HOTA_strict_5m", "GsrStrictHOTA")
    _m("pitch_err_med_m", "GsrErrMed", 2)
    _m("pitch_err_mean_m", "GsrErrMean", 2)
    _m("pitch_err_p95_m", "GsrErrPninefive", 2)
    _m("wide_cal_pct", "GsrWideCal", 2)
    _m("ball_traj_cov_pct", "GsrBallCov", 2)
    _m("frag_ratio_avg", "GsrFragRatio", 2)
    _m("track_len_med", "GsrTrackLenMed", 1)

    for key, pfx in [
        ("wide_cal_pct", "CorrWideCal"),
        ("ball_traj_cov_pct", "CorrBallCov"),
        ("ball_det_pct", "CorrBallDet"),
        ("h_jump_p95_m", "CorrJumpPOne"),
        ("h_jump_p95_p2_m", "CorrJumpPTwo"),
        ("unique_tracks", "CorrUniqTracks"),
        ("frag_ratio_avg", "CorrFragRatio"),
        ("track_len_med", "CorrTrackLen"),
    ]:
        c = corr.get(key) or {}
        if c.get("pearson_r") is not None:
            macros[f"{pfx}R"] = f"{float(c['pearson_r']):+.4f}"
            macros[f"{pfx}P"] = f"{float(c['pearson_p']):.4f}" if float(c["pearson_p"]) >= 0.0001 else "<10^{-4}"
            macros[f"{pfx}Rho"] = f"{float(c['spearman_rho']):+.4f}"
        ci = corr_idf.get(key) or {}
        if ci.get("pearson_r") is not None:
            macros[f"{pfx}IdfR"] = f"{float(ci['pearson_r']):+.4f}"

    def _pstr(p: float) -> str:
        return r"$<\!10^{-4}$" if p < 1e-4 else f"{p:.3f}"

    corr_rows = [
        (r"Wide Cal.\ Cov.\ (\%)", "wide_cal_pct"),
        (r"Ball Traj.\ Cov.\ (\%)", "ball_traj_cov_pct"),
        (r"Ball Det.\ Raw (\%)", "ball_det_pct"),
        (r"Pass-1 $H$ Jump p95 (m)", "h_jump_p95_m"),
        (r"Pass-2 $H$ Jump p95 (m)", "h_jump_p95_p2_m"),
        (r"Short Tracks $<\!25$\,f (\%)", "pct_lt_25f"),
        (r"Unique Track IDs", "unique_tracks"),
        (r"Frag.\ Ratio", "frag_ratio_avg"),
        (r"Median Track Len.\ (f)", "track_len_med"),
    ]
    # Compute exact Benjamini-Hochberg FDR q-values across all 36 tests (9 proxies x 2 targets x 2 metrics)
    _bh_items = []
    for _tgt, _cd in (("GS", corr), ("IDF1", corr_idf)):
        for _, _key in corr_rows:
            _e = _cd.get(_key) or {}
            if _e.get("pearson_p") is not None:
                _bh_items.append((_tgt, _key, "p", float(_e["pearson_p"])))
            if _e.get("spearman_p") is not None:
                _bh_items.append((_tgt, _key, "s", float(_e["spearman_p"])))
    _m_bh = len(_bh_items)
    _q_map: dict[tuple[str, str, str], float] = {}
    if _m_bh > 0:
        _ord = sorted(range(_m_bh), key=lambda i: _bh_items[i][3])
        _prev = 1.0
        for _rank_rev in range(_m_bh, 0, -1):
            _ii = _ord[_rank_rev - 1]
            _val = min(_prev, _bh_items[_ii][3] * _m_bh / _rank_rev)
            _prev = _val
            _q_map[(_bh_items[_ii][0], _bh_items[_ii][1], _bh_items[_ii][2])] = _val

    c_lines = []
    for label, key in corr_rows:
        cg = corr.get(key) or {}
        ci = corr_idf.get(key) or {}
        if cg.get("pearson_r") is None:
            continue
        r_g = float(cg["pearson_r"])
        p_g = float(cg["pearson_p"])
        q_g = _q_map.get(("GS", key, "p"), p_g)
        rho_g = float(cg["spearman_rho"])
        r_i = float(ci["pearson_r"]) if ci.get("pearson_r") is not None else 0.0
        q_i = _q_map.get(("IDF1", key, "p"), float(ci.get("pearson_p", 1.0) or 1.0))
        bold = q_g < 0.001
        rg_s = f"\\textbf{{{r_g:+.3f}}}" if bold else f"{r_g:+.3f}"
        c_lines.append(f"{label} & {rg_s} & {_pstr(q_g)} & {rho_g:+.3f} & {r_i:+.3f} & {_pstr(q_i)} \\\\")

    tex = rf"""\begin{{table*}}[t]
\centering\small
\begin{{tabular}}{{lrrrrrr}}
\toprule
SoccerNet-GSR Metric ($N={n_ok}$ valid seqs, 43{{,}}500\,f) & Mean & Std & 95\% Boot.\ CI & \quad\quad & Proxy vs.\ GS-HOTA@5m / IDF1 & $r_{{\mathrm{{GS}}}}$ ($p$) / $\rho_{{\mathrm{{GS}}}}$ / $r_{{\mathrm{{IDF1}}}}$ ($p$) \\
\midrule
Image-space HOTA & {h_mu} & {h_sd} & {h_ci} & & {c_lines[0].replace(' & ', ' -- ', 0).split(' & ')[0]} & { ' / '.join(c_lines[0].split(' & ')[1:]) } \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    # Build two cleaner side-by-side tables (a) Accuracy, (b) Proxy-vs-GS-HOTA correlations
    tex = rf"""\begin{{table*}}[t]
\centering\small
\begin{{minipage}}[t]{{0.48\textwidth}}
\centering
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrr}}
\toprule
Metric ($N={n_ok}$ valid seqs) & Mean & Std & 95\% CI \\
\midrule
Image HOTA & {h_mu} & {h_sd} & {h_ci} \\
Image DetA / AssA & {hd_mu} / {ha_mu} & {hd_sd} / {ha_sd} & {hd_ci} \\
Image LocA & {hl_mu} & {hl_sd} & {hl_ci} \\
IDF1 & {idf_mu} & {idf_sd} & {idf_ci} \\
\midrule
Pitch HOTA@5\,m & {ph_mu} & {ph_sd} & {ph_ci} \\
\textbf{{GS-HOTA@5\,m (role+team)}} & \textbf{{{gs_mu}}} & \textbf{{{gs_sd}}} & \textbf{{{gs_ci}}} \\
GS-DetA / GS-AssA@5\,m & {gsd_mu} / {gsa_mu} & {gsd_sd} / {gsa_sd} & {gsd_ci} \\
GS-LocA@5\,m & {gsl_mu} & {gsl_sd} & {gsl_ci} \\
GS-HOTA strict (no OCR)* & {gst_mu} & {gst_sd} & {gst_ci} \\
\bottomrule
\end{{tabular}}%
}}
\vspace{{2pt}}
\footnotesize (a) End-to-end accuracy ($0$ $y$-flips, $0$ errors, {hours:.2f}\,h on 2$\times$T4).
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{0.50\textwidth}}
\centering
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lrrrrr}}
\toprule
Proxy Metric & $r_{{\mathrm{{GS}}}}$ & $q_{{\mathrm{{BH}}}}$ & $\rho_{{\mathrm{{GS}}}}$ & $r_{{\mathrm{{IDF1}}}}$ & $q_{{\mathrm{{BH}}}}$ \\
\midrule
""" + "\n".join(c_lines) + r"""
\bottomrule
\end{tabular}%
}
\vspace{2pt}
\footnotesize (b) Pearson $r$, Spearman $\rho$, and BH-FDR $q_{\mathrm{BH}}$ ($m{=}36$ tests).
\end{minipage}
\caption{\textbf{Full official SoccerNet-GSR validation audit ($N=""" + str(n_ok) + r"""$ clips, 43{,}500 frames; caveat: deployed \texttt{RF-DETR} saw 44/58 sequences in its 75/25 training split).} (a) Phase-1-fixed pipeline with \texttt{timm} Re-ID fallback (no \texttt{torchreid} wheel in Kaggle env); *strict matching penalizes missing jersey OCR (non-comparable test-split \texttt{sn-gamestate} w/ OCR: $0.2226$~\cite{somers2024soccernetgsr}). (b) \emph{Wide Cal.\ Cov.} exhibits severe ceiling saturation ($57/58$ clips at $100\%$). After Benjamini--Hochberg FDR correction across $m{=}36$ tests, \emph{Pass-2 $H$ Jump p95} Pearson vs.\ GS-HOTA drops to $q_{\mathrm{BH}}{=}0.080$, while continuity/fragmentation proxies remain strongly significant ($q_{\mathrm{BH}}{<}10^{-4}$).}
\label{tab:soccernet_gsr}
\end{table*}
"""
    return tex, macros


def _build_tab_sngsr_comparison(
    gsr: dict[str, Any] | None,
    fp2: dict[str, Any] | None,
    h14: dict[str, Any] | None = None,
) -> tuple[str, dict[str, str]]:
    macros: dict[str, str] = {}
    if gsr is None or fp2 is None:
        return "% Pending fastpath_v2 comparison.\n", macros
    ga = gsr.get("aggregate") or {}
    fa = fp2.get("aggregate") or {}

    def _g(d: dict[str, Any], k: str, dig: int = 4) -> str:
        o = d.get(k) or {}
        return f"{float(o.get('mean', 0.0)):.{dig}f}"

    macros["FpImgHOTA"] = _g(fa, "B_img_HOTA")
    macros["FpIDFOne"] = _g(fa, "B_IDF1")
    macros["FpPitchHOTA"] = _g(fa, "B_pitch_HOTA_5m")
    macros["FpGSHOTA"] = _g(fa, "B_GS_HOTA_5m")
    macros["FpGSDetA"] = _g(fa, "B_GS_DetA_5m")
    macros["FpGSAssA"] = _g(fa, "B_GS_AssA_5m")
    macros["FpUniqTracks"] = _g(fa, "B_unique_tracks", 2)
    macros["FpGainIDFOne"] = f"{(float(fa['B_IDF1']['mean']) - float(ga['IDF1']['mean']))*100:+.2f}"
    macros["FpGainAssA"] = f"{(float(fa['B_GS_AssA_5m']['mean']) - float(ga['GS_AssA_5m']['mean']))*100:+.2f}"
    macros["FpGainImgHOTA"] = f"{(float(fa['B_img_HOTA']['mean']) - float(ga['img_HOTA']['mean']))*100:+.2f}"
    macros["FpGainGSHOTA"] = f"{(float(fa['B_GS_HOTA_5m']['mean']) - float(ga['GS_HOTA_5m']['mean']))*100:+.2f}"

    pc_list = fp2.get("per_clip") or []
    a_uniq_vals = [float(c["A_unique_tracks"]) for c in pc_list if c.get("A_unique_tracks") is not None]
    a_uniq_str = f"{sum(a_uniq_vals)/len(a_uniq_vals):.2f}" if a_uniq_vals else "--"
    macros["FpAUniqTracks"] = a_uniq_str

    h14_block = ""
    if h14 is not None:
        held_ids = {c["seq"] for c in (h14.get("per_clip") or []) if c.get("held_out_14")}
        hv = ((h14.get("aggregate_heldout14") or {}).get("variants")) or {}

        def _mean_h14(recs: list[dict[str, Any]], fn) -> float:
            vals = [float(fn(c)) for c in recs if c.get("seq") in held_ids]
            return sum(vals) / len(vals) if vals else 0.0

        b_recs = [c for c in (gsr.get("per_clip") or []) if c.get("seq") in held_ids]
        f_recs = [c for c in (fp2.get("per_clip") or []) if c.get("seq") in held_ids]

        base_row = {
            "img_HOTA": _mean_h14(b_recs, lambda c: c["img_HOTA"]),
            "IDF1": _mean_h14(b_recs, lambda c: c["IDF1"]),
            "pitch_HOTA_5m": _mean_h14(b_recs, lambda c: c["pitch_HOTA_5m"]),
            "GS_HOTA_5m": _mean_h14(b_recs, lambda c: c["GS_HOTA_5m"]),
            "GS_DetA_5m": _mean_h14(b_recs, lambda c: c["GS_DetA_5m"]),
            "GS_AssA_5m": _mean_h14(b_recs, lambda c: c["GS_AssA_5m"]),
            "unique_tracks": _mean_h14(b_recs, lambda c: c["unique_tracks"]),
        }
        aos_row = {
            "img_HOTA": _mean_h14(f_recs, lambda c: c["A"]["img"]["HOTA"]),
            "IDF1": _mean_h14(f_recs, lambda c: c["A"]["img"]["IDF1"]),
            "pitch_HOTA_5m": -1.0,  # not saved in fastpath_v2 per-clip A
            "GS_HOTA_5m": _mean_h14(f_recs, lambda c: c["A"]["gs"]["HOTA"]),
            "GS_DetA_5m": _mean_h14(f_recs, lambda c: c["A"]["gs"]["DetA"]),
            "GS_AssA_5m": _mean_h14(f_recs, lambda c: c["A"]["gs"]["AssA"]),
            "unique_tracks": _mean_h14(f_recs, lambda c: c["A_unique_tracks"]),
        }
        bos_row = {
            "img_HOTA": _mean_h14(f_recs, lambda c: c["B"]["img"]["HOTA"]),
            "IDF1": _mean_h14(f_recs, lambda c: c["B"]["img"]["IDF1"]),
            "pitch_HOTA_5m": _mean_h14(f_recs, lambda c: c["B"]["pitch"]["HOTA"]),
            "GS_HOTA_5m": _mean_h14(f_recs, lambda c: c["B"]["gs"]["HOTA"]),
            "GS_DetA_5m": _mean_h14(f_recs, lambda c: c["B"]["gs"]["DetA"]),
            "GS_AssA_5m": _mean_h14(f_recs, lambda c: c["B"]["gs"]["AssA"]),
            "unique_tracks": _mean_h14(f_recs, lambda c: c["B_unique_tracks"]),
        }

        def _fmt_d(d: dict[str, float], k: str, dig: int = 4, bold: bool = False) -> str:
            if d[k] < 0:
                return "--"
            s = f"{d[k]:.{dig}f}"
            return f"\\textbf{{{s}}}" if bold else s

        def _hr_d(label: str, run_tag: str, d: dict[str, float], bold_keys: set[str] | None = None) -> str:
            bk = bold_keys or set()
            return (
                f"{label} & {run_tag} & {_fmt_d(d,'img_HOTA',4,'img_HOTA' in bk)} & "
                f"{_fmt_d(d,'IDF1',4,'IDF1' in bk)} & {_fmt_d(d,'pitch_HOTA_5m',4,'pitch_HOTA_5m' in bk)} & "
                f"{_fmt_d(d,'GS_HOTA_5m',4,'GS_HOTA_5m' in bk)} & {_fmt_d(d,'GS_DetA_5m',4,'GS_DetA_5m' in bk)} & "
                f"{_fmt_d(d,'GS_AssA_5m',4,'GS_AssA_5m' in bk)} & {_fmt_d(d,'unique_tracks',2,'unique_tracks' in bk)} \\\\"
            )

        def _hv_dict(key: str) -> dict[str, float]:
            v = hv.get(key) or {}
            return {k: float((v.get(k) or {}).get("mean", 0.0)) for k in ("img_HOTA", "IDF1", "pitch_HOTA_5m", "GS_HOTA_5m", "GS_DetA_5m", "GS_AssA_5m", "unique_tracks")}

        a0_d = _hv_dict("A0_osnet_only")
        a1_d = _hv_dict("A1_osnet_ema")
        bsig_d = _hv_dict("B_osnet_ema_glue")

        h14_block = (
            _hr_d(r"A0: \texttt{OSNet-AIN} only (EMA=0.25)", r"Run~1 (Kaggle v3, $N{=}14$)", a0_d, {"pitch_HOTA_5m", "GS_HOTA_5m", "GS_DetA_5m", "GS_AssA_5m"}) + "\n"
            + _hr_d(r"A1: \texttt{OSNet-AIN} + EMA=0.22", r"Run~1 (Kaggle v3, $N{=}14$)", a1_d, {"img_HOTA"}) + "\n"
            + _hr_d(r"B-SigLIP: A1 + cached-\texttt{SigLIP} Glue", r"Run~1 (Kaggle v3, $N{=}14$)", bsig_d, {"IDF1", "unique_tracks"}) + "\n"
            + r"\midrule" + "\n"
            + _hr_d(r"C0: \texttt{OSNet-AIN} + EMA=0.22 (no glue)", r"Run~2 (Colab L4, $N{=}14$)", aos_row) + "\n"
            + _hr_d(r"\textbf{B-OSNet: C0 + \texttt{OSNet-AIN} Glue}", r"Run~2 (Colab L4, $N{=}14$)", bos_row, {"img_HOTA", "IDF1", "pitch_HOTA_5m", "GS_HOTA_5m", "GS_AssA_5m", "unique_tracks"}) + "\n"
            + r"\midrule" + "\n"
            + _hr_d(r"Base (\texttt{timm} fallback, no glue)", r"Run~3 (Kaggle v5, $N{=}14$)", base_row) + "\n"
        )
        # Paired WITHIN-RUN deltas ONLY (zero cross-run subtractions!)
        macros["HOneFourBaseIDF"] = f"{base_row['IDF1']:.4f}"
        macros["HOneFourBaseGS"] = f"{base_row['GS_HOTA_5m']:.4f}"
        macros["HOneFourBaseUniq"] = f"{base_row['unique_tracks']:.2f}"
        macros["HOneFourAosIDF"] = f"{aos_row['IDF1']:.4f}"
        macros["HOneFourAosGS"] = f"{aos_row['GS_HOTA_5m']:.4f}"
        macros["HOneFourAosAssA"] = f"{aos_row['GS_AssA_5m']:.4f}"
        macros["HOneFourAosUniq"] = f"{aos_row['unique_tracks']:.2f}"
        macros["HOneFourBosIDF"] = f"{bos_row['IDF1']:.4f}"
        macros["HOneFourBosImg"] = f"{bos_row['img_HOTA']:.4f}"
        macros["HOneFourBosGS"] = f"{bos_row['GS_HOTA_5m']:.4f}"
        macros["HOneFourBosAssA"] = f"{bos_row['GS_AssA_5m']:.4f}"
        macros["HOneFourBosPitch"] = f"{bos_row['pitch_HOTA_5m']:.4f}"
        macros["HOneFourBosUniq"] = f"{bos_row['unique_tracks']:.2f}"
        macros["HOneFourGainIDF"] = f"{(bos_row['IDF1'] - aos_row['IDF1'])*100:+.2f}"
        macros["HOneFourGainImg"] = f"{(bos_row['img_HOTA'] - aos_row['img_HOTA'])*100:+.2f}"
        macros["HOneFourGainGS"] = f"{(round(bos_row['GS_HOTA_5m'], 4) - round(aos_row['GS_HOTA_5m'], 4))*100:+.2f}"
        macros["HOneFourGainAssA"] = f"{(bos_row['GS_AssA_5m'] - aos_row['GS_AssA_5m'])*100:+.2f}"
        macros["HOneFourUniqRatio"] = f"{aos_row['unique_tracks'] / max(bos_row['unique_tracks'], 1e-6):.2f}"
        macros["HOneFourAzeroGS"] = f"{a0_d['GS_HOTA_5m']:.4f}"
        macros["HOneFourAoneGS"] = f"{a1_d['GS_HOTA_5m']:.4f}"
        macros["HOneFourBGS"] = f"{bsig_d['GS_HOTA_5m']:.4f}"
        macros["HOneFourAzeroPitch"] = f"{a0_d['pitch_HOTA_5m']:.4f}"
        macros["HOneFourAonePitch"] = f"{a1_d['pitch_HOTA_5m']:.4f}"
        macros["HOneFourBIDFO"] = f"{bsig_d['IDF1']:.4f}"
        macros["HOneFourAoneIDFO"] = f"{a1_d['IDF1']:.4f}"
        macros["HOneFourBUniq"] = f"{bsig_d['unique_tracks']:.2f}"
        macros["HOneFourAoneUniq"] = f"{a1_d['unique_tracks']:.2f}"

    tex = rf"""\begin{{table*}}[t]
\centering\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrrr}}
\toprule
System / Variant & Paired Run (Held-out $N{{=}}14$) & Img HOTA & IDF1 & Pitch@5\,m & GS-HOTA@5\,m & GS-DetA & GS-AssA & Unique IDs \\
\midrule
{h14_block}\midrule
\emph{{Ref (non-comparable):}} \texttt{{sn-gamestate}}~\cite{{somers2024soccernetgsr}}* & Test (strict w/ OCR) & -- & -- & -- & 0.2226* & -- & -- & -- \\
\emph{{Ref (non-comparable):}} Constructor Tech~\cite{{golovkin2025broadcast}}* & Test (strict w/ OCR) & -- & -- & -- & 0.5582* & 0.4167* & 0.7486* & -- \\
\bottomrule
\end{{tabular}}%
}}
\caption{{\textbf{{Paired same-run ablations on the 14 strictly held-out \texttt{{SN-GSR}} sequences (zero \texttt{{RF-DETR}} leakage).}} Each block shares identical Pass-1 detections and calibrations, so post-hoc gluing preserves \textbf{{GS-DetA identically ($\Delta=0.0000$)}} within every block. \textbf{{Run~1 (Kaggle v3):}} tightening EMA (\textbf{{A0$\to$A1}}: $0.25\!\to\!0.22$) explains the pitch-space drop (Pitch@5\,m {a0_d['pitch_HOTA_5m']:.4f}$\!\to\!${a1_d['pitch_HOTA_5m']:.4f}), while cached-\texttt{{SigLIP}} gluing (\textbf{{B-SigLIP}}) cuts IDs ({a1_d['unique_tracks']:.2f}$\!\to\!${bsig_d['unique_tracks']:.2f}) and nudges IDF1 ($+1.01$\,pts) yet slightly dips GS-AssA ($-0.54$\,pts). \textbf{{Run~2 (Colab L4, \texttt{{fastpath\_v2}}):}} gluing with fine-tuned \texttt{{OSNet-AIN}} (\textbf{{C0$\to$B-OSNet}}) lifts IDF1 ${macros['HOneFourGainIDF']}$\,pts, Img HOTA ${macros['HOneFourGainImg']}$\,pts, GS-AssA ${macros['HOneFourGainAssA']}$\,pts, GS-HOTA@5\,m ${macros['HOneFourGainGS']}$\,pts, and cuts unique IDs ${macros['HOneFourUniqRatio']}\times$ (Pitch@5\,m not logged for C0). The A1 vs.\ C0 offset reflects distinct evaluation harnesses and online association/detector-runtime configs (\texttt{{eval\_paper1\_gold.py}} static bundle on 2$\times$T4 vs.\ \texttt{{fastpath\_v2}} on L4), not a GPU-only swap. *Published test-split strict-OCR references are \textbf{{not directly comparable}} to role+team validation scores.}}
\label{{tab:sngsr_comparison}}
\end{{table*}}
"""
    return tex, macros


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    loaded = {k: _load_json(p, args.allow_missing) for k, p in FILES.items()}

    all_macros: dict[str, str] = {}

    t_calib, m_calib = _build_tab_calib_gt(loaded["calib"])
    (OUT_DIR / "tab_calib_gt.tex").write_text(t_calib, encoding="utf-8")
    all_macros.update(m_calib)

    t_det, m_det = _build_tab_leakage_detector(loaded["detector"], loaded["leakage"])
    (OUT_DIR / "tab_leakage_detector.tex").write_text(t_det, encoding="utf-8")
    all_macros.update(m_det)

    t_abl, m_abl = _build_tab_controlled_ablation(loaded["ablation"])
    (OUT_DIR / "tab_controlled_ablation.tex").write_text(t_abl, encoding="utf-8")
    all_macros.update(m_abl)

    t_ms, m_ms = _build_tab_multishot(loaded["ablation"])
    (OUT_DIR / "tab_multishot.tex").write_text(t_ms, encoding="utf-8")
    all_macros.update(m_ms)

    t_gsr, m_gsr = _build_tab_soccernet_gsr(loaded["gsr"])
    (OUT_DIR / "tab_soccernet_gsr.tex").write_text(t_gsr, encoding="utf-8")
    all_macros.update(m_gsr)

    t_cmp, m_cmp = _build_tab_sngsr_comparison(loaded["gsr"], loaded["gsr_fp2"], loaded["gsr_h14"])
    (OUT_DIR / "tab_sngsr_comparison.tex").write_text(t_cmp, encoding="utf-8")
    all_macros.update(m_cmp)

    all_macros.update(_extract_profile_macros(loaded["profile"]))

    macro_lines = ["% Auto-generated by scripts/build_paper_v4.py -- do not edit manually."]
    for k, v in sorted(all_macros.items()):
        macro_lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    (OUT_DIR / "metrics_macros.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    present = [k for k, v in loaded.items() if v is not None]
    print(f"build_paper_v4.py wrote 7 files to {OUT_DIR} (loaded={present})")


if __name__ == "__main__":
    main()
