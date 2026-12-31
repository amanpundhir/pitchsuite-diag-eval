"""Matched-image, rejected-subset, and risk-coverage audit for PnLCalib + Geom Gate.

Runs deployed PnLCalib (per-image reset_shot()) across ALL 3,137 valid
SoccerNet-Calibration test images and records per-image geometric diagnostics
(min_scale, max_cond, fov_area, anchor envelope) so we can evaluate:
  1. Exact matched-image comparison on the images accepted by BOTH Raw and Gated.
  2. Exact error distribution of the images accepted by Raw but rejected by Gated.
  3. Which exact gate condition rejected each frame.
  4. Risk-coverage curve sweeping gate strictness (conditional mean/p95/Acc@5/JaC@5
     and unconditional CR x Acc@5).
  5. Paired image-level bootstrap comparison (B=2,000, seed=42) on unconditional CR x Acc@5.

Outputs: benchmarks/paper_v5_calib_risk_coverage.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_soccernet_calib_gt as ecg  # noqa: E402
from pitchsuite.config import load_config  # noqa: E402
from pitchsuite.vision.calibration import (  # noqa: E402
    compute_camera_fov_polygon,
    is_geometrically_valid_broadcast_homography,
    polygon_area,
)
from pitchsuite.vision.pnlcalib_official import OfficialPnLCalibrator  # noqa: E402

OUT_PATH = ROOT / "benchmarks" / "paper_v5_calib_risk_coverage.json"
CACHE_PATH = ROOT / "benchmarks" / "paper_v5_calib_per_image.json"


def _diagnose_geom_gate(
    H_i2p: np.ndarray, image_width: int, image_height: int
) -> dict[str, Any]:
    """Return exact continuous geometric-gate quantities + rejection reason."""
    info: dict[str, Any] = {
        "env_ok": False,
        "gate_pass": False,
        "fail_reason": "invalid_matrix",
        "min_scale": 0.0,
        "dx_x": 0.0,
        "dy_y": 0.0,
        "max_cond": 1e9,
        "fov_area": 0.0,
        "det_j": 0.0,
    }
    if H_i2p is None:
        return info
    arr = np.asarray(H_i2p, dtype=np.float64)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)) or abs(float(np.linalg.det(arr))) < 1e-12:
        return info

    w_img = float(max(1, image_width))
    h_img = float(max(1, image_height))
    center_px = np.array([[[0.5 * w_img, 0.5 * h_img]]], dtype=np.float64)
    p_curr = cv2.perspectiveTransform(center_px, arr)[0, 0]
    env_ok = bool(
        np.all(np.isfinite(p_curr))
        and -15.0 <= float(p_curr[0]) <= 120.0
        and -15.0 <= float(p_curr[1]) <= 83.0
    )
    info["env_ok"] = env_ok
    info["gate_pass"] = bool(
        env_ok and is_geometrically_valid_broadcast_homography(arr, image_width, image_height)
    )

    cx, cy = 0.5 * w_img, 0.72 * h_img
    H = arr.copy()
    w_anchor = float(H[2, 0] * cx + H[2, 1] * cy + H[2, 2])
    if not np.isfinite(w_anchor) or abs(w_anchor) < 1e-9:
        info["fail_reason"] = "w_anchor_zero"
        return info
    if w_anchor < 0.0:
        H = -H

    def _proj(px: float, py: float):
        wv = float(H[2, 0] * px + H[2, 1] * py + H[2, 2])
        if not np.isfinite(wv) or wv <= 1e-5:
            return None
        xm = float((H[0, 0] * px + H[0, 1] * py + H[0, 2]) / wv)
        ym = float((H[1, 0] * px + H[1, 1] * py + H[1, 2]) / wv)
        if not (np.isfinite(xm) and np.isfinite(ym)):
            return None
        return xm, ym, wv

    w_ref = float(H[2, 0] * cx + H[2, 1] * cy + H[2, 2])
    xs_grid = (0.15 * w_img, 0.50 * w_img, 0.85 * w_img)
    ys_grid = (0.55 * h_img, 0.72 * h_img, 0.90 * h_img)
    grid_pts: list[list[tuple[float, float]]] = []
    fail_grid = None
    for py in ys_grid:
        row_pts = []
        for px in xs_grid:
            res = _proj(px, py)
            if res is None:
                fail_grid = "horizon_proj"
                break
            xm, ym, wv = res
            if wv < 0.08 * w_ref:
                fail_grid = "horizon_w_ratio"
                break
            if not (-65.0 <= xm <= 170.0 and -45.0 <= ym <= 113.0):
                fail_grid = "grid_out_of_bounds"
                break
            row_pts.append((xm, ym))
        if fail_grid is not None:
            break
        grid_pts.append(row_pts)

    mono_ok = True
    anchor_ok = True
    if fail_grid is None:
        for r in range(3):
            if not (grid_pts[r][1][0] > grid_pts[r][0][0] + 1.0 and grid_pts[r][2][0] > grid_pts[r][1][0] + 1.0):
                mono_ok = False
        for c in range(3):
            if not (grid_pts[1][c][1] > grid_pts[0][c][1] + 0.5 and grid_pts[2][c][1] > grid_pts[1][c][1] + 0.5):
                mono_ok = False
        ap = grid_pts[1][1]
        if not (-15.0 <= ap[0] <= 120.0 and -15.0 <= ap[1] <= 83.0):
            anchor_ok = False

    half_span = 50.0
    p_l = _proj(cx - half_span, cy)
    p_r = _proj(cx + half_span, cy)
    p_u = _proj(cx, cy - half_span)
    p_d = _proj(cx, cy + half_span)
    if p_l and p_r and p_u and p_d:
        dx_x = p_r[0] - p_l[0]
        dy_x = p_r[1] - p_l[1]
        dx_y = p_d[0] - p_u[0]
        dy_y = p_d[1] - p_u[1]
        info["dx_x"] = round(float(dx_x), 4)
        info["dy_y"] = round(float(dy_y), 4)
        info["min_scale"] = round(float(min(dx_x, dy_y)), 4)
        jac = np.array([[dx_x, dx_y], [dy_x, dy_y]], dtype=np.float64)
        det_j = float(jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0])
        info["det_j"] = round(det_j, 4)
        try:
            svals = np.linalg.svd(jac, compute_uv=False)
            info["max_cond"] = round(float(svals[0] / max(float(svals[1]), 1e-6)), 4)
        except np.linalg.LinAlgError:
            info["max_cond"] = 1e9
    try:
        fov = compute_camera_fov_polygon(H, image_width=image_width, image_height=image_height)
        info["fov_area"] = round(float(polygon_area(fov)) if len(fov) >= 3 else 0.0, 2)
    except Exception:
        info["fov_area"] = 0.0

    # Priority order matching is_geometrically_valid_broadcast_homography + env_ok
    if fail_grid is not None:
        info["fail_reason"] = fail_grid
    elif not mono_ok:
        info["fail_reason"] = "axis_inversion_or_collapse"
    elif not anchor_ok:
        info["fail_reason"] = "anchor_out_of_bounds"
    elif not (0.40 <= info["dx_x"] <= 24.0):
        info["fail_reason"] = "scale_dx_bounds"
    elif not (0.40 <= info["dy_y"] <= 38.0):
        info["fail_reason"] = "scale_dy_bounds"
    elif not np.isfinite(info["det_j"]) or info["det_j"] <= 0.0:
        info["fail_reason"] = "det_j_nonpositive"
    elif info["max_cond"] > 16.0:
        info["fail_reason"] = "cond_svd_gt_16"
    elif info["fov_area"] < 80.0:
        info["fail_reason"] = "fov_lt_80"
    elif not env_ok:
        info["fail_reason"] = "center_env_out_of_bounds"
    else:
        info["fail_reason"] = "pass"
    return info


def _summarize_subset(rows: list[dict[str, Any]], total_n: int = 3137) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "cr_pct": 0.0}
    med_errs = np.array([r["img_med_err_m"] for r in rows], dtype=np.float64)
    mean_errs = np.array([r["img_mean_err_m"] for r in rows], dtype=np.float64)
    n_pts = np.array([r["n_pts"] for r in rows], dtype=np.float64)
    sum_errs = np.array([r["sum_err_m"] for r in rows], dtype=np.float64)
    hits_2m = np.array([r["hits_2m"] for r in rows], dtype=np.float64)
    accs = np.array([r["sn_g_acc_5"] for r in rows], dtype=np.float64)
    tp = sum(r["sn_g_tp_5"] for r in rows)
    fp = sum(r["sn_g_fp_5"] for r in rows)
    fn = sum(r["sn_g_fn_5"] for r in rows)
    flips = sum(1 for r in rows if r["flipped_meter"])
    total_pts = max(float(n_pts.sum()), 1.0)
    pooled_mean = float(sum_errs.sum() / total_pts)
    acc5 = 100.0 * float(accs.mean())
    jac5 = 100.0 * float(tp / max(tp + fp + fn, 1.0))
    cr = 100.0 * n / max(total_n, 1)
    # Image-level cluster bootstrap CIs (B=2000, seed=42)
    rng = np.random.default_rng(42)
    b_med, b_mean, b_acc5 = [], [], []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        b_med.append(float(np.median(med_errs[idx])))
        b_mean.append(float(sum_errs[idx].sum() / max(float(n_pts[idx].sum()), 1.0)))
        b_acc5.append(100.0 * float(accs[idx].mean()))
    return {
        "n": n,
        "cr_pct": round(cr, 2),
        "n_pts": int(total_pts),
        "img_med_of_meds_m": round(float(np.median(med_errs)), 3),
        "img_med_of_meds_ci95_m": [round(float(np.percentile(b_med, 2.5)), 3), round(float(np.percentile(b_med, 97.5)), 3)],
        "img_p95_of_meds_m": round(float(np.percentile(med_errs, 95)), 3),
        "img_max_med_err_m": round(float(np.max(med_errs)), 3),
        "pooled_mean_err_m": round(pooled_mean, 3),
        "pooled_mean_ci95_m": [round(float(np.percentile(b_mean, 2.5)), 3), round(float(np.percentile(b_mean, 97.5)), 3)],
        "acc_2m_pct": round(100.0 * float(hits_2m.sum() / total_pts), 2),
        "n_img_med_gt_2m": int(np.sum(med_errs > 2.0)),
        "n_img_med_gt_5m": int(np.sum(med_errs > 5.0)),
        "n_img_med_gt_10m": int(np.sum(med_errs > 10.0)),
        "sn_g_acc_5_pct": round(acc5, 2),
        "sn_g_acc_5_ci95_pct": [round(float(np.percentile(b_acc5, 2.5)), 2), round(float(np.percentile(b_acc5, 97.5)), 2)],
        "sn_g_jac_5_micro_pct": round(jac5, 2),
        "uncond_cr_x_acc5_pct": round(cr * acc5 / 100.0, 2),
        "tp": int(round(tp)),
        "fp": int(round(fp)),
        "fn": int(round(fn)),
        "n_flipped_180_meter": int(flips),
    }


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cal_cfg = cfg["calibration"]
    cal = OfficialPnLCalibrator(
        kp_weights_path=ROOT / cal_cfg["pnl_kp_weights"],
        lines_weights_path=ROOT / cal_cfg["pnl_lines_weights"],
        kp_threshold=float(cal_cfg.get("pnl_kp_threshold", 0.3434)),
        kp_threshold_fallback=float(cal_cfg.get("pnl_kp_threshold_fallback", 0.20)),
        line_threshold=float(cal_cfg.get("pnl_line_threshold", 0.7867)),
        pnl_refine=False,
        device="cuda:0",
    )

    all_jsons_raw = sorted(ecg.TEST_DIR.glob("*.json"))
    img_jsons = [p for p in all_jsons_raw if p.name not in ecg.META_JSON_NAMES]
    match_info_path = ecg.TEST_DIR / "match_info.json"
    match_info = json.loads(match_info_path.read_text(encoding="utf-8")) if match_info_path.exists() else {}

    t0 = time.time()
    records: list[dict[str, Any]] = []
    for idx, jp in enumerate(img_jsons):
        ip = jp.with_suffix(".jpg")
        if not ip.exists():
            continue
        frame = cv2.imread(str(ip))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        ann = json.loads(jp.read_text(encoding="utf-8"))
        ann_ground = {k: v for k, v in ann.items() if k in ecg.GROUND_CLASSES}
        if not any(k in ecg.PITCH_SEGMENTS for k in ann_ground.keys()):
            continue

        mi = match_info.get(ip.name, {})
        is_replay = (mi.get("ms_time") != mi.get("replay_time")) if ("ms_time" in mi and "replay_time" in mi) else None
        is_main = ecg._is_main_wide_view(ann)

        cal.reset_shot()
        res = cal.calibrate_frame(frame, frame_idx=0, apply_geom_gate=False)
        H = res.homography

        rec: dict[str, Any] = {
            "filename": ip.name,
            "is_replay": is_replay,
            "is_main_wide": is_main,
            "num_kp": int(res.num_keypoints_visible),
            "valid_raw": False,
            "valid_gated": False,
        }
        if H is not None and np.all(np.isfinite(H)):
            err_best, _err_unflip, flipped_m = ecg._line_errors_for_homography(H, ann, w, h)
            if err_best:
                arr = np.asarray(err_best, dtype=np.float64)
                diag = _diagnose_geom_gate(H, w, h)
                pred_polys = ecg._project_ground_polylines_from_H(H, w, h, ecg.EVAL_W, ecg.EVAL_H)
                gt_g_scaled = ecg.scale_points(ann_ground, ecg.EVAL_W, ecg.EVAL_H)
                acc_g, _, cm_g, fl_g = ecg._eval_sn_official(pred_polys, gt_g_scaled, 5)
                rec.update(
                    {
                        "valid_raw": True,
                        "valid_gated": bool(diag["gate_pass"]),
                        "fail_reason": diag["fail_reason"],
                        "min_scale": diag["min_scale"],
                        "dx_x": diag["dx_x"],
                        "dy_y": diag["dy_y"],
                        "max_cond": diag["max_cond"],
                        "fov_area": diag["fov_area"],
                        "det_j": diag["det_j"],
                        "flipped_meter": bool(flipped_m),
                        "n_pts": int(arr.size),
                        "sum_err_m": round(float(arr.sum()), 4),
                        "img_med_err_m": round(float(np.median(arr)), 4),
                        "img_mean_err_m": round(float(np.mean(arr)), 4),
                        "img_p95_err_m": round(float(np.percentile(arr, 95)), 4),
                        "hits_2m": int(np.sum(arr <= 2.0)),
                        "sn_g_acc_5": round(float(acc_g), 6),
                        "sn_g_tp_5": int(round(float(cm_g[0, 0]))),
                        "sn_g_fp_5": int(round(float(cm_g[0, 1]))),
                        "sn_g_fn_5": int(round(float(cm_g[1, 0]))),
                        "sn_g_flip_5": bool(fl_g),
                    }
                )
        records.append(rec)
        if (idx + 1) % 300 == 0 or (idx + 1) == len(img_jsons):
            el = time.time() - t0
            print(f"  [{idx+1}/{len(img_jsons)}] elapsed={el:.1f}s ({1000*el/(idx+1):.1f} ms/img)", flush=True)

    CACHE_PATH.write_text(json.dumps(records), encoding="utf-8")

    total_n = len(records)
    raw_rows = [r for r in records if r["valid_raw"]]
    gated_rows = [r for r in records if r["valid_gated"]]
    rejected_rows = [r for r in raw_rows if not r["valid_gated"]]

    # Breakdown of rejection reasons
    reason_stats: dict[str, dict[str, Any]] = {}
    for reason in sorted(set(r["fail_reason"] for r in rejected_rows)):
        sub = [r for r in rejected_rows if r["fail_reason"] == reason]
        meds = [r["img_med_err_m"] for r in sub]
        reason_stats[reason] = {
            "count": len(sub),
            "median_of_med_err_m": round(float(np.median(meds)), 3),
            "mean_of_med_err_m": round(float(np.mean(meds)), 3),
            "n_gt_5m": int(sum(1 for m in meds if m > 5.0)),
            "n_replay": int(sum(1 for r in sub if r["is_replay"] is True)),
        }

    # Risk-coverage curve via strictness sweep (num_kp threshold + cond/fov sweep on gated)
    curve_kp: list[dict[str, Any]] = []
    for k_thr in [0, 4, 5, 6, 8, 10, 12, 14, 16, 18]:
        sub = [r for r in raw_rows if r["num_kp"] >= k_thr]
        if len(sub) < 50:
            continue
        s = _summarize_subset(sub, total_n=total_n)
        s["threshold"] = f"kp>={k_thr}"
        curve_kp.append(s)

    curve_gated_cond: list[dict[str, Any]] = []
    for c_thr in [4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0]:
        sub = [r for r in gated_rows if r["max_cond"] <= c_thr]
        if len(sub) < 50:
            continue
        s = _summarize_subset(sub, total_n=total_n)
        s["threshold"] = f"cond<={c_thr}"
        curve_gated_cond.append(s)

    # Also sweep FOV area on raw (excluding non-positive det/axis inversions? No, pure FOV threshold on raw)
    curve_fov: list[dict[str, Any]] = []
    for f_thr in [0.0, 80.0, 200.0, 400.0, 600.0, 800.0, 1200.0, 1800.0, 2500.0]:
        sub = [r for r in gated_rows if r["fov_area"] >= f_thr]
        if len(sub) < 50:
            continue
        s = _summarize_subset(sub, total_n=total_n)
        s["threshold"] = f"fov>={int(f_thr)}"
        curve_fov.append(s)

    # Paired bootstrap on ALL 3,137 images for unconditional CR x Acc@5 (gated - raw)
    raw_full_acc = np.array([r["sn_g_acc_5"] if r["valid_raw"] else 0.0 for r in records], dtype=np.float64)
    gat_full_acc = np.array([r["sn_g_acc_5"] if r["valid_gated"] else 0.0 for r in records], dtype=np.float64)
    diff_full = gat_full_acc - raw_full_acc
    rng = np.random.default_rng(42)
    b_diff = np.array([np.mean(rng.choice(diff_full, size=total_n, replace=True)) for _ in range(2000)])
    # Also exact paired mean difference in FP / image on Z=0 lines
    p_two = float(2.0 * min(np.mean(b_diff <= 0.0), np.mean(b_diff >= 0.0)))

    out = {
        "n_total_images": total_n,
        "elapsed_s": round(time.time() - t0, 2),
        "raw_all": _summarize_subset(raw_rows, total_n=total_n),
        "gated_matched": _summarize_subset(gated_rows, total_n=total_n),
        "rejected_only": _summarize_subset(rejected_rows, total_n=total_n),
        "rejected_by_reason": reason_stats,
        "paired_uncond_cr_x_acc5_gated_minus_raw": {
            "delta_pct_pts": round(100.0 * float(diff_full.mean()), 3),
            "ci95_pct_pts": [round(100.0 * float(np.percentile(b_diff, 2.5)), 3), round(100.0 * float(np.percentile(b_diff, 97.5)), 3)],
            "p_two_sided_bound": max(p_two, 1.0 / 2001.0),
            "n_images_changed": int(len(rejected_rows)),
        },
        "risk_coverage_raw_kp": curve_kp,
        "risk_coverage_gated_cond": curve_gated_cond,
        "risk_coverage_gated_fov": curve_fov,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED: {OUT_PATH} ({time.time()-t0:.1f}s)")
    print("  raw_all      :", {k: out["raw_all"][k] for k in ("n", "cr_pct", "pooled_mean_err_m", "img_med_of_meds_m", "sn_g_acc_5_pct", "sn_g_jac_5_micro_pct", "uncond_cr_x_acc5_pct")})
    print("  gated_matched:", {k: out["gated_matched"][k] for k in ("n", "cr_pct", "pooled_mean_err_m", "img_med_of_meds_m", "sn_g_acc_5_pct", "sn_g_jac_5_micro_pct", "uncond_cr_x_acc5_pct")})
    print("  rejected_only:", {k: out["rejected_only"][k] for k in ("n", "cr_pct", "pooled_mean_err_m", "img_med_of_meds_m", "img_p95_of_meds_m", "img_max_med_err_m", "sn_g_acc_5_pct", "n_img_med_gt_5m", "n_img_med_gt_10m")})
    print("  rejected_by_reason:", json.dumps(reason_stats, indent=2))
    print("  paired uncond CRxAcc@5 (gated-raw):", out["paired_uncond_cr_x_acc5_gated_minus_raw"])


if __name__ == "__main__":
    main()
