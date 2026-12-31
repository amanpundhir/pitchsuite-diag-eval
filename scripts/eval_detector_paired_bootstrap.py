"""Paired image-level bootstrap difference tests for detector & ball-fusion policies.

Re-runs the exact same single-pass inference as scripts/eval_detector_wbf_val.py on
ALL 2,996 images of data/processed/yolo_detect/val (seed=42, B=2,000 resamples) and
computes paired bootstrap delta-F1, 95% percentile CIs, and two-sided bootstrap
p-values for Micro F1 (player/ref/ball) and Ball F1 across the key policy pairs.

Writes benchmarks/paper_v4_detector_paired_bootstrap.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pitchsuite.config import load_config
from pitchsuite.vision.detector import EntityDetector, fuse_detections_wbf
from eval_detector_wbf_val import (
    EVAL_CLASSES,
    VAL_IMG_DIR,
    VAL_LBL_DIR,
    _bootstrap_indices,
    _eval_pred_per_class,
    _load_gt_boxes,
    _load_leakage_sets,
    _prf,
)

OUT_PATH = ROOT / "benchmarks" / "paper_v4_detector_paired_bootstrap.json"
N_BOOTSTRAP = 2000
RNG_SEED = 42


def _boot_micro_and_ball_f1(arr: np.ndarray, idx_boot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """arr: (N, 4, 3) [tp, fp, fn]; returns (micro_f1_boot, ball_f1_boot) each shape (B,)."""
    # Micro over EVAL_CLASSES (0=player, 2=ref, 3=ball)
    m = arr[:, list(EVAL_CLASSES), :].sum(axis=1)  # (N, 3)
    tp_m, fp_m, fn_m = m[:, 0].astype(np.float64), m[:, 1].astype(np.float64), m[:, 2].astype(np.float64)
    btp_m = tp_m[idx_boot].sum(axis=1)
    bfp_m = fp_m[idx_boot].sum(axis=1)
    bfn_m = fn_m[idx_boot].sum(axis=1)
    _, _, micro_f1_b = _prf(btp_m, bfp_m, bfn_m)

    b = arr[:, 3, :]  # (N, 3) ball
    tp_b, fp_b, fn_b = b[:, 0].astype(np.float64), b[:, 1].astype(np.float64), b[:, 2].astype(np.float64)
    btp_b = tp_b[idx_boot].sum(axis=1)
    bfp_b = fp_b[idx_boot].sum(axis=1)
    bfn_b = fn_b[idx_boot].sum(axis=1)
    _, _, ball_f1_b = _prf(btp_b, bfp_b, bfn_b)
    return micro_f1_b, ball_f1_b


def _point_f1(arr: np.ndarray) -> tuple[float, float]:
    m = arr[:, list(EVAL_CLASSES), :].sum(axis=(0, 1))
    _, _, mf1 = _prf(float(m[0]), float(m[1]), float(m[2]))
    b = arr[:, 3, :].sum(axis=0)
    _, _, bf1 = _prf(float(b[0]), float(b[1]), float(b[2]))
    return float(mf1), float(bf1)


def _paired_summary(diff_boot: np.ndarray, obs_diff: float) -> dict:
    lo, hi = np.percentile(diff_boot, [2.5, 97.5])
    # Two-sided bootstrap p-value centered at 0: 2 * min(P(diff <= 0), P(diff >= 0))
    p_le = float(np.mean(diff_boot <= 0.0))
    p_ge = float(np.mean(diff_boot >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "delta": round(obs_diff, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "p_two_sided": round(p_two, 4),
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    dcfg = cfg["detector"]

    det_y = EntityDetector(
        weights_path=ROOT / dcfg["weights_path"],
        fallback_weights_path=ROOT / dcfg["fallback_weights_path"],
        pretrained_base=dcfg["pretrained_base"],
        imgsz=int(dcfg["imgsz"]),
        conf=float(dcfg["conf"]),
        ball_conf=float(dcfg["ball_conf"]),
        iou=float(dcfg["iou"]),
        device="cuda:0",
        half=bool(dcfg["half"]),
        max_det=int(dcfg["max_det"]),
        use_field_mask=False,
        architecture="yolo",
        max_ball_px_1080p=120.0,
    )
    det_r = EntityDetector(
        weights_path=ROOT / dcfg["secondary_weights_path"],
        fallback_weights_path=ROOT / dcfg["secondary_fallback_weights_path"],
        pretrained_base=dcfg["pretrained_base"],
        imgsz=int(dcfg["secondary_imgsz"]),
        conf=0.20,
        ball_conf=0.15,
        iou=float(dcfg["iou"]),
        device="cuda:0",
        half=bool(dcfg["half"]),
        max_det=int(dcfg["max_det"]),
        use_field_mask=False,
        architecture="rfdetr_large",
        max_ball_px_1080p=120.0,
    )

    wbf_iou = float(dcfg["wbf_iou_thresh"])
    solo_y = float(dcfg["solo_conf_yolo"])
    solo_r = float(dcfg["solo_conf_rfdetr"])
    max_det = int(dcfg["max_det"])

    all_imgs = sorted(VAL_IMG_DIR.glob("*.jpg")) + sorted(VAL_IMG_DIR.glob("*.png"))
    keys = ["yolo_solo", "rfdetr_solo", "wbf_cap120", "wbf_yolo_solo_ball", "wbf_rf_gate_035", "wbf_rf_gate_050"]
    counts = {k: [] for k in keys}
    img_names: list[str] = []

    t0 = time.time()
    for idx, img_p in enumerate(all_imgs):
        frame = cv2.imread(str(img_p))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        gt_b, gt_c = _load_gt_boxes(VAL_LBL_DIR / f"{img_p.stem}.txt", w, h)
        p_y = det_y.predict_frame(frame, frame_idx=0)
        p_r = det_r.predict_frame(frame, frame_idx=0)

        p_w_120, _ = fuse_detections_wbf(
            p_r, p_y, frame.shape,
            wbf_iou_thresh=wbf_iou, solo_conf_rfdetr=solo_r, solo_conf_yolo=solo_y, max_det=max_det,
            ball_fusion_policy="wbf", max_ball_px_1080p=120.0, ball_min_aspect=0.4, ball_max_aspect=2.5,
        )
        p_w_ysolo, _ = fuse_detections_wbf(
            p_r, p_y, frame.shape,
            wbf_iou_thresh=wbf_iou, solo_conf_rfdetr=solo_r, solo_conf_yolo=solo_y, max_det=max_det,
            ball_fusion_policy="yolo_solo", max_ball_px_1080p=120.0, ball_min_aspect=0.4, ball_max_aspect=2.5,
        )
        p_w_g035, _ = fuse_detections_wbf(
            p_r, p_y, frame.shape,
            wbf_iou_thresh=wbf_iou, solo_conf_rfdetr=solo_r, solo_conf_yolo=solo_y, max_det=max_det,
            ball_fusion_policy="yolo_primary_rf_gate", rf_ball_solo_min_conf=0.35,
            max_ball_px_1080p=120.0, ball_min_aspect=0.4, ball_max_aspect=2.5,
        )
        p_w_g050, _ = fuse_detections_wbf(
            p_r, p_y, frame.shape,
            wbf_iou_thresh=wbf_iou, solo_conf_rfdetr=solo_r, solo_conf_yolo=solo_y, max_det=max_det,
            ball_fusion_policy="yolo_primary_rf_gate", rf_ball_solo_min_conf=0.50,
            max_ball_px_1080p=120.0, ball_min_aspect=0.4, ball_max_aspect=2.5,
        )

        preds = {
            "yolo_solo": p_y,
            "rfdetr_solo": p_r,
            "wbf_cap120": p_w_120,
            "wbf_yolo_solo_ball": p_w_ysolo,
            "wbf_rf_gate_035": p_w_g035,
            "wbf_rf_gate_050": p_w_g050,
        }
        for k, pr in preds.items():
            counts[k].append(_eval_pred_per_class(pr, gt_b, gt_c))
        img_names.append(img_p.name)

        if (idx + 1) % 500 == 0 or (idx + 1) == len(all_imgs):
            print(f"[{idx+1}/{len(all_imgs)}] elapsed={time.time()-t0:.1f}s", flush=True)

    arrs = {k: np.stack(v, axis=0) for k, v in counts.items()}
    n_eval = len(img_names)
    idx_boot = _bootstrap_indices(n_eval, n_boot=N_BOOTSTRAP, seed=RNG_SEED)
    boot_stats = {k: _boot_micro_and_ball_f1(arrs[k], idx_boot) for k in keys}
    pt_stats = {k: _point_f1(arrs[k]) for k in keys}

    pairs = [
        ("wbf_rf_gate_050", "wbf_rf_gate_035"),
        ("wbf_rf_gate_050", "wbf_yolo_solo_ball"),
        ("wbf_rf_gate_035", "wbf_yolo_solo_ball"),
        ("wbf_rf_gate_050", "wbf_cap120"),
        ("wbf_rf_gate_050", "rfdetr_solo"),
        ("wbf_rf_gate_050", "yolo_solo"),
        ("yolo_solo", "wbf_rf_gate_050"),
        ("yolo_solo", "rfdetr_solo"),
        ("rfdetr_solo", "yolo_solo"),
    ]
    results_full = {}
    for a, b in pairs:
        dm = boot_stats[a][0] - boot_stats[b][0]
        db = boot_stats[a][1] - boot_stats[b][1]
        results_full[f"{a}_minus_{b}"] = {
            "micro_f1": _paired_summary(dm, pt_stats[a][0] - pt_stats[b][0]),
            "ball_f1": _paired_summary(db, pt_stats[a][1] - pt_stats[b][1]),
        }

    out = {
        "n_images": n_eval,
        "bootstrap_resamples": N_BOOTSTRAP,
        "bootstrap_seed": RNG_SEED,
        "elapsed_s": round(time.time() - t0, 2),
        "point_f1": {k: {"micro_f1": round(v[0], 5), "ball_f1": round(v[1], 5)} for k, v in pt_stats.items()},
        "paired_differences": results_full,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_PATH} ({OUT_PATH.stat().st_size} B)")
    for name, val in results_full.items():
        print(f"  {name}: micro={val['micro_f1']} | ball={val['ball_f1']}")


if __name__ == "__main__":
    main()
