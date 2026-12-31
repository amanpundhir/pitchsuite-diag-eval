"""Proper null-based paired tests for detector & ball-fusion policies (N=2,996).

Computes, for every key policy pair on ALL 2,996 validation images:
  - Exact point delta (3-class Micro F1 excl. GK FPs, 4-class Micro F1 incl. GK FPs, Ball F1)
  - Paired image-level bootstrap 95% percentile CI (B=10,000, seed=42)
  - Paired image-level swap permutation test p-value (B=10,000, seed=42):
    under H0 (policies A and B are exchangeable per image), randomly swaps
    (tp,fp,fn)_A <-> (tp,fp,fn)_B on each image with p=0.5, computing
    two-sided p = (count(|d*| >= |d_obs|) + 1) / (B + 1).
  - Also reports null-centered bootstrap p-value: (count(|b - d_obs| >= |d_obs|) + 1) / (B + 1).
  - Saves compact per-image integer count arrays (N, 4, 3) to
    benchmarks/paper_v5_detector_per_image.npz for CPU-only reproducibility.

Outputs: benchmarks/paper_v5_detector_paired_null_tests.json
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

from eval_detector_wbf_val import (
    EVAL_CLASSES,
    VAL_IMG_DIR,
    VAL_LBL_DIR,
    _eval_pred_per_class,
    _load_gt_boxes,
    _prf,
)
from pitchsuite.config import load_config
from pitchsuite.vision.detector import EntityDetector, fuse_detections_wbf

OUT_JSON = ROOT / "benchmarks" / "paper_v5_detector_paired_null_tests.json"
OUT_NPZ = ROOT / "benchmarks" / "paper_v5_detector_per_image.npz"
B_TEST = 10000
SEED = 42


def _extract_tpfpfn(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (m3, m4, ball), each shape (N, 3) of float64 [tp, fp, fn]."""
    m3 = arr[:, list(EVAL_CLASSES), :].sum(axis=1).astype(np.float64)
    # 4-class Micro F1 (0 GT GK boxes -> GK TP=0, FN=0, adds GK FP only)
    gk_fp = arr[:, 1, 1].astype(np.float64)
    m4 = m3.copy()
    m4[:, 1] += gk_fp
    ball = arr[:, 3, :].astype(np.float64)
    return m3, m4, ball


def _f1_from_totals(t: np.ndarray) -> np.ndarray | float:
    return _prf(t[..., 0], t[..., 1], t[..., 2])[2]


def _paired_null_tests(
    a: np.ndarray, b: np.ndarray, B: int = B_TEST, seed: int = SEED
) -> dict:
    """a, b: shape (N, 3) [tp, fp, fn] per image."""
    n = a.shape[0]
    ta = a.sum(axis=0)
    tb = b.sum(axis=0)
    f1_a = float(_f1_from_totals(ta))
    f1_b = float(_f1_from_totals(tb))
    obs = f1_a - f1_b

    # Only images where a and b differ contribute to permutation variation
    diff_mask = np.any(a != b, axis=1)
    n_diff = int(np.sum(diff_mask))

    if n_diff == 0:
        return {
            "f1_a": round(f1_a, 5),
            "f1_b": round(f1_b, 5),
            "delta": 0.0,
            "n_images_differ": 0,
            "ci95_boot": [0.0, 0.0],
            "p_perm_two_sided": 1.0,
            "p_boot_null_two_sided": 1.0,
        }

    # 1. Exact paired swap permutation test (vectorized over chunks)
    # Let S_fix = sum_{i not diff} (a_i + b_i), and for diff images swap between a_i and b_i.
    # sum_a* = sum_a_fix + sum_{diff}(s*b + (1-s)*a) = sum_a_base + sum_{diff} s*(b - a)
    # sum_b* = sum_b_base - sum_{diff} s*(b - a)
    delta_mat = b[diff_mask] - a[diff_mask]  # (n_diff, 3)
    rng_p = np.random.default_rng(seed)
    chunk = 1000
    ge_perm = 0
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        swaps = rng_p.integers(0, 2, size=(m, n_diff)).astype(np.float64)
        shift = swaps @ delta_mat  # (m, 3)
        sa = ta[None, :] + shift
        sb = tb[None, :] - shift
        d_perm = _f1_from_totals(sa) - _f1_from_totals(sb)
        ge_perm += int(np.sum(np.abs(d_perm) >= abs(obs) - 1e-15))
    p_perm = (ge_perm + 1) / (B + 1)

    # 2. Paired bootstrap CI + null-centered bootstrap p-value
    rng_b = np.random.default_rng(seed + 1)
    d_boot = np.empty(B, dtype=np.float64)
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        idx = rng_b.integers(0, n, size=(m, n))
        # Use bincount-equivalent via matrix multiply? Too big; loop inside chunk or use weights
        # Multinomial weights: fast and exact!
        sa = np.empty((m, 3), dtype=np.float64)
        sb = np.empty((m, 3), dtype=np.float64)
        for j in range(m):
            ii = idx[j]
            sa[j] = a[ii].sum(axis=0)
            sb[j] = b[ii].sum(axis=0)
        d_boot[start : start + m] = _f1_from_totals(sa) - _f1_from_totals(sb)
    lo, hi = np.percentile(d_boot, [2.5, 97.5])
    p_boot_null = (int(np.sum(np.abs(d_boot - obs) >= abs(obs) - 1e-15)) + 1) / (B + 1)

    return {
        "f1_a": round(f1_a, 5),
        "f1_b": round(f1_b, 5),
        "delta": round(obs, 5),
        "n_images_differ": n_diff,
        "ci95_boot": [round(float(lo), 5), round(float(hi), 5)],
        "p_perm_two_sided": float(p_perm),
        "p_boot_null_two_sided": float(p_boot_null),
    }


def main() -> None:
    keys = [
        "yolo_solo",
        "rfdetr_solo",
        "wbf_old_cap40",
        "wbf_cap120",
        "wbf_yolo_solo_ball",
        "wbf_rf_gate_035",
        "wbf_rf_gate_050",
    ]
    if OUT_NPZ.exists():
        print(f"Loading cached per-image counts from {OUT_NPZ}")
        data = np.load(OUT_NPZ)
        arrs = {k: data[k] for k in keys}
        n_eval = int(arrs[keys[0]].shape[0])
        t0 = time.time()
    else:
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

            p_w_40, _ = fuse_detections_wbf(
                p_r, p_y, frame.shape,
                wbf_iou_thresh=wbf_iou, solo_conf_rfdetr=solo_r, solo_conf_yolo=solo_y, max_det=max_det,
                ball_fusion_policy="wbf", max_ball_px_1080p=40.0, ball_min_aspect=0.0, ball_max_aspect=100.0,
            )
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
                "wbf_old_cap40": p_w_40,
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

        arrs = {k: np.stack(v, axis=0).astype(np.int16) for k, v in counts.items()}
        np.savez_compressed(OUT_NPZ, img_names=np.array(img_names), **arrs)
        n_eval = len(img_names)
        print(f"SAVED {OUT_NPZ} ({OUT_NPZ.stat().st_size} B)")

    mats = {k: _extract_tpfpfn(arrs[k]) for k in keys}
    pairs = [
        ("wbf_rf_gate_050", "wbf_rf_gate_035"),
        ("wbf_rf_gate_050", "wbf_yolo_solo_ball"),
        ("wbf_rf_gate_035", "wbf_yolo_solo_ball"),
        ("wbf_rf_gate_050", "wbf_cap120"),
        ("wbf_cap120", "wbf_old_cap40"),
        ("wbf_rf_gate_050", "rfdetr_solo"),
        ("wbf_rf_gate_050", "yolo_solo"),
        ("rfdetr_solo", "yolo_solo"),
    ]
    results = {}
    for a, b in pairs:
        ma3, ma4, ba = mats[a]
        mb3, mb4, bb = mats[b]
        results[f"{a}_minus_{b}"] = {
            "micro_f1_3cls": _paired_null_tests(ma3, mb3),
            "micro_f1_4cls": _paired_null_tests(ma4, mb4),
            "ball_f1": _paired_null_tests(ba, bb),
        }

    out = {
        "n_images": n_eval,
        "resamples": B_TEST,
        "seed": SEED,
        "test_descriptions": {
            "p_perm_two_sided": "Paired image-level swap permutation test: randomly exchanges (TP,FP,FN)_A and (TP,FP,FN)_B per image with p=0.5; p=(count(|d*|>=|d_obs|)+1)/(B+1).",
            "p_boot_null_two_sided": "Null-centered paired bootstrap test: p=(count(|b-d_obs|>=|d_obs|)+1)/(B+1).",
            "ci95_boot": "Paired image-level percentile bootstrap 95% CI (B=10,000).",
        },
        "point_f1": {
            k: {
                "micro_f1_3cls": round(float(_f1_from_totals(mats[k][0].sum(axis=0))), 5),
                "micro_f1_4cls": round(float(_f1_from_totals(mats[k][1].sum(axis=0))), 5),
                "ball_f1": round(float(_f1_from_totals(mats[k][2].sum(axis=0))), 5),
            }
            for k in keys
        },
        "paired_tests": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED {OUT_JSON} ({time.time()-t0:.1f}s)")
    for name, val in results.items():
        m3, m4, bf = val["micro_f1_3cls"], val["micro_f1_4cls"], val["ball_f1"]
        print(
            f"  {name}:\n"
            f"    3cls={m3['delta']:+.5f} {m3['ci95_boot']} p_perm={m3['p_perm_two_sided']:.4g} p_bnull={m3['p_boot_null_two_sided']:.4g}\n"
            f"    4cls={m4['delta']:+.5f} {m4['ci95_boot']} p_perm={m4['p_perm_two_sided']:.4g} p_bnull={m4['p_boot_null_two_sided']:.4g}\n"
            f"    ball={bf['delta']:+.5f} {bf['ci95_boot']} p_perm={bf['p_perm_two_sided']:.4g} p_bnull={bf['p_boot_null_two_sided']:.4g}"
        )


if __name__ == "__main__":
    main()
