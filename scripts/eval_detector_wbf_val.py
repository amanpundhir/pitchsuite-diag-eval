"""Full zero-subsampling detector & ball-fusion evaluation on ALL 2,996 val images.

Evaluates YOLO26 TRT (1024) solo, RF-DETR-L TRT (704) solo, WBF (isolating old 40px
cap vs fixed 120px cap + aspect check), and all 6 ball-fusion policies on the EXACT
same 2,996 images of data/processed/yolo_detect/val in a SINGLE GPU pass (zero
redundant inference).

Computes exact IoU@0.50 per-class (player, referee, ball; notes 0 local GK GT boxes)
Precision/Recall/F1 + Micro F1 with 1,000 image-level bootstrap 95% CIs (seed=42).
Also reports clean de-duplicated metrics excluding the 16 exact SHA256 train-overlap
images and the 101 dHash<=4 near-duplicate images if leakage lists are provided.

Writes benchmarks/paper_v4_detector_full.json.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pitchsuite.config import load_config
from pitchsuite.vision.detector import (
    CLASS_BALL,
    EntityDetector,
    FrameDetections,
    fuse_detections_wbf,
)

ROOT = Path(__file__).resolve().parents[1]
VAL_IMG_DIR = ROOT / "data" / "processed" / "yolo_detect" / "val" / "images"
VAL_LBL_DIR = ROOT / "data" / "processed" / "yolo_detect" / "val" / "labels"
LEAKAGE_JSON = ROOT / "benchmarks" / "paper_v4_leakage_audit.json"
OUT_PATH = ROOT / "benchmarks" / "paper_v4_detector_full.json"

CLASS_NAMES = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
EVAL_CLASSES = (0, 2, 3)  # GK has 0 GT locally; still tracked in counts for transparency
N_BOOTSTRAP = 1000
RNG_SEED = 42


def _load_gt_boxes(lbl_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    if not lbl_path.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    boxes = []
    clss = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        boxes.append([(xc - 0.5 * bw) * w, (yc - 0.5 * bh) * h, (xc + 0.5 * bw) * w, (yc + 0.5 * bh) * h])
        clss.append(cid)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    return np.asarray(boxes, dtype=np.float32), np.asarray(clss, dtype=np.int32)


def _match_iou(pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_thr: float = 0.5) -> tuple[int, int, int]:
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0
    matched_gt = set()
    tp = 0
    for pb in pred_boxes:
        best_iou = 0.0
        best_j = -1
        px1, py1, px2, py2 = float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3])
        area_p = max(0.0, px2 - px1) * max(0.0, py2 - py1)
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            gx1, gy1, gx2, gy2 = float(gb[0]), float(gb[1]), float(gb[2]), float(gb[3])
            ix1 = max(px1, gx1)
            iy1 = max(py1, gy1)
            ix2 = min(px2, gx2)
            iy2 = min(py2, gy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            area_g = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
            iou = inter / max(area_p + area_g - inter, 1e-6)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_thr:
            matched_gt.add(best_j)
            tp += 1
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def _eval_pred_per_class(pred: FrameDetections, gt_b: np.ndarray, gt_c: np.ndarray) -> np.ndarray:
    """Return (4, 3) int32 array of [tp, fp, fn] per class_id 0..3."""
    out = np.zeros((4, 3), dtype=np.int32)
    if len(pred.confidences):
        order = np.argsort(-pred.confidences)
        pb_s = pred.boxes_xyxy[order]
        pc_s = pred.class_ids[order]
    else:
        pb_s = np.zeros((0, 4), dtype=np.float32)
        pc_s = np.zeros((0,), dtype=np.int32)
    for cid in range(4):
        tp, fp, fn = _match_iou(pb_s[pc_s == cid], gt_b[gt_c == cid], iou_thr=0.50)
        out[cid, 0] = tp
        out[cid, 1] = fp
        out[cid, 2] = fn
    return out


def _prf(tp: np.ndarray | float, fp: np.ndarray | float, fn: np.ndarray | float):
    p = tp / np.maximum(tp + fp, 1.0)
    r = tp / np.maximum(tp + fn, 1.0)
    f1 = 2.0 * p * r / np.maximum(p + r, 1e-9)
    return p, r, f1


def _summarize_with_bootstrap(counts_arr: np.ndarray, idx_boot: np.ndarray) -> dict[str, Any]:
    """counts_arr shape: (N_imgs, 4, 3) of [tp, fp, fn]."""
    totals = counts_arr.sum(axis=0).astype(np.float64)  # (4, 3)
    per_class: dict[str, Any] = {}

    for cid, name in CLASS_NAMES.items():
        tp_s, fp_s, fn_s = totals[cid]
        p, r, f1 = _prf(tp_s, fp_s, fn_s)
        # Image-level bootstrap CI (reuses shared idx_boot for paired fairness)
        cls_tp = counts_arr[:, cid, 0].astype(np.float64)
        cls_fp = counts_arr[:, cid, 1].astype(np.float64)
        cls_fn = counts_arr[:, cid, 2].astype(np.float64)
        btp = cls_tp[idx_boot].sum(axis=1)
        bfp = cls_fp[idx_boot].sum(axis=1)
        bfn = cls_fn[idx_boot].sum(axis=1)
        bp, br, bf1 = _prf(btp, bfp, bfn)
        per_class[name] = {
            "gt": int(tp_s + fn_s),
            "tp": int(tp_s),
            "fp": int(fp_s),
            "fn": int(fn_s),
            "precision": round(float(p), 4),
            "precision_ci95": [round(float(v), 4) for v in np.percentile(bp, [2.5, 97.5])],
            "recall": round(float(r), 4),
            "recall_ci95": [round(float(v), 4) for v in np.percentile(br, [2.5, 97.5])],
            "f1": round(float(f1), 4),
            "f1_ci95": [round(float(v), 4) for v in np.percentile(bf1, [2.5, 97.5])],
        }

    # Micro over all 4 classes (identical to 3-class when GK GT==0 except GK FPs counted!)
    mt = totals.sum(axis=0)
    mp, mr, mf1 = _prf(mt[0], mt[1], mt[2])
    img_tot = counts_arr.sum(axis=1).astype(np.float64)  # (N_imgs, 3)
    btp = img_tot[:, 0][idx_boot].sum(axis=1)
    bfp = img_tot[:, 1][idx_boot].sum(axis=1)
    bfn = img_tot[:, 2][idx_boot].sum(axis=1)
    bmp, bmr, bmf1 = _prf(btp, bfp, bfn)

    # Also compute 3-class micro excluding GK false positives (since val has 0 GK labels —
    # detectors that predict GK on players labeled 'player' incur double penalty on 3-class val!)
    m3 = totals[list(EVAL_CLASSES)].sum(axis=0)
    mp3, mr3, mf13 = _prf(m3[0], m3[1], m3[2])

    return {
        "micro_precision": round(float(mp), 4),
        "micro_precision_ci95": [round(float(v), 4) for v in np.percentile(bmp, [2.5, 97.5])],
        "micro_recall": round(float(mr), 4),
        "micro_recall_ci95": [round(float(v), 4) for v in np.percentile(bmr, [2.5, 97.5])],
        "micro_f1": round(float(mf1), 4),
        "micro_f1_ci95": [round(float(v), 4) for v in np.percentile(bmf1, [2.5, 97.5])],
        "micro_3cls_excl_gk_fp": {
            "precision": round(float(mp3), 4),
            "recall": round(float(mr3), 4),
            "f1": round(float(mf13), 4),
        },
        "per_class": per_class,
    }


def _bootstrap_indices(n: int, n_boot: int = N_BOOTSTRAP, seed: int = RNG_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def _load_leakage_sets() -> tuple[set[str], set[str]]:
    """Return (exact_dup_val_names, dhash_le4_val_names) if available on disk."""
    if not LEAKAGE_JSON.exists():
        return set(), set()
    data = json.loads(LEAKAGE_JSON.read_text(encoding="utf-8"))
    comp = data.get("comparisons", {}).get("yolo_val_vs_yolo_train", {})
    exact = set(comp.get("all_exact_sha256_val_names", []))
    near = set(comp.get("all_dhash_le_4_val_names", []))
    return exact, near


def main() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    dcfg = cfg["detector"]

    # Primary: YOLO26 TRT (1024)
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
    # Secondary: RF-DETR-L TRT (704)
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
    n_imgs = len(all_imgs)
    print(f"Running FULL detector + ball-fusion evaluation on ALL {n_imgs} val images ...")
    print(f"  YOLO26 TRT (1024): {det_y.describe_model()}")
    print(f"  RF-DETR-L TRT (704): {det_r.describe_model()}")
    print(f"  WBF params: iou={wbf_iou}, solo_yolo={solo_y}, solo_rfdetr={solo_r}, max_det={max_det}")

    # Config table: exact controlled comparison isolating the 40px->120px cap bug AND ball policies!
    configs = [
        ("yolo_solo", "YOLO26 TRT (1024) solo"),
        ("rfdetr_solo", "RF-DETR-L TRT (704) solo"),
        ("wbf_old_cap40", "WBF (all classes, OLD buggy 40px ball cap, no aspect gate)"),
        ("wbf_cap120", "WBF (all classes, FIXED 120px ball cap + 0.4-2.5 aspect gate)"),
        ("wbf_yolo_solo_ball", "WBF (person/GK/ref) + YOLO26 solo ball (fixed 120px cap)"),
        ("wbf_rf_gate_035", "WBF (person/GK/ref) + YOLO-primary / RF-DETR solo gate >= 0.35 (fixed 120px cap)"),
        ("wbf_rf_gate_050", "WBF (person/GK/ref) + YOLO-primary / RF-DETR solo gate >= 0.50 (fixed 120px cap)"),
        ("wbf_old_cap40_yolo_solo_ball", "WBF (person/GK/ref) + YOLO26 solo ball (OLD 40px cap check)"),
    ]
    counts: dict[str, list[np.ndarray]] = {k: [] for k, _ in configs}
    img_names: list[str] = []
    gt_counter: Counter[int] = Counter()
    gt_oversized_40_120 = 0
    gt_oversized_gt120 = 0
    gt_total_balls = 0
    t0 = time.time()

    for idx, img_p in enumerate(all_imgs):
        frame = cv2.imread(str(img_p))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        scale = float(h) / 1080.0
        gt_b, gt_c = _load_gt_boxes(VAL_LBL_DIR / f"{img_p.stem}.txt", w, h)
        for c, b in zip(gt_c, gt_b):
            ci = int(c)
            gt_counter[ci] += 1
            if ci == CLASS_BALL:
                gt_total_balls += 1
                mx = max(float(b[2] - b[0]), float(b[3] - b[1]))
                if mx > 120.0 * scale:
                    gt_oversized_gt120 += 1
                elif mx > 40.0 * scale:
                    gt_oversized_40_120 += 1

        p_y = det_y.predict_frame(frame, frame_idx=0)
        p_r = det_r.predict_frame(frame, frame_idx=0)

        p_w_old40, _ = fuse_detections_wbf(
            p_r, p_y, frame.shape,
            wbf_iou_thresh=wbf_iou, solo_conf_rfdetr=solo_r, solo_conf_yolo=solo_y, max_det=max_det,
            ball_fusion_policy="wbf", max_ball_px_1080p=40.0, ball_min_aspect=0.0, ball_max_aspect=1e9,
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
        p_w_old40_ysolo, _ = fuse_detections_wbf(
            p_r, p_y, frame.shape,
            wbf_iou_thresh=wbf_iou, solo_conf_rfdetr=solo_r, solo_conf_yolo=solo_y, max_det=max_det,
            ball_fusion_policy="yolo_solo", max_ball_px_1080p=40.0, ball_min_aspect=0.0, ball_max_aspect=1e9,
        )

        preds = {
            "yolo_solo": p_y,
            "rfdetr_solo": p_r,
            "wbf_old_cap40": p_w_old40,
            "wbf_cap120": p_w_120,
            "wbf_yolo_solo_ball": p_w_ysolo,
            "wbf_rf_gate_035": p_w_g035,
            "wbf_rf_gate_050": p_w_g050,
            "wbf_old_cap40_yolo_solo_ball": p_w_old40_ysolo,
        }
        for key, pred in preds.items():
            counts[key].append(_eval_pred_per_class(pred, gt_b, gt_c))
        img_names.append(img_p.name)

        if (idx + 1) % 300 == 0 or (idx + 1) == n_imgs:
            el = time.time() - t0
            print(f"  [{idx+1}/{n_imgs}] elapsed={el:.1f}s ({1000*el/(idx+1):.1f} ms/img)", flush=True)

    dt = time.time() - t0
    n_eval = len(img_names)
    idx_boot = _bootstrap_indices(n_eval, n_boot=N_BOOTSTRAP, seed=RNG_SEED)

    models_full: dict[str, Any] = {}
    for key, desc in configs:
        arr = np.stack(counts[key], axis=0)  # (N, 4, 3)
        summ = _summarize_with_bootstrap(arr, idx_boot)
        summ["description"] = desc
        models_full[key] = summ

    # Compute clean de-duplicated subsets if leakage lists exist
    exact_dups, near_dups = _load_leakage_sets()
    clean_subsets: dict[str, Any] = {}
    for sub_name, drop_set in (("excl_exact_sha256_dups", exact_dups), ("excl_dhash_le_4_near_dups", near_dups)):
        if not drop_set:
            continue
        keep_mask = np.array([nm not in drop_set for nm in img_names], dtype=bool)
        n_keep = int(keep_mask.sum())
        if n_keep == 0 or n_keep == n_eval:
            continue
        sub_boot = _bootstrap_indices(n_keep, n_boot=N_BOOTSTRAP, seed=RNG_SEED)
        clean_subsets[sub_name] = {
            "n_images": n_keep,
            "n_dropped": int(n_eval - n_keep),
            "models": {
                key: _summarize_with_bootstrap(np.stack(counts[key], axis=0)[keep_mask], sub_boot)
                for key, _ in configs
            },
        }

    # Check best ball policy on fixed 120px cap
    ball_candidates = ["wbf_old_cap40", "wbf_cap120", "wbf_yolo_solo_ball", "wbf_rf_gate_035", "wbf_rf_gate_050"]
    best_ball_policy = max(
        ball_candidates,
        key=lambda k: (models_full[k]["per_class"]["ball"]["f1"], models_full[k]["micro_f1"]),
    )

    out = {
        "dataset": "data/processed/yolo_detect/val (FULL, zero subsampling)",
        "total_val_images": n_imgs,
        "n_evaluated_images": n_eval,
        "iou_threshold": 0.50,
        "bootstrap_resamples": N_BOOTSTRAP,
        "bootstrap_seed": RNG_SEED,
        "elapsed_s": round(dt, 2),
        "ms_per_image_both_models": round(1000.0 * dt / max(n_eval, 1), 1),
        "wbf_params": {
            "wbf_iou_thresh": wbf_iou,
            "solo_conf_yolo": solo_y,
            "solo_conf_rfdetr": solo_r,
            "max_det": max_det,
        },
        "gt_counts_full_val": {CLASS_NAMES[k]: int(v) for k, v in sorted(gt_counter.items()) if k in CLASS_NAMES},
        "gt_ball_size_audit_1080p_equiv": {
            "total_gt_balls": gt_total_balls,
            "balls_40_to_120px": gt_oversized_40_120,
            "balls_gt_120px": gt_oversized_gt120,
            "pct_clipped_by_old_40px_cap": round(100.0 * (gt_oversized_40_120 + gt_oversized_gt120) / max(gt_total_balls, 1), 2),
        },
        "gk_4class_heldout_note": (
            "No local 4-class GK held-out split exists in data/processed/yolo_detect/val "
            "(0 goalkeeper GT boxes; all local Soccana V1 annotations are 3-class: player, referee, ball). "
            "See benchmarks/paper_v4_leakage_audit.json for full provenance."
        ),
        "best_ball_policy": best_ball_policy,
        "models": models_full,
        "clean_deduplicated_subsets": clean_subsets,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED: {OUT_PATH} ({dt:.2f}s)")
    print(f"  GT balls clipped by old 40px cap: {gt_oversized_40_120}/{gt_total_balls} (40-120px) + {gt_oversized_gt120} (>120px)")
    for key, _ in configs:
        m = models_full[key]
        b = m["per_class"]["ball"]
        p = m["per_class"]["player"]
        r = m["per_class"]["referee"]
        print(
            f"  {key:28s} | Micro F1={m['micro_f1']:.4f} {m['micro_f1_ci95']} "
            f"| P={p['f1']:.4f} R={r['f1']:.4f} B={b['f1']:.4f} (BP={b['precision']:.4f} BR={b['recall']:.4f})"
        )


if __name__ == "__main__":
    main()
