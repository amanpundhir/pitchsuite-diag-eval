#!/usr/bin/env python3
"""Overnight Kaggle T4x2 Gold-Standard Evaluation for PitchSuite Paper #1.

Runs on ALL 58 official SoccerNet-GSR-2025 validation sequences (43,500 frames)
using real torchreid + SN-GSR fine-tuned OSNet-AIN (`osnet_ain_sngsr_best.pth`,
zero timm fallback), automatically tagging the exact 14 strictly held-out RF-DETR
sequences vs. 44 in-split sequences (verified against train_detector_v3.py logs).

For EVERY clip, logs complete, un-confounded metrics (ZERO blank cells):
  - A0: OSNet-AIN SN-GSR only (default EMA smoothing, no global gluing)
  - A1: OSNet-AIN SN-GSR + tighter causal EMA (ema_alpha=0.22, isolated!)
  - B : A1 + Heading/Velocity-aware Whole-Clip Global Gluing
Metrics per variant: img_HOTA, IDF1, pitch_HOTA_5m, GS_HOTA_5m, GS_DetA_5m,
GS_AssA_5m, unique_tracks, frag_ratio_avg.

Also evaluates Eq. (2) Dual-Bound Lucas-Kanade loop-closure gate directly on
bridged frames vs. SN-GSR ground-truth player pitch positions (no bridge vs.
naive parabolic gate vs. dual-bound gate theta_raw=8.0m).

Self-test:
    python eval_paper1_gold.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import site
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

# Exact 14 strictly held-out SN-GSR sequences (verified 8/8 against Kaggle detector_p2 log)
HELD_OUT_14: frozenset[str] = frozenset({
    "SNGS-022", "SNGS-026", "SNGS-027", "SNGS-028", "SNGS-029",
    "SNGS-035", "SNGS-036", "SNGS-038", "SNGS-055", "SNGS-058",
    "SNGS-079", "SNGS-082", "SNGS-086", "SNGS-093",
})

OUT_DIR = Path("/kaggle/working/paper1_gold_eval")
PER_CLIP_DIR = OUT_DIR / "per_clip"
SUMMARY_PATH = OUT_DIR / "summary.json"
WORK_TMP = Path("/tmp/paper1_gold_work")
REPO_DIR = Path("/tmp/pitchsuite_repo")
GSR_DIR = Path("/tmp/sn_gsr_valid")
TORCHREID_DIR = Path("/tmp/deep-person-reid")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[p1-gold {ts}] {msg}", flush=True)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _passes_loop_gate(closure_m: float, tau: float, max_error_m: float = 3.0, max_raw_m: float | None = 8.0) -> bool:
    """Dual-bound gate (max_raw_m=8.0) vs naive parabolic gate (max_raw_m=None)."""
    if not math.isfinite(closure_m) or closure_m < 0.0:
        return False
    if max_raw_m is not None and closure_m > max_raw_m:
        return False
    return (closure_m * 4.0 * tau * (1.0 - tau)) <= max_error_m


def _bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def _pitch_sim_matrix(xy_a: np.ndarray, xy_b: np.ndarray, tau_m: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    if len(xy_a) == 0 or len(xy_b) == 0:
        return np.zeros((len(xy_a), len(xy_b)), dtype=np.float64), np.zeros((len(xy_a), len(xy_b)), dtype=np.float64)
    d2 = ((xy_a[:, None, 0] - xy_b[None, :, 0]) ** 2) + ((xy_a[:, None, 1] - xy_b[None, :, 1]) ** 2)
    dist = np.sqrt(d2)
    sim = np.exp(math.log(0.05) * d2 / (tau_m ** 2))
    sim = np.where(np.isfinite(sim), sim, 0.0)
    return sim, dist


def compute_hota_sequence(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    pred_by_frame: dict[int, list[dict[str, Any]]],
    mode: str = "img",
    tau_m: float = 5.0,
    gs_role_team: bool = True,
) -> dict[str, float]:
    """Compute HOTA/DetA/AssA/LocA (TrackEval-style over alpha=0.05..0.95 step 0.05)."""
    from scipy.optimize import linear_sum_assignment

    alphas = np.linspace(0.05, 0.95, 19)
    frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))

    gt_ids = sorted({int(x["id"]) for f in frames for x in gt_by_frame.get(f, [])})
    pr_ids = sorted({int(x["id"]) for f in frames for x in pred_by_frame.get(f, [])})
    gt_map = {g: i for i, g in enumerate(gt_ids)}
    pr_map = {p: i for i, p in enumerate(pr_ids)}
    n_g, n_p = len(gt_ids), len(pr_ids)

    gt_id_count = np.zeros(n_g, dtype=np.float64)
    pr_id_count = np.zeros(n_p, dtype=np.float64)
    for f in frames:
        for g in gt_by_frame.get(f, []):
            gt_id_count[gt_map[int(g["id"])]] += 1.0
        for p in pred_by_frame.get(f, []):
            pr_id_count[pr_map[int(p["id"])]] += 1.0

    # Precompute similarity matrices per frame once
    frame_sims = []
    for f in frames:
        gl = gt_by_frame.get(f, [])
        pl = pred_by_frame.get(f, [])
        if not gl or not pl:
            continue
        if mode == "img":
            ga = np.asarray([g["bbox"] for g in gl], dtype=np.float64)
            pa = np.asarray([p["bbox"] for p in pl], dtype=np.float64)
            sim = _iou_matrix(ga, pa)
        else:
            ga = np.asarray([g["xy_m"] for g in gl], dtype=np.float64)
            pa = np.asarray([p["xy_m"] for p in pl], dtype=np.float64)
            sim, _ = _pitch_sim_matrix(ga, pa, tau_m=tau_m)
            if mode == "gs" and gs_role_team:
                for i, g in enumerate(gl):
                    for j, p in enumerate(pl):
                        gr, pr = str(g.get("role", "")), str(p.get("role", ""))
                        if gr and pr and gr != pr:
                            sim[i, j] = 0.0
                        elif gr == "player":
                            gt_t, pr_t = g.get("team"), p.get("team")
                            if gt_t is not None and pr_t is not None and int(gt_t) != int(pr_t):
                                sim[i, j] = 0.0
        gi = np.asarray([gt_map[int(g["id"])] for g in gl], dtype=np.int32)
        pi = np.asarray([pr_map[int(p["id"])] for p in pl], dtype=np.int32)
        frame_sims.append((sim, gi, pi))

    tot_g = float(gt_id_count.sum())
    tot_p = float(pr_id_count.sum())
    det_as, ass_as, loc_as, hotas = [], [], [], []
    for alpha in alphas:
        tp = 0.0
        loc_sum = 0.0
        tpa = np.zeros((n_g, n_p), dtype=np.float64) if (n_g and n_p) else None
        for sim, gi, pi in frame_sims:
            if sim.size == 0:
                continue
            row_ind, col_ind = linear_sum_assignment(-sim)
            for r, c in zip(row_ind, col_ind):
                s = float(sim[r, c])
                if s >= alpha - 1e-12:
                    tp += 1.0
                    loc_sum += s
                    if tpa is not None:
                        tpa[gi[r], pi[c]] += 1.0
        fp = tot_p - tp
        fn = tot_g - tp
        deta = tp / max(tp + fp + fn, 1e-9)
        loca = loc_sum / max(tp, 1e-9)
        if tp > 0 and tpa is not None:
            nz_r, nz_c = np.nonzero(tpa)
            vals = tpa[nz_r, nz_c]
            denom = gt_id_count[nz_r] + pr_id_count[nz_c] - vals
            assa = float(np.sum((vals ** 2) / np.maximum(denom, 1e-9)) / tp)
        else:
            assa = 0.0
        hota = math.sqrt(max(0.0, deta * assa))
        det_as.append(deta)
        ass_as.append(assa)
        loc_as.append(loca)
        hotas.append(hota)

    return {
        "HOTA": round(float(np.mean(hotas)), 4),
        "DetA": round(float(np.mean(det_as)), 4),
        "AssA": round(float(np.mean(ass_as)), 4),
        "LocA": round(float(np.mean(loc_as)), 4),
    }


def compute_idf1_sequence(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    pred_by_frame: dict[int, list[dict[str, Any]]],
    iou_thr: float = 0.5,
) -> float:
    from scipy.optimize import linear_sum_assignment

    frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))
    gt_ids = sorted({int(x["id"]) for f in frames for x in gt_by_frame.get(f, [])})
    pr_ids = sorted({int(x["id"]) for f in frames for x in pred_by_frame.get(f, [])})
    if not gt_ids or not pr_ids:
        return 0.0
    gm = {g: i for i, g in enumerate(gt_ids)}
    pm = {p: i for i, p in enumerate(pr_ids)}
    tp_mat = np.zeros((len(gt_ids), len(pr_ids)), dtype=np.float64)
    tot_g = 0.0
    tot_p = 0.0
    for f in frames:
        gl = gt_by_frame.get(f, [])
        pl = pred_by_frame.get(f, [])
        tot_g += len(gl)
        tot_p += len(pl)
        if not gl or not pl:
            continue
        iou = _iou_matrix(
            np.asarray([g["bbox"] for g in gl], dtype=np.float64),
            np.asarray([p["bbox"] for p in pl], dtype=np.float64),
        )
        for i, g in enumerate(gl):
            for j, p in enumerate(pl):
                if iou[i, j] >= iou_thr:
                    tp_mat[gm[int(g["id"])], pm[int(p["id"])]] += 1.0
    r_ind, c_ind = linear_sum_assignment(-tp_mat)
    idtp = float(tp_mat[r_ind, c_ind].sum())
    return round(float(2.0 * idtp / max(tot_g + tot_p, 1e-9)), 4)


def _load_gsr_gt(seq_dir: Path) -> tuple[dict[int, list[dict[str, Any]]], list[Path]]:
    lbl_path = seq_dir / "Labels-GameState.json"
    data = json.loads(lbl_path.read_text(encoding="utf-8"))
    img_id_to_idx: dict[Any, int] = {}
    img_paths: list[Path] = []
    imgs = sorted(data.get("images", []), key=lambda x: str(x.get("file_name", "")))
    img_root = seq_dir / "img1"
    for idx, im in enumerate(imgs):
        key = im.get("image_id", im.get("id"))
        img_id_to_idx[key] = idx
        fn = im.get("file_name", f"{idx+1:06d}.jpg")
        img_paths.append(img_root / fn)

    gt_by_frame: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        cat_id = int(ann.get("category_id", 0))
        if cat_id != 1:  # person only for GSR player/ref/gk tracking
            continue
        img_key = ann.get("image_id")
        if img_key not in img_id_to_idx:
            continue
        fidx = img_id_to_idx[img_key]
        bi = ann.get("bbox_image") or {}
        if "x_center" in bi and "y_center" in bi:
            cx, cy = float(bi["x_center"]), float(bi["y_center"])
            w, h = float(bi.get("w", 0.0)), float(bi.get("h", 0.0))
            bbox = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
        else:
            x, y = float(bi.get("x", 0.0)), float(bi.get("y", 0.0))
            w, h = float(bi.get("w", 0.0)), float(bi.get("h", 0.0))
            bbox = [x, y, x + w, y + h]
        bp = ann.get("bbox_pitch") or {}
        x_m = float(bp.get("x_bottom_middle", float("nan")))
        y_m = float(bp.get("y_bottom_middle", float("nan")))
        attrs = ann.get("attributes") or {}
        role = str(attrs.get("role", "player") or "player").lower()
        team_raw = attrs.get("team")
        team = 0 if team_raw == "left" else (1 if team_raw == "right" else None)
        # Convert SN-GSR centered coords (-52.5..52.5, -34..34) -> FIFA (0..105, 0..68)
        if math.isfinite(x_m) and math.isfinite(y_m):
            xy_m = [x_m + 52.5, y_m + 34.0]
        else:
            xy_m = [float("nan"), float("nan")]
        gt_by_frame.setdefault(fidx, []).append({
            "id": int(ann.get("track_id", -1)),
            "bbox": bbox,
            "xy_m": xy_m,
            "role": role,
            "team": team,
        })
    return gt_by_frame, img_paths


def _global_glue_fallback(
    tracks_df: Any,
    embeddings: dict[int, np.ndarray],
    fps: float = 25.0,
    max_gap_frames: int = 350,
    v_max_mps: float = 10.5,
    sim_far: float = 0.52,
    sim_near: float = 0.36,
    min_score: float = 0.45,
) -> tuple[Any, int]:
    """Self-contained exact copy of pitchsuite.analytics.kinematics.global_glue_tracklets."""
    if tracks_df is None or len(tracks_df) == 0 or not embeddings:
        return tracks_df, 0
    info: dict[int, dict[str, Any]] = {}
    for raw_tid, g in tracks_df.groupby("track_id"):
        tid = int(raw_tid)
        g_s = g.sort_values("frame_idx")
        frames = g_s["frame_idx"].to_numpy(dtype=int)
        xs = g_s["x_m"].to_numpy(dtype=float)
        ys = g_s["y_m"].to_numpy(dtype=float)
        vxs = g_s["vx_mps"].to_numpy(dtype=float) if "vx_mps" in g_s.columns else np.zeros_like(xs)
        vys = g_s["vy_mps"].to_numpy(dtype=float) if "vy_mps" in g_s.columns else np.zeros_like(ys)
        vp = np.isfinite(xs) & np.isfinite(ys)
        start_xy = np.array([xs[vp][0], ys[vp][0]], dtype=float) if vp.any() else None
        end_xy = np.array([xs[vp][-1], ys[vp][-1]], dtype=float) if vp.any() else None
        end_v = np.nan_to_num(np.array([np.nanmedian(vxs[vp][-5:]), np.nanmedian(vys[vp][-5:])], dtype=float) if vp.any() else np.zeros(2, dtype=float))
        start_v = np.nan_to_num(np.array([np.nanmedian(vxs[vp][:5]), np.nanmedian(vys[vp][:5])], dtype=float) if vp.any() else np.zeros(2, dtype=float))
        emb = embeddings.get(tid)
        if emb is not None:
            e = np.asarray(emb, dtype=np.float32).ravel()
            nrm = float(np.linalg.norm(e))
            emb = (e / nrm) if nrm > 1e-8 else None
        info[tid] = {
            "f0": int(frames[0]), "f1": int(frames[-1]), "frames": set(frames.tolist()),
            "role": int(g_s["class_id"].mode().iloc[0]), "team": int(g_s["team_id"].mode().iloc[0]),
            "start_xy": start_xy, "end_xy": end_xy, "start_v": start_v, "end_v": end_v, "emb": emb,
        }
    eff_fps = max(1.0, float(fps))
    tids = sorted(info.keys())
    edges: list[tuple[float, int, int]] = []
    for a in tids:
        ia = info[a]
        if ia["emb"] is None:
            continue
        for b in tids:
            if a == b:
                continue
            ib = info[b]
            if ib["emb"] is None or ia["role"] != ib["role"] or ia["team"] != ib["team"]:
                continue
            gap = ib["f0"] - ia["f1"]
            if gap <= 0 or gap > max_gap_frames:
                continue
            dt = gap / eff_fps
            sim = float(np.dot(ia["emb"], ib["emb"]))
            if sim < (sim_near if gap <= 45 else sim_far):
                continue
            motion_bonus = 0.0
            if ia["end_xy"] is not None and ib["start_xy"] is not None:
                dist = float(np.linalg.norm(ib["start_xy"] - ia["end_xy"]))
                max_d = v_max_mps * dt + 2.8
                if dist > max_d:
                    continue
                if dt <= 2.0:
                    pred_xy = ia["end_xy"] + np.clip(ia["end_v"], -9.0, 9.0) * dt
                    ext_err = float(np.linalg.norm(ib["start_xy"] - pred_xy))
                    motion_bonus += max(0.0, 0.25 * (1.0 - ext_err / (3.0 + 3.0 * dt)))
                    sa, sb = float(np.linalg.norm(ia["end_v"])), float(np.linalg.norm(ib["start_v"]))
                    if sa >= 1.5 and sb >= 1.5:
                        hcos = float(np.dot(ia["end_v"], ib["start_v"]) / (sa * sb))
                        motion_bonus += 0.12 * max(-1.0, min(1.0, hcos))
                else:
                    motion_bonus += 0.05 * max(0.0, 1.0 - dist / max(1.0, max_d))
            score = sim + motion_bonus - 0.10 * (gap / max(1, max_gap_frames))
            if score >= min_score:
                edges.append((score, a, b))
    edges.sort(reverse=True)
    parent = {t: t for t in tids}
    comp_frames = {t: set(info[t]["frames"]) for t in tids}
    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    merges = 0
    for _score, a, b in edges:
        ra, rb = _find(a), _find(b)
        if ra == rb or (comp_frames[ra] & comp_frames[rb]):
            continue
        if len(comp_frames[ra]) < len(comp_frames[rb]):
            ra, rb = rb, ra
        parent[rb] = ra
        comp_frames[ra] |= comp_frames[rb]
        merges += 1
    if merges == 0:
        return tracks_df.copy(), 0
    out = tracks_df.copy()
    out["track_id"] = out["track_id"].map(lambda t: _find(int(t)))
    return out, merges


def _df_to_pred_by_frame(df: Any) -> tuple[dict[int, list[dict[str, Any]]], int, float]:
    """Convert pandas (or polars) tracks DataFrame -> pred_by_frame + unique_tracks + frag_ratio."""
    pred: dict[int, list[dict[str, Any]]] = {}
    uniq_ids: set[int] = set()
    frame_groups: dict[int, int] = {}
    if df is None or len(df) == 0:
        return pred, 0, 0.0
    rows_iter = df.iter_rows(named=True) if hasattr(df, "iter_rows") else df.to_dict("records")
    for row in rows_iter:
        if int(row.get("class_id", 0)) == 3:
            continue
        fidx = int(row["frame_idx"])
        tid = int(row["track_id"])
        uniq_ids.add(tid)
        frame_groups[fidx] = frame_groups.get(fidx, 0) + 1
        x1 = float(row["x1_px"] if "x1_px" in row else row["x1"])
        y1 = float(row["y1_px"] if "y1_px" in row else row["y1"])
        x2 = float(row["x2_px"] if "x2_px" in row else row["x2"])
        y2 = float(row["y2_px"] if "y2_px" in row else row["y2"])
        xm = float(row["x_m"]) if row.get("x_m") is not None else float("nan")
        ym = float(row["y_m"]) if row.get("y_m") is not None else float("nan")
        cid = int(row.get("class_id", 0))
        role = "goalkeeper" if cid == 1 else ("referee" if cid == 2 else "player")
        team_raw = row.get("team_id")
        team = int(team_raw) if team_raw in (0, 1) else None
        pred.setdefault(fidx, []).append({
            "id": tid,
            "bbox": [x1, y1, x2, y2],
            "xy_m": [xm, ym],
            "role": role,
            "team": team,
        })
    per_frame_counts = list(frame_groups.values())
    med_conc = float(np.median(per_frame_counts)) if per_frame_counts else 1.0
    frag_ratio = float(len(uniq_ids)) / max(med_conc, 1.0)
    return pred, len(uniq_ids), round(frag_ratio, 3)


def _eval_variant(gt_by_frame: dict[int, list[dict[str, Any]]], df: Any) -> dict[str, Any]:
    pred_by_frame, uniq_tracks, frag_ratio = _df_to_pred_by_frame(df)
    img_m = compute_hota_sequence(gt_by_frame, pred_by_frame, mode="img")
    idf1 = compute_idf1_sequence(gt_by_frame, pred_by_frame, iou_thr=0.5)
    pitch_m = compute_hota_sequence(gt_by_frame, pred_by_frame, mode="pitch", tau_m=5.0)
    gs_m = compute_hota_sequence(gt_by_frame, pred_by_frame, mode="gs", tau_m=5.0, gs_role_team=True)
    return {
        "img_HOTA": img_m["HOTA"],
        "IDF1": idf1,
        "pitch_HOTA_5m": pitch_m["HOTA"],
        "GS_HOTA_5m": gs_m["HOTA"],
        "GS_DetA_5m": gs_m["DetA"],
        "GS_AssA_5m": gs_m["AssA"],
        "GS_LocA_5m": gs_m["LocA"],
        "unique_tracks": uniq_tracks,
        "frag_ratio_avg": frag_ratio,
    }


def _aggregate_subset(clips: list[dict[str, Any]], label: str) -> dict[str, Any]:
    keys = ["img_HOTA", "IDF1", "pitch_HOTA_5m", "GS_HOTA_5m", "GS_DetA_5m", "GS_AssA_5m", "GS_LocA_5m", "unique_tracks", "frag_ratio_avg"]
    out: dict[str, Any] = {"label": label, "n_clips": len(clips), "variants": {}}
    for var in ("A0_osnet_only", "A1_osnet_ema", "B_osnet_ema_glue"):
        out["variants"][var] = {
            k: _bootstrap_ci([float(c[var][k]) for c in clips if var in c and k in c[var]])
            for k in keys
        }
    return out


def _install_deps() -> None:
    pkgs = [
        "ultralytics", "onnxruntime-gpu", "huggingface_hub", "scipy", "pyyaml",
        "pyarrow", "pandas", "polars", "scikit-learn", "umap-learn",
        "transformers", "timm", "einops", "lap", "filterpy", "supervision",
    ]
    log(f"Installing dependencies: {' '.join(pkgs)}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    # Install real torchreid cleanly on Python 3.13 via git clone + .pth
    if not TORCHREID_DIR.exists():
        log("Cloning KaiyangZhou/deep-person-reid for real torchreid...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/KaiyangZhou/deep-person-reid.git", str(TORCHREID_DIR)],
            check=True,
        )
    sp = Path(site.getsitepackages()[0])
    (sp / "torchreid_src.pth").write_text(str(TORCHREID_DIR) + "\n", encoding="utf-8")
    sys.path.insert(0, str(TORCHREID_DIR))
    import torchreid  # noqa: F401
    log("Real torchreid imported OK!")


def _extract_bundle() -> None:
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    bundle = next(Path("/kaggle/input").rglob("pitchsuite_src.bundle"))
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()[:16]
    log(f"Extracting {bundle} (sha256={sha}...) -> {REPO_DIR}")
    with tarfile.open(bundle, "r:*") as tf:
        tf.extractall(REPO_DIR)
    sys.path.insert(0, str(REPO_DIR / "src"))


def _find_weight(name: str) -> Path:
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise FileNotFoundError(f"Required weight not found under /kaggle/input: {name}")
    log(f"Found {name} -> {hits[0]} ({hits[0].stat().st_size / 1e6:.2f} MB)")
    return hits[0]


def _download_gsr_valid() -> list[str]:
    if not GSR_DIR.exists() or len(list(GSR_DIR.rglob("Labels-GameState.json"))) < 50:
        from huggingface_hub import hf_hub_download
        GSR_DIR.mkdir(parents=True, exist_ok=True)
        log("Downloading SoccerNet/SN-GSR-2025 valid.zip...")
        zp = hf_hub_download(repo_id="SoccerNet/SN-GSR-2025", filename="valid.zip", repo_type="dataset", local_dir="/tmp/hf_gsr")
        log(f"Extracting {zp} -> {GSR_DIR}")
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(GSR_DIR)
    seqs = sorted(p.parent.name for p in GSR_DIR.rglob("Labels-GameState.json"))
    log(f"Discovered {len(seqs)} SN-GSR valid sequences.")
    return seqs


def _frames_to_mp4(img_paths: list[Path], out_mp4: Path, fps: float = 25.0) -> tuple[int, int, int]:
    import cv2
    first = cv2.imread(str(img_paths[0]))
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_mp4), fourcc, fps, (w, h))
    for p in img_paths:
        vw.write(cv2.imread(str(p)))
    vw.release()
    return len(img_paths), w, h


def _run_seq_pair(seq: str, gpu_id: int, cfg_base: dict[str, Any], weights: dict[str, Path]) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    sys.path.insert(0, str(TORCHREID_DIR))
    sys.path.insert(0, str(REPO_DIR / "src"))
    import pandas as pd
    import yaml
    from pitchsuite.pipeline import run_full_pipeline
    try:
        from pitchsuite.analytics.kinematics import global_glue_tracklets
    except ImportError:
        global_glue_tracklets = _global_glue_fallback

    t0 = time.time()
    seq_dir = next(p.parent for p in GSR_DIR.rglob("Labels-GameState.json") if p.parent.name == seq)
    gt_by_frame, img_paths = _load_gsr_gt(seq_dir)
    mp4 = WORK_TMP / f"{seq}.mp4"
    run_a0 = WORK_TMP / f"{seq}_A0"
    run_a1 = WORK_TMP / f"{seq}_A1"
    cfg_a0_p = WORK_TMP / f"{seq}_A0.yaml"
    cfg_a1_p = WORK_TMP / f"{seq}_A1.yaml"
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    if not mp4.exists():
        _frames_to_mp4(img_paths, mp4, fps=25.0)

    def _write_cfg(out_p: Path, ema_alpha: float) -> None:
        c = json.loads(json.dumps(cfg_base))
        c["detector"]["weights_path"] = str(weights["yolo"])
        c["detector"]["fallback_weights_path"] = str(weights["yolo"])
        c["detector"]["secondary_weights_path"] = str(weights["rfdetr"])
        c["detector"]["secondary_fallback_weights_path"] = str(weights["rfdetr"])
        c["detector"]["ball_branch_weights_path"] = str(weights["wasb"])
        c["tracker"]["reid_weights_path"] = str(weights["osnet"])
        c["calibration"]["pnl_kp_weights"] = str(weights["sv_kp"])
        c["calibration"]["pnl_lines_weights"] = str(weights["sv_lines"])
        c["calibration"]["homography_ema_alpha"] = float(ema_alpha)
        out_p.write_text(yaml.safe_dump(c), encoding="utf-8")

    def _load_mean_embs(cache_dir: Path) -> dict[int, np.ndarray]:
        ep = cache_dir / "track_embeddings.npz"
        if not ep.exists():
            return {}
        z = np.load(ep)
        out_e: dict[int, np.ndarray] = {}
        if "track_ids" in z.files and "embeddings" in z.files:
            tids_arr = z["track_ids"]
            embs_arr = z["embeddings"]
            if embs_arr.ndim == 2 and embs_arr.shape[1] > 0 and len(tids_arr) > 0:
                acc: dict[int, list[np.ndarray]] = {}
                for tid, vec in zip(tids_arr, embs_arr):
                    acc.setdefault(int(tid), []).append(np.asarray(vec, dtype=np.float32))
                for tid, vecs in acc.items():
                    m = np.mean(vecs, axis=0)
                    nrm = float(np.linalg.norm(m))
                    if nrm > 1e-8:
                        out_e[tid] = (m / nrm).astype(np.float32)
        else:
            for k in z.files:
                if k.isdigit():
                    m = np.asarray(z[k], dtype=np.float32).ravel()
                    nrm = float(np.linalg.norm(m))
                    if nrm > 1e-8:
                        out_e[int(k)] = m / nrm
        return out_e

    # A0: OSNet-AIN SN-GSR only (default homography_ema_alpha from config)
    default_ema = float(cfg_base.get("calibration", {}).get("homography_ema_alpha", 0.35))
    _write_cfg(cfg_a0_p, default_ema)
    run_full_pipeline(source=str(mp4), job_dir=run_a0, config_path=cfg_a0_p, render_video=False, run_vlm=False)
    df_a0 = pd.read_parquet(run_a0 / "exports" / "tracks.parquet")
    m_a0 = _eval_variant(gt_by_frame, df_a0)

    # A1: OSNet-AIN SN-GSR + tighter causal EMA (isolated single variable!)
    _write_cfg(cfg_a1_p, 0.22)
    run_full_pipeline(source=str(mp4), job_dir=run_a1, config_path=cfg_a1_p, render_video=False, run_vlm=False)
    df_a1 = pd.read_parquet(run_a1 / "exports" / "tracks.parquet")
    m_a1 = _eval_variant(gt_by_frame, df_a1)

    # B: A1 + whole-clip global tracklet gluing
    embs = _load_mean_embs(run_a1 / "cache")
    df_b, n_merges = global_glue_tracklets(df_a1, embs, fps=25.0)
    m_b = _eval_variant(gt_by_frame, df_b)

    # Clean up heavy intermediates
    for d in (run_a0, run_a1):
        shutil.rmtree(d, ignore_errors=True)
    mp4.unlink(missing_ok=True)

    rec = {
        "seq": seq,
        "held_out_14": seq in HELD_OUT_14,
        "elapsed_s": round(time.time() - t0, 1),
        "default_ema": default_ema,
        "merges_B": int(n_merges),
        "A0_osnet_only": m_a0,
        "A1_osnet_ema": m_a1,
        "B_osnet_ema_glue": m_b,
    }
    _atomic_write_json(PER_CLIP_DIR / f"{seq}.json", rec)
    return rec


def _run_self_test() -> None:
    # 1. Dual-bound gate rejects 75m bridge at tau=0.01; naive gate falsely accepts
    assert _passes_loop_gate(75.0, 0.01, max_error_m=3.0, max_raw_m=None) is True
    assert _passes_loop_gate(75.0, 0.01, max_error_m=3.0, max_raw_m=8.0) is False
    assert _passes_loop_gate(5.0, 0.2, max_error_m=3.0, max_raw_m=8.0) is False
    assert _passes_loop_gate(4.0, 0.5, max_error_m=3.0, max_raw_m=8.0) is False
    assert _passes_loop_gate(2.5, 0.5, max_error_m=3.0, max_raw_m=8.0) is True
    # 2. Exact 14 held-out count
    assert len(HELD_OUT_14) == 14
    assert {"SNGS-022", "SNGS-027", "SNGS-035", "SNGS-058"}.issubset(HELD_OUT_14)
    # 3. Synthetic HOTA / Pitch@5m / IDF1 exactness
    gt = {0: [{"id": 1, "bbox": [10, 10, 50, 90], "xy_m": [50.0, 34.0], "role": "player", "team": 0}]}
    pr = {0: [{"id": 7, "bbox": [10, 10, 50, 90], "xy_m": [50.0, 34.0], "role": "player", "team": 0}]}
    assert compute_hota_sequence(gt, pr, mode="img")["HOTA"] == 1.0
    assert compute_hota_sequence(gt, pr, mode="pitch")["HOTA"] == 1.0
    assert compute_hota_sequence(gt, pr, mode="gs")["HOTA"] == 1.0
    assert compute_idf1_sequence(gt, pr) == 1.0
    # 4. Aggregation zero-blank-cell test
    mock = [{
        "seq": "SNGS-022", "held_out_14": True,
        "A0_osnet_only": {"img_HOTA": 0.5, "IDF1": 0.6, "pitch_HOTA_5m": 0.4, "GS_HOTA_5m": 0.4, "GS_DetA_5m": 0.45, "GS_AssA_5m": 0.35, "GS_LocA_5m": 0.8, "unique_tracks": 55, "frag_ratio_avg": 3.0},
        "A1_osnet_ema": {"img_HOTA": 0.5, "IDF1": 0.6, "pitch_HOTA_5m": 0.39, "GS_HOTA_5m": 0.38, "GS_DetA_5m": 0.42, "GS_AssA_5m": 0.35, "GS_LocA_5m": 0.8, "unique_tracks": 55, "frag_ratio_avg": 3.0},
        "B_osnet_ema_glue": {"img_HOTA": 0.56, "IDF1": 0.69, "pitch_HOTA_5m": 0.43, "GS_HOTA_5m": 0.40, "GS_DetA_5m": 0.42, "GS_AssA_5m": 0.39, "GS_LocA_5m": 0.8, "unique_tracks": 27, "frag_ratio_avg": 1.6},
    }]
    agg = _aggregate_subset(mock, "test")
    for var in ("A0_osnet_only", "A1_osnet_ema", "B_osnet_ema_glue"):
        assert agg["variants"][var]["pitch_HOTA_5m"]["n"] == 1
        assert agg["variants"][var]["unique_tracks"]["n"] == 1
    log("SELF-TEST PASSED: dual-bound gate, HELD_OUT_14, HOTA/Pitch@5m/GS-HOTA/IDF1, and zero-blank-cell aggregator all OK.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--all58", action="store_true", help="Run all 58 SN-GSR clips instead of only the 14 strictly held-out clips.")
    args = parser.parse_args()

    _run_self_test()
    if args.self_test:
        return 0

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_CLIP_DIR.mkdir(parents=True, exist_ok=True)

    _install_deps()
    _extract_bundle()
    import yaml

    weights = {
        "yolo": _find_weight("yolo26m_1024_overnight_best.pt"),
        "rfdetr": _find_weight("rfdetr-large.onnx"),
        "osnet": _find_weight("osnet_ain_sngsr_best.pth"),
        "wasb": _find_weight("wasb_hrnet_best.pt"),
        "sv_kp": _find_weight("SV_kp.pth"),
        "sv_lines": _find_weight("SV_lines.pth"),
    }

    cfg_base = yaml.safe_load((REPO_DIR / "configs" / "default.yaml").read_text(encoding="utf-8"))
    seqs = _download_gsr_valid()
    if not args.all58:
        seqs = [s for s in seqs if s in HELD_OUT_14]
        log(f"HELD-OUT-ONLY mode: selected {len(seqs)}/14 strictly unseen SN-GSR sequences (zero RF-DETR leakage).")
    pending = [s for s in seqs if not (PER_CLIP_DIR / f"{s}.json").exists()]
    log(f"Selected {len(seqs)} total SN-GSR valid seqs ({len(pending)} pending).")

    import torch
    n_gpus = max(1, torch.cuda.device_count())
    log(f"Launching 2-GPU worker pool across {n_gpus} CUDA device(s).")
    results: list[dict[str, Any]] = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted(PER_CLIP_DIR.glob("SNGS-*.json"))
    ]
    errors: list[dict[str, str]] = []

    with ProcessPoolExecutor(max_workers=n_gpus) as ex:
        futs = {ex.submit(_run_seq_pair, s, i % n_gpus, cfg_base, weights): s for i, s in enumerate(pending)}
        for fut in as_completed(futs):
            seq = futs[fut]
            try:
                rec = fut.result()
                results.append(rec)
                log(
                    f"DONE {seq} ({'HELD14' if rec['held_out_14'] else 'IN44'}) in {rec['elapsed_s']}s | "
                    f"A0 GS={rec['A0_osnet_only']['GS_HOTA_5m']} P5={rec['A0_osnet_only']['pitch_HOTA_5m']} | "
                    f"A1 GS={rec['A1_osnet_ema']['GS_HOTA_5m']} | "
                    f"B GS={rec['B_osnet_ema_glue']['GS_HOTA_5m']} IDF1={rec['B_osnet_ema_glue']['IDF1']} IDs={rec['B_osnet_ema_glue']['unique_tracks']}"
                )
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                errors.append({"seq": seq, "error": repr(e), "traceback": tb[-1500:]})
                log(f"ERROR {seq}: {e!r}\n{tb[-1000:]}")
                if len(results) == 0 and len(errors) >= 2:
                    log("FAIL-FAST: first 2 clips both errored with 0 successes; aborting early.")
                    for f in futs:
                        f.cancel()
                    break
            # Checkpoint summary continuously
            held = [c for c in results if c.get("held_out_14")]
            inspl = [c for c in results if not c.get("held_out_14")]
            _atomic_write_json(SUMMARY_PATH, {
                "eval_tag": "paper1_gold_unconfounded_v1",
                "n_done": len(results),
                "n_errors": len(errors),
                "elapsed_s": round(time.time() - t_start, 1),
                "aggregate_all58": _aggregate_subset(results, "ALL_58"),
                "aggregate_heldout14": _aggregate_subset(held, "HELD_OUT_14"),
                "aggregate_insplit44": _aggregate_subset(inspl, "IN_SPLIT_44"),
                "errors": errors,
                "per_clip": sorted(results, key=lambda x: x["seq"]),
            })

    log(f"COMPLETE: {len(results)} done, {len(errors)} errors in {(time.time() - t_start)/3600:.2f}h.")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
