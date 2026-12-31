# PitchSuite — Diagnostic Evaluation Artifacts

Reproducible evaluation harnesses, benchmark JSON outputs, SHA-256 model/split manifest, and single-source LaTeX table/figure generators for:

> **Why Proxy Metrics Mislead in Broadcast Football Tracking: Ground-Truth Failure Audits, Risk--Coverage Trade-offs, and Held-Out Ablations**  
> Aman Pundhir (`amanpundhir2003@gmail.com`)

## Contents
- `benchmarks/` — Verified JSON/NPZ outputs for all reported experiments:
  - `paper_v4_calib_gt_full.json` & `paper_v5_calib_risk_coverage.json` & `paper_v5_calib_per_image.json` — Full SoccerNet-Calibration test split ($N=3{,}137$, per-image `reset_shot()`, live vs. replay, matched-image risk--coverage, rejected-124 breakdown, and null-based permutation/Wilcoxon tests for unconditional `CR×Acc@5`)
  - `paper_v4_leakage_audit.json` — Local SHA-256/dHash train/val deduplication audit (`8,677` vs. `2,996`)
  - `paper_v4_detector_full.json` & `paper_v4_ball_wbf_ablation.json` — Full validation detector & 6-policy ball-fusion benchmark ($N=2{,}996$, 1,000-resample bootstrap CIs)
  - `paper_v4_detector_paired_bootstrap.json` — Legacy percentile-inversion paired bootstrap output (retained for archival record)
  - `paper_v5_detector_paired_null_tests.json` & `paper_v5_detector_per_image.npz` — Null-based paired image-level swap permutation tests, null-centered bootstrap tests, and 95% bootstrap CIs ($B=10{,}000$, seed $=42$) for 3-class Micro F1, 4-class Micro F1, and Ball F1
  - `paper_v4_pass1_profile.json` — 750-frame Pass-1 latency profile (`99.92%` accounted)
  - `paper_v4_controlled_ablation.json` — One-variable-at-a-time 5-clip ablation on the fixed codebase
  - `paper_v5_colorspace_ablation.json` & `paper_v5_shotcut_audit.json` — Standalone color-space (`wLab` vs. `uLab` vs. `RGB`) and hard-cut detection audits
  - `paper_v4_soccernet_gsr_full.json` — Descriptive 58-sequence SoccerNet-GSR-2025 validation audit (`RF-DETR` saw 44/58 in training)
  - `paper_v4_soccernet_gsr_fastpath_v2.json` & `paper_v4_soccernet_gsr_heldout14_gold.json` — Training-disjoint `N=14` paired ablation runs (`A0/A1/B-SigLIP`, `C0/B-OSNet`; checkpoint-selection exposure disclosed)
  - `paper_v5_audit_stats.json` — Full `m=36` BH-FDR correlations, uncoupled partials, 3-class vs. 4-class Micro F1 reconciliation, and Holm--Bonferroni Wilcoxon tests (`m=11`)
  - `paper_v5_model_manifest.json` — SHA-256 digests of 14 locally deployed model checkpoints, local `yolo_detect` train/val file-list digests, exact `OSNet-AIN` training config + script SHA-256, and the 14 training-disjoint `SN-GSR` sequence IDs
- `scripts/` — Evaluation harnesses (`eval_calib_risk_coverage.py`, `eval_detector_null_tests.py`, `eval_detector_wbf_val.py`), stats/table/figure generators (`compute_paper_v5_stats.py`, `build_paper_v4.py`, `make_v5_figures.py`, `make_fig6_sngsr.py`), and the full **`OSNet-AIN` training script (`train_osnet_sngsr.py`)**
- `kaggle/eval_paper1_gold.py` — Standalone `T4 x2` evaluation harness with built-in `--self-test`
- `paper/tables/` — LaTeX tables and metric macros

## Training-Disjoint `SN-GSR` Sequences ($N=14$)
Zero training overlap across `YOLO26m`, `RF-DETR-L`, and `OSNet-AIN` (**checkpoint-selection exposure on `valid.zip` disclosed for `YOLO26m` and `OSNet-AIN`**):
```
SNGS-022, SNGS-026, SNGS-027, SNGS-028, SNGS-029, SNGS-035, SNGS-036,
SNGS-038, SNGS-055, SNGS-058, SNGS-079, SNGS-082, SNGS-086, SNGS-093
```

## Reproducing Statistics & Tables
```bash
python scripts/compute_paper_v5_stats.py
python scripts/eval_detector_null_tests.py   # CPU-only using cached benchmarks/paper_v5_detector_per_image.npz
python scripts/build_paper_v4.py
python kaggle/eval_paper1_gold.py --self-test
```

## Known Unavailable Materials & Disclosures
- **Original Kaggle detector training image-hash manifests** are not archived locally; complete leakage exclusion between the deployed Kaggle `YOLO26m` training set and the Soccana V1 test/val split cannot be established.
- **Raw copyrighted broadcast footage** (`BAY--SCF`, `BAR--RMA`, `INT--JUV`) and **bulky third-party datasets/weights** are omitted (obtainable from SoccerNet, Soccana, and DFL upstream hosts).
- Model digests and exact `OSNet-AIN` training hyperparameters (`seed=42`, `256×128`, `AdamW lr=3.5e-4`, `12` epochs, `CE+triplet`, checkpoint selection by `same_team_mAP` on `valid.zip`) are recorded in `benchmarks/paper_v5_model_manifest.json` and `scripts/train_osnet_sngsr.py`.
