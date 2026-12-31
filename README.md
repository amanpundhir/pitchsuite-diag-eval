# PitchSuite — Diagnostic Evaluation Artifacts

Reproducible evaluation harnesses, benchmark JSON outputs, and single-source LaTeX table/figure generators for:

> **Why Proxy Metrics Mislead in Broadcast Football Tracking: Ground-Truth Failure Audits, Fusion Diagnostics, and Controlled Ablations**

## Contents
- `benchmarks/` — Verified JSON outputs for all reported experiments:
  - `paper_v4_calib_gt_full.json` — Full SoccerNet-Calibration test split ($N=3{,}137$ valid images, per-image `reset_shot()`, live vs. replay breakdown)
  - `paper_v4_leakage_audit.json` — SHA256/dHash train/val leakage audit
  - `paper_v4_detector_full.json` & `paper_v4_ball_wbf_ablation.json` — Full validation detector & 6-policy ball-fusion benchmark ($N=2{,}996$, 1,000-resample bootstrap CIs)
  - `paper_v4_detector_paired_bootstrap.json` — Paired image-level bootstrap difference tests ($B=2{,}000$, seed $=42$)
  - `paper_v4_pass1_profile.json` — 750-frame Pass-1 latency profile (`99.92%` accounted)
  - `paper_v4_controlled_ablation.json` — One-variable-at-a-time 5-clip ablation on the fixed codebase
  - `paper_v4_soccernet_gsr_full.json` — Full 58-sequence SoccerNet-GSR-2025 validation audit + proxy-vs-GS-HOTA correlations
  - `paper_v4_soccernet_gsr_fastpath_v2.json` — Full 58-sequence domain-adapted `OSNet-AIN` + global gluing follow-up
  - `paper_v4_soccernet_gsr_heldout14_gold.json` — Un-confounded **14 strictly held-out** `SN-GSR` sequences (`A0 / A1 / B`, zero `RF-DETR` leakage, zero blank cells)
- `scripts/` — Single-source table generator (`build_paper_v4.py`), figure generators, and detector evaluation harnesses
- `kaggle/eval_paper1_gold.py` — Standalone `T4 x2` evaluation harness with built-in `--self-test`
- `paper/tables/` — Generated LaTeX tables and metric macros

## Strictly Held-Out `SN-GSR` Sequences ($N=14$, Zero `RF-DETR` Overlap)
```
SNGS-022, SNGS-026, SNGS-027, SNGS-028, SNGS-029, SNGS-035, SNGS-036,
SNGS-038, SNGS-055, SNGS-058, SNGS-079, SNGS-082, SNGS-086, SNGS-093
```

## Reproducing Tables
```bash
python scripts/build_paper_v4.py
```

## Self-Test (Kaggle Harness)
```bash
python kaggle/eval_paper1_gold.py --self-test
```

## Notes
No copyrighted broadcast footage, model weights, or private credentials are included in this repository. All quantitative claims in the manuscript are generated programmatically from the JSON artifacts in `benchmarks/`.
