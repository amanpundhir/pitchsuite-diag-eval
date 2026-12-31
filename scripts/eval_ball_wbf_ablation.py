"""Ball-fusion WBF ablation helper synced with FULL val (N=2,996).

If benchmarks/paper_v4_detector_full.json already exists, extracts and writes the
dedicated 6-policy ball-fusion + cap-fix view to benchmarks/paper_v4_ball_wbf_ablation.json
without redundant GPU inference. Otherwise delegates to eval_detector_wbf_val.main().
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DET_FULL = ROOT / "benchmarks" / "paper_v4_detector_full.json"
OUT_PATH = ROOT / "benchmarks" / "paper_v4_ball_wbf_ablation.json"

POLICY_KEYS = [
    "wbf_old_cap40",
    "wbf_cap120",
    "wbf_yolo_solo_ball",
    "wbf_rf_gate_035",
    "wbf_rf_gate_050",
    "wbf_old_cap40_yolo_solo_ball",
]


def main() -> None:
    if not DET_FULL.exists():
        import eval_detector_wbf_val

        eval_detector_wbf_val.main()
    data = json.loads(DET_FULL.read_text(encoding="utf-8"))
    models = data["models"]
    policies = {}
    for k in POLICY_KEYS:
        if k not in models:
            continue
        m = models[k]
        policies[k] = {
            "description": m.get("description", k),
            "micro_precision": m["micro_precision"],
            "micro_recall": m["micro_recall"],
            "micro_f1": m["micro_f1"],
            "micro_f1_ci95": m["micro_f1_ci95"],
            "ball": m["per_class"]["ball"],
            "per_class": m["per_class"],
        }
    best_key = max(policies.items(), key=lambda kv: (kv[1]["ball"]["f1"], kv[1]["micro_f1"]))[0]
    out = {
        "source_json": str(DET_FULL.relative_to(ROOT)).replace("\\", "/"),
        "dataset": data["dataset"],
        "total_val_images": data["total_val_images"],
        "n_evaluated_images": data["n_evaluated_images"],
        "iou_threshold": data["iou_threshold"],
        "bootstrap_resamples": data["bootstrap_resamples"],
        "gt_counts_full_val": data["gt_counts_full_val"],
        "gt_ball_size_audit_1080p_equiv": data["gt_ball_size_audit_1080p_equiv"],
        "best_ball_policy": best_key,
        "policies": policies,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED: {OUT_PATH} (best_ball_policy={best_key})")


if __name__ == "__main__":
    main()
