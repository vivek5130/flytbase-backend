"""Honest evaluation runner executed against a manually labelled 24-frame dataset.

Computes real detection, alert, precision/recall, and dwell-time metrics directly
from the active deterministic rule engine and context memory modules.
"""

import json
from datetime import datetime
from typing import Any, Dict, List

from app.config import get_settings
from app.services.alert_engine import default_rule_config, evaluate_rules
from app.services.context_memory import build_entity_memory, build_signature_key, normalize_object_type


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    precision = round(tp / (tp + fp), 3) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 3) if (tp + fn) > 0 else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 3) if (precision + recall) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def run_evaluation() -> Dict[str, Any]:
    """Load backend/data/eval_dataset.json and run real evaluation against context memory & rules."""
    path = get_settings().eval_dataset_path
    dataset = json.loads(path.read_text(encoding="utf-8"))
    frames = dataset["frames"]
    expected_alerts = dataset["expected_alerts"]
    expected_dwell = dataset["expected_dwell_sec"]

    detections: List[Dict[str, Any]] = []
    frame_lighting_map: Dict[str, str] = {}

    det_tp = 0
    det_fp = 0
    det_fn = 0
    per_frame_results: List[Dict[str, Any]] = []

    for f in frames:
        frame_id = f["frame_id"]
        frame_lighting_map[frame_id] = f["lighting"]
        observed_at = datetime.fromisoformat(f["observed_at"])

        gt_objs = {(normalize_object_type(o["object_type"]), o["activity"]) for o in f["ground_truth_objects"]}
        pred_objs = {(normalize_object_type(o["object_type"]), o["activity"]) for o in f["predicted_objects"]}

        tp = len(gt_objs & pred_objs)
        fp = len(pred_objs - gt_objs)
        fn = len(gt_objs - pred_objs)
        det_tp += tp
        det_fp += fp
        det_fn += fn

        for idx, o in enumerate(f["predicted_objects"]):
            norm_type = normalize_object_type(o["object_type"])
            attrs = o.get("attributes") or {}
            sig, _, _ = build_signature_key(norm_type, attrs)
            detections.append(
                {
                    "id": f"eval_det_{frame_id}_{idx}",
                    "patrol_id": "eval",
                    "frame_id": frame_id,
                    "observed_at": observed_at,
                    "object_type": norm_type,
                    "attributes": attrs,
                    "activity": o["activity"],
                    "description": o.get("description", ""),
                    "zone": f["zone"],
                    "confidence": o.get("confidence"),
                    "source_mode": "vision_cached",
                    "frame_ref": frame_id,
                    "signature_key": sig,
                    "dedupe_key": f"eval:{frame_id}:{idx}",
                    "lighting": f["lighting"],
                }
            )

        per_frame_results.append(
            {
                "frame_id": frame_id,
                "zone": f["zone"],
                "lighting": f["lighting"],
                "ground_truth": [f"{o['object_type']} ({o['activity']})" for o in f["ground_truth_objects"]],
                "predicted": [f"{o['object_type']} ({o['activity']})" for o in f["predicted_objects"]],
                "status": "exact_match" if fp == 0 and fn == 0 else ("missed" if fn > 0 else "false_alarm"),
                "note": f.get("note", ""),
            }
        )

    cfg = default_rule_config()
    entities, _ = build_entity_memory(
        patrol_id="eval",
        detections=detections,
        repeat_vehicle_min_gap_sec=cfg.repeat_vehicle_min_gap_sec,
    )
    alerts, _ = evaluate_rules(
        patrol_id="eval",
        detections=detections,
        entities=entities,
        frame_lighting_map=frame_lighting_map,
        config=cfg,
    )

    pred_alert_keys = {(a["rule_id"], a["zone"]) for a in alerts}
    exp_alert_keys = {(a["rule_id"], a["zone"]) for a in expected_alerts}

    alert_tp = len(pred_alert_keys & exp_alert_keys)
    alert_fp = len(pred_alert_keys - exp_alert_keys)
    alert_fn = len(exp_alert_keys - pred_alert_keys)

    # Dwell-time accuracy comparison
    dwell_checks = []
    for sig_key, exp_sec in expected_dwell.items():
        ent = next((e for e in entities if e["signature_key"] == sig_key), None)
        est_sec = float(ent["dwell_time_sec"]) if ent else 0.0
        err_sec = round(abs(est_sec - exp_sec), 1)
        dwell_checks.append(
            {
                "entity_signature": sig_key,
                "expected_dwell_sec": exp_sec,
                "estimated_dwell_sec": est_sec,
                "absolute_error_sec": err_sec,
                "within_30s_tolerance": err_sec <= 30.0,
            }
        )

    return {
        "dataset_name": dataset["dataset_name"],
        "dataset_size_frames": len(frames),
        "methodology_note": dataset["methodology_note"],
        "detection_metrics": _prf(det_tp, det_fp, det_fn),
        "alert_metrics": _prf(alert_tp, alert_fp, alert_fn),
        "expected_alerts": expected_alerts,
        "triggered_alerts": [
            {
                "rule_id": a["rule_id"],
                "severity": a["severity"],
                "zone": a["zone"],
                "title": a["title"],
                "supporting_frame_refs": a["supporting_frame_refs"],
            }
            for a in alerts
        ],
        "dwell_time_accuracy": dwell_checks,
        "entities_correlated": [
            {
                "display_label": e["display_label"],
                "appearance_count": e["appearance_count"],
                "possible_repeat_visit": e["possible_repeat_visit"],
                "dwell_time_sec": e["dwell_time_sec"],
            }
            for e in entities
        ],
        "limitations": dataset["limitations"],
        "frames": per_frame_results,
    }
