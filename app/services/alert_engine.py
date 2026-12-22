"""Deterministic security alert engine.

ONLY this module may create alerts. Gemini may enrich explanations/actions
when configured, but must never independently trigger alerts.
"""

import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from app.config import get_settings
from app.schemas.models import RuleConfig
from app.services.context_memory import compute_entity_dwell_window, is_vehicle, normalize_object_type


def default_rule_config() -> RuleConfig:
    s = get_settings()
    return RuleConfig(
        night_start_hour=s.night_start_hour,
        night_end_hour=s.night_end_hour,
        loitering_threshold_sec=s.loitering_threshold_sec,
        repeat_vehicle_min_gap_sec=s.repeat_vehicle_min_gap_sec,
        restricted_zones=sorted(s.restricted_zone_set),
    )


def is_nighttime(dt: datetime, lighting: Optional[str], start_hour: int, end_hour: int) -> bool:
    """Return True if timestamp falls within configured nighttime window or lighting is 'night'."""
    if lighting and lighting.lower() == "night":
        return True
    hour = dt.hour
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return start_hour <= hour < end_hour


def _alert_id(patrol_id: str, dedupe_key: str) -> str:
    digest = hashlib.sha1(f"{patrol_id}::{dedupe_key}".encode("utf-8")).hexdigest()[:16]
    return f"alt_{digest}"


def _zone_label(zone: str) -> str:
    return zone.replace("_", " ").title()


def _format_duration(seconds: float) -> str:
    secs = int(round(seconds))
    mins, rem = divmod(secs, 60)
    if mins and rem:
        return f"{mins}m {rem}s"
    if mins:
        return f"{mins}m"
    return f"{rem}s"


def evaluate_rules(
    *,
    patrol_id: str,
    detections: List[Dict[str, Any]],
    entities: List[Dict[str, Any]],
    frame_lighting_map: Dict[str, str],
    config: Optional[RuleConfig] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Evaluate all 4 deterministic rules against normalized detections and entity memory.

    Returns (alerts, rule_evaluation_notes).
    """
    cfg = config or default_rule_config()
    restricted = {z.strip().lower().replace(" ", "_") for z in cfg.restricted_zones}
    entity_by_sig = {e["signature_key"]: e for e in entities}

    alerts: List[Dict[str, Any]] = []
    notes: List[str] = []
    seen_dedupe: set[str] = set()

    def add_alert(alert: Dict[str, Any]) -> None:
        if alert["dedupe_key"] in seen_dedupe:
            return
        seen_dedupe.add(alert["dedupe_key"])
        alerts.append(alert)

    # Group detections by signature for context rules
    dets_by_sig: Dict[str, List[Dict[str, Any]]] = {}
    for d in sorted(detections, key=lambda x: x["observed_at"]):
        dets_by_sig.setdefault(d["signature_key"], []).append(d)

    # ------------------------------------------------------------------
    # Rule 1: Person near main gate during nighttime
    # ------------------------------------------------------------------
    gate_zones = {"main_gate", "gate", "front_gate", "entry_gate"}
    for det in sorted(detections, key=lambda x: x["observed_at"]):
        obj = normalize_object_type(det["object_type"])
        zone = det["zone"].lower().strip().replace(" ", "_")
        lighting = frame_lighting_map.get(det["frame_id"], det.get("lighting", "day"))
        if obj == "person" and zone in gate_zones and is_nighttime(
            det["observed_at"], lighting, cfg.night_start_hour, cfg.night_end_hour
        ):
            ent = entity_by_sig.get(det["signature_key"])
            dedupe = f"{patrol_id}:NIGHT_GATE_PERSON:{det['frame_id']}:{det['signature_key']}"
            time_str = det["observed_at"].strftime("%H:%M:%S")
            add_alert(
                {
                    "id": _alert_id(patrol_id, dedupe),
                    "patrol_id": patrol_id,
                    "rule_id": "NIGHT_GATE_PERSON",
                    "rule_name": "Nighttime Main Gate Presence",
                    "severity": "high",
                    "title": f"Person detected near {_zone_label(zone)} at {time_str} (night)",
                    "explanation": (
                        f"Rule NIGHT_GATE_PERSON triggered because a person was observed in zone "
                        f"'{zone}' during nighttime hours ({cfg.night_start_hour:02d}:00–{cfg.night_end_hour:02d}:00) "
                        f"or under night lighting. Observation: {det['description']}"
                    ),
                    "recommended_action": (
                        "Verify authorization via gate intercom/access logs, keep the drone tracking at safe "
                        "standoff altitude, and dispatch on-site security if the individual cannot be identified."
                    ),
                    "enrichment_note": None,
                    "triggered_at": det["observed_at"],
                    "zone": zone,
                    "entity_id": ent["id"] if ent else None,
                    "supporting_frame_ids": [det["frame_id"]],
                    "supporting_frame_refs": [det["frame_ref"]],
                    "context": {
                        "lighting": lighting,
                        "activity": det["activity"],
                        "night_window": f"{cfg.night_start_hour:02d}:00-{cfg.night_end_hour:02d}:00",
                    },
                    "source_mode": det["source_mode"],
                    "acknowledged": False,
                    "dedupe_key": dedupe,
                }
            )
            notes.append(f"NIGHT_GATE_PERSON fired on {det['frame_ref']} ({time_str}).")

    # ------------------------------------------------------------------
    # Rule 2: Possible repeated vehicle appearances
    # ------------------------------------------------------------------
    for sig, det_list in dets_by_sig.items():
        if not det_list:
            continue
        obj = normalize_object_type(det_list[0]["object_type"])
        if not is_vehicle(obj):
            continue
        ent = entity_by_sig.get(sig)
        if not ent or not ent.get("possible_repeat_visit"):
            continue

        # Identify the reappearance frame (first detection after configured gap, or explicit return)
        trigger_det = det_list[-1]
        gap_sec = 0.0
        for i in range(1, len(det_list)):
            g = (det_list[i]["observed_at"] - det_list[i - 1]["observed_at"]).total_seconds()
            if g >= cfg.repeat_vehicle_min_gap_sec or any(
                w in str(det_list[i].get("activity", "")).lower() for w in ("return", "re-enter", "reappear")
            ):
                trigger_det = det_list[i]
                gap_sec = max(gap_sec, g)
                break

        frame_ids = list(dict.fromkeys([d["frame_id"] for d in det_list]))
        frame_refs = list(dict.fromkeys([d["frame_ref"] for d in det_list]))
        dedupe = f"{patrol_id}:REPEAT_VEHICLE:{sig}"
        has_plate = bool(ent.get("attributes", {}).get("license_plate"))
        match_phrase = "matching license plate" if has_plate else "similar-looking"
        gap_label = _format_duration(gap_sec) if gap_sec > 0 else "separate pass"
        add_alert(
            {
                "id": _alert_id(patrol_id, dedupe),
                "patrol_id": patrol_id,
                "rule_id": "REPEAT_VEHICLE",
                "rule_name": "Possible Repeated Vehicle Appearance",
                "severity": "medium",
                "title": f"Possible repeat visit: {ent['display_label']} ({len(det_list)} sightings)",
                "explanation": (
                    f"Rule REPEAT_VEHICLE triggered because a {match_phrase} vehicle ({ent['display_label']}) "
                    f"appeared {len(det_list)} times across frames {', '.join(frame_refs)} "
                    f"with a gap of {gap_label} (threshold: {_format_duration(cfg.repeat_vehicle_min_gap_sec)}). "
                    f"Note: {ent['match_confidence_note']}"
                ),
                "recommended_action": (
                    "Review supporting frames side by side to check whether it is the same vehicle or a similar model. "
                    "Cross-check expected deliveries or contractor schedules before escalating."
                ),
                "enrichment_note": None,
                "triggered_at": trigger_det["observed_at"],
                "zone": trigger_det["zone"],
                "entity_id": ent["id"],
                "supporting_frame_ids": frame_ids,
                "supporting_frame_refs": frame_refs,
                "context": {
                    "appearance_count": len(det_list),
                    "gap_sec": round(gap_sec, 1),
                    "threshold_sec": cfg.repeat_vehicle_min_gap_sec,
                    "cautious_match": not has_plate,
                    "zones": ent["zones"],
                },
                "source_mode": trigger_det["source_mode"],
                "acknowledged": False,
                "dedupe_key": dedupe,
            }
        )
        notes.append(f"REPEAT_VEHICLE fired for {ent['display_label']} across {', '.join(frame_refs)}.")

    # ------------------------------------------------------------------
    # Rule 3: Loitering beyond configured duration
    # ------------------------------------------------------------------
    for sig, det_list in dets_by_sig.items():
        if not det_list:
            continue
        obj = normalize_object_type(det_list[0]["object_type"])
        if obj != "person":
            continue
        ent = entity_by_sig.get(sig)
        segments = compute_entity_dwell_window(det_list)
        for seg in segments:
            duration = float(seg["duration_sec"])
            explicit_loiter = any(
                "loiter" in str(d.get("activity", "")).lower() for d in seg["detections"]
            )
            if duration >= cfg.loitering_threshold_sec or (
                explicit_loiter and duration >= cfg.loitering_threshold_sec * 0.75
            ):
                seg_dets = seg["detections"]
                last_det = seg_dets[-1]
                frame_ids = list(dict.fromkeys([d["frame_id"] for d in seg_dets]))
                frame_refs = list(dict.fromkeys([d["frame_ref"] for d in seg_dets]))
                dedupe = f"{patrol_id}:LOITERING:{sig}:{seg['zone']}:{int(seg['start'].timestamp())}"
                lighting = frame_lighting_map.get(last_det["frame_id"], last_det.get("lighting", "day"))
                severity = "high" if is_nighttime(
                    last_det["observed_at"], lighting, cfg.night_start_hour, cfg.night_end_hour
                ) else "medium"
                add_alert(
                    {
                        "id": _alert_id(patrol_id, dedupe),
                        "patrol_id": patrol_id,
                        "rule_id": "LOITERING",
                        "rule_name": "Extended Dwell / Loitering",
                        "severity": severity,
                        "title": f"Possible loitering at {_zone_label(seg['zone'])} ({_format_duration(duration)})",
                        "explanation": (
                            f"Rule LOITERING triggered because {ent['display_label'] if ent else 'a person'} "
                            f"remained in zone '{seg['zone']}' for an estimated {_format_duration(duration)} "
                            f"(threshold: {_format_duration(cfg.loitering_threshold_sec)}) across frames "
                            f"{', '.join(frame_refs)}. Grouping is based on visual cues only."
                        ),
                        "recommended_action": (
                            "Inspect the frame sequence for purposeful work (e.g., maintenance or delivery). "
                            "If unscheduled, request visual confirmation or issue a verbal deterrent."
                        ),
                        "enrichment_note": None,
                        "triggered_at": last_det["observed_at"],
                        "zone": seg["zone"],
                        "entity_id": ent["id"] if ent else None,
                        "supporting_frame_ids": frame_ids,
                        "supporting_frame_refs": frame_refs,
                        "context": {
                            "estimated_dwell_sec": round(duration, 1),
                            "threshold_sec": cfg.loitering_threshold_sec,
                            "lighting": lighting,
                            "observation_count": len(seg_dets),
                        },
                        "source_mode": last_det["source_mode"],
                        "acknowledged": False,
                        "dedupe_key": dedupe,
                    }
                )
                notes.append(f"LOITERING fired in {seg['zone']} (dwell {_format_duration(duration)}).")

    # ------------------------------------------------------------------
    # Rule 4: Restricted-zone activity
    # ------------------------------------------------------------------
    for det in sorted(detections, key=lambda x: x["observed_at"]):
        zone = det["zone"].lower().strip().replace(" ", "_")
        if zone not in restricted:
            continue
        ent = entity_by_sig.get(det["signature_key"])
        obj = normalize_object_type(det["object_type"])
        severity = "critical" if obj == "person" else "high"
        dedupe = f"{patrol_id}:RESTRICTED_ZONE:{det['frame_id']}:{det['signature_key']}"
        add_alert(
            {
                "id": _alert_id(patrol_id, dedupe),
                "patrol_id": patrol_id,
                "rule_id": "RESTRICTED_ZONE",
                "rule_name": "Restricted Zone Activity",
                "severity": severity,
                "title": f"{obj.replace('_', ' ').title()} in restricted zone: {_zone_label(zone)}",
                "explanation": (
                    f"Rule RESTRICTED_ZONE triggered because '{obj}' activity was observed inside "
                    f"configured restricted zone '{zone}'. Observation: {det['description']}"
                ),
                "recommended_action": (
                    "Escalate immediately to the shift supervisor, verify badge/work-order clearance "
                    "for the restricted area, and preserve the supporting frame evidence."
                ),
                "enrichment_note": None,
                "triggered_at": det["observed_at"],
                "zone": zone,
                "entity_id": ent["id"] if ent else None,
                "supporting_frame_ids": [det["frame_id"]],
                "supporting_frame_refs": [det["frame_ref"]],
                "context": {
                    "restricted_zones": sorted(restricted),
                    "activity": det["activity"],
                    "object_type": obj,
                },
                "source_mode": det["source_mode"],
                "acknowledged": False,
                "dedupe_key": dedupe,
            }
        )
        notes.append(f"RESTRICTED_ZONE fired for {obj} in {zone} ({det['frame_ref']}).")

    if not alerts:
        notes.append("No deterministic security rules triggered — activity appears within normal parameters.")

    alerts.sort(key=lambda a: a["triggered_at"])
    return alerts, notes
