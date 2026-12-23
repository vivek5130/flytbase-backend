"""Deterministic security alert engine with toggleable built-in & custom rules.

ONLY this module may create alerts. Gemini may enrich explanations/actions
when configured, but must never independently trigger alerts.
"""

import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from app.config import get_settings
from app.schemas.models import BuiltinRuleMeta, DEFAULT_BUILTIN_RULE_IDS, RuleConfig
from app.services.context_memory import compute_entity_dwell_window, is_vehicle, normalize_object_type

BUILTIN_RULES: List[BuiltinRuleMeta] = [
    BuiltinRuleMeta(
        id="NIGHT_GATE_PERSON",
        name="Nighttime Main Gate Person",
        description="Alert when a person is spotted near the main gate during nighttime.",
        default_severity="high",
    ),
    BuiltinRuleMeta(
        id="NIGHT_PERIMETER_PERSON",
        name="Nighttime Property Person",
        description="Alert when a person is spotted at night in driveway, garage, parking lot, yard, or perimeter.",
        default_severity="high",
    ),
    BuiltinRuleMeta(
        id="NIGHT_VEHICLE_DEPARTURE",
        name="Night Vehicle Departure / Theft Risk",
        description="Alert when a parked vehicle leaves at night after a person appeared nearby in the same zone.",
        default_severity="critical",
    ),
    BuiltinRuleMeta(
        id="REPEAT_VEHICLE",
        name="Repeated Vehicle Visit",
        description="Alert when a similar-looking moving vehicle reappears after the repeat gap threshold.",
        default_severity="medium",
    ),
    BuiltinRuleMeta(
        id="LOITERING",
        name="Extended Dwell / Loitering",
        description="Alert when a person stays in the same zone longer than the configured dwell threshold.",
        default_severity="medium",
    ),
    BuiltinRuleMeta(
        id="RESTRICTED_ZONE",
        name="Restricted Zone Activity",
        description="Alert on any person or vehicle inside configured restricted zones.",
        default_severity="critical",
    ),
]


def default_rule_config() -> RuleConfig:
    s = get_settings()
    return RuleConfig(
        night_start_hour=s.night_start_hour,
        night_end_hour=s.night_end_hour,
        loitering_threshold_sec=s.loitering_threshold_sec,
        repeat_vehicle_min_gap_sec=s.repeat_vehicle_min_gap_sec,
        restricted_zones=sorted(s.restricted_zone_set),
        enabled_rules=list(DEFAULT_BUILTIN_RULE_IDS),
        custom_rules=[],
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
    """Evaluate enabled built-in + custom deterministic rules against detections and entity memory.

    Returns (alerts, rule_evaluation_notes).
    """
    cfg = config or default_rule_config()
    enabled = set(cfg.enabled_rules)
    restricted = {z.strip().lower().replace(" ", "_") for z in cfg.restricted_zones}
    gate_zones = {"main_gate", "gate", "front_gate", "entry_gate"}
    perimeter_zones = {"driveway", "garage", "parking_lot", "warehouse_yard", "loading_bay", "north_fence", "perimeter"}
    entity_by_sig = {e["signature_key"]: e for e in entities}

    ordered_dets = sorted(detections, key=lambda x: x["observed_at"])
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
    for d in ordered_dets:
        dets_by_sig.setdefault(d["signature_key"], []).append(d)

    # ------------------------------------------------------------------
    # Rule 1: Person near main gate during nighttime
    # ------------------------------------------------------------------
    if "NIGHT_GATE_PERSON" in enabled:
        for det in ordered_dets:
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
                        "rule_name": "Nighttime Main Gate Person",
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
    # Rule 2: Person on property perimeter/driveway/yard at night (grouped once per entity+zone)
    # ------------------------------------------------------------------
    if "NIGHT_PERIMETER_PERSON" in enabled:
        for sig, det_list in dets_by_sig.items():
            if normalize_object_type(det_list[0]["object_type"]) != "person":
                continue
            night_perim = [
                d
                for d in det_list
                if d["zone"].lower().strip().replace(" ", "_") in perimeter_zones
                and d["zone"].lower().strip().replace(" ", "_") not in restricted
                and d["zone"].lower().strip().replace(" ", "_") not in gate_zones
                and is_nighttime(
                    d["observed_at"],
                    frame_lighting_map.get(d["frame_id"], d.get("lighting", "day")),
                    cfg.night_start_hour,
                    cfg.night_end_hour,
                )
            ]
            if not night_perim:
                continue
            ent = entity_by_sig.get(sig)
            first = night_perim[0]
            zones = list(dict.fromkeys([d["zone"].lower().strip().replace(" ", "_") for d in night_perim]))
            frame_ids = list(dict.fromkeys([d["frame_id"] for d in night_perim]))
            frame_refs = list(dict.fromkeys([d["frame_ref"] for d in night_perim]))
            has_loiter = any(
                any(k in str(d.get("activity", "")).lower() for k in ("loiter", "standing", "crouch", "tamper"))
                for d in night_perim
            )
            severity = "high" if has_loiter or len(night_perim) >= 2 else "medium"
            dedupe = f"{patrol_id}:NIGHT_PERIMETER_PERSON:{sig}"
            label = ent["display_label"] if ent else "Unidentified person"
            add_alert(
                {
                    "id": _alert_id(patrol_id, dedupe),
                    "patrol_id": patrol_id,
                    "rule_id": "NIGHT_PERIMETER_PERSON",
                    "rule_name": "Nighttime Property Person",
                    "severity": severity,
                    "title": f"{label} spotted in {_zone_label(zones[0])} at night ({len(night_perim)} frame(s))",
                    "explanation": (
                        f"Rule NIGHT_PERIMETER_PERSON triggered because {label} was observed during nighttime "
                        f"across {', '.join(zones)} in frames {', '.join(frame_refs)}. "
                        f"Sample observation: {first['description']}"
                    ),
                    "recommended_action": (
                        "Review supporting night frames immediately, check exterior motion lighting, "
                        "and confirm whether an authorized occupant or guard is on site."
                    ),
                    "enrichment_note": None,
                    "triggered_at": first["observed_at"],
                    "zone": zones[0],
                    "entity_id": ent["id"] if ent else None,
                    "supporting_frame_ids": frame_ids,
                    "supporting_frame_refs": frame_refs,
                    "context": {
                        "observation_count": len(night_perim),
                        "zones": zones,
                        "loitering_or_standing": has_loiter,
                    },
                    "source_mode": first["source_mode"],
                    "acknowledged": False,
                    "dedupe_key": dedupe,
                }
            )
            notes.append(f"NIGHT_PERIMETER_PERSON fired for {label} across {', '.join(frame_refs)}.")

    # ------------------------------------------------------------------
    # Rule 3: Possible Night Vehicle Departure / Theft Risk
    # ------------------------------------------------------------------
    if "NIGHT_VEHICLE_DEPARTURE" in enabled:
        # Build ordered timeline of frames that actually have detections so we detect disappearance cleanly
        frame_order_ts: Dict[str, datetime] = {}
        for d in ordered_dets:
            frame_order_ts.setdefault(d["frame_id"], d["observed_at"])
        ordered_frame_ids = [fid for fid, _ in sorted(frame_order_ts.items(), key=lambda kv: kv[1])]
        frame_idx_map = {fid: idx for idx, fid in enumerate(ordered_frame_ids)}

        # Identify frames with a person at night per zone
        night_person_zones: Dict[str, List[Dict[str, Any]]] = {}
        for d in ordered_dets:
            if normalize_object_type(d["object_type"]) == "person":
                z = d["zone"].lower().strip().replace(" ", "_")
                if is_nighttime(
                    d["observed_at"],
                    frame_lighting_map.get(d["frame_id"], d.get("lighting", "day")),
                    cfg.night_start_hour,
                    cfg.night_end_hour,
                ):
                    night_person_zones.setdefault(z, []).append(d)

        for sig, det_list in dets_by_sig.items():
            if not is_vehicle(normalize_object_type(det_list[0]["object_type"])):
                continue
            parked_night = [
                d
                for d in det_list
                if "park" in str(d.get("activity", "")).lower()
                and is_nighttime(
                    d["observed_at"],
                    frame_lighting_map.get(d["frame_id"], d.get("lighting", "day")),
                    cfg.night_start_hour,
                    cfg.night_end_hour,
                )
            ]
            if len(parked_night) < 2:
                continue
            last_seen = parked_night[-1]
            z = last_seen["zone"].lower().strip().replace(" ", "_")
            last_pos = frame_idx_map.get(last_seen["frame_id"], -1)
            # Must have at least one subsequent active frame in the same zone where this vehicle is no longer seen
            later_same_zone = [
                d
                for d in ordered_dets
                if frame_idx_map.get(d["frame_id"], -1) > last_pos
                and d["zone"].lower().strip().replace(" ", "_") == z
                and d["signature_key"] != sig
            ]
            people_near = night_person_zones.get(z, [])
            if not later_same_zone or not people_near:
                continue

            # Ensure at least one person was present before or during departure in that zone
            near_before_or_during = [p for p in people_near if p["observed_at"] <= last_seen["observed_at"]]
            if not near_before_or_during:
                continue

            ent = entity_by_sig.get(sig)
            headlights_note = any(
                "headlight" in str(d.get("description", "")).lower() for d in parked_night
            )
            dedupe = f"{patrol_id}:NIGHT_VEHICLE_DEPARTURE:{sig}:{z}"
            frame_ids = list(
                dict.fromkeys([near_before_or_during[0]["frame_id"], last_seen["frame_id"], later_same_zone[0]["frame_id"]])
            )
            frame_refs = list(
                dict.fromkeys([near_before_or_during[0]["frame_ref"], last_seen["frame_ref"], later_same_zone[0]["frame_ref"]])
            )
            label = ent["display_label"] if ent else "Parked vehicle"
            add_alert(
                {
                    "id": _alert_id(patrol_id, dedupe),
                    "patrol_id": patrol_id,
                    "rule_id": "NIGHT_VEHICLE_DEPARTURE",
                    "rule_name": "Night Vehicle Departure / Theft Risk",
                    "severity": "critical",
                    "title": f"Possible unauthorized departure: {label} left {_zone_label(z)} at night",
                    "explanation": (
                        f"Rule NIGHT_VEHICLE_DEPARTURE triggered because {label} was parked at night in '{z}' "
                        f"with person activity nearby ({near_before_or_during[0]['frame_ref']}), "
                        f"{'headlights turned on, ' if headlights_note else ''}"
                        f"and the vehicle disappeared by frame {later_same_zone[0]['frame_ref']}. "
                        f"Verify whether this departure was authorized."
                    ),
                    "recommended_action": (
                        "Immediately verify vehicle status with the owner, preserve all video evidence frames "
                        f"({', '.join(frame_refs)}), and alert local authorities if the departure is unauthorized."
                    ),
                    "enrichment_note": None,
                    "triggered_at": last_seen["observed_at"],
                    "zone": z,
                    "entity_id": ent["id"] if ent else None,
                    "supporting_frame_ids": frame_ids,
                    "supporting_frame_refs": frame_refs,
                    "context": {
                        "headlights_observed": headlights_note,
                        "people_sightings_in_zone": len(near_before_or_during),
                        "last_seen_frame": last_seen["frame_ref"],
                        "absent_in_frame": later_same_zone[0]["frame_ref"],
                    },
                    "source_mode": last_seen["source_mode"],
                    "acknowledged": False,
                    "dedupe_key": dedupe,
                }
            )
            notes.append(f"NIGHT_VEHICLE_DEPARTURE fired for {label} in {z}.")

    # ------------------------------------------------------------------
    # Rule 4: Possible repeated vehicle appearances
    # ------------------------------------------------------------------
    if "REPEAT_VEHICLE" in enabled:
        for sig, det_list in dets_by_sig.items():
            if not det_list:
                continue
            obj = normalize_object_type(det_list[0]["object_type"])
            if not is_vehicle(obj):
                continue
            ent = entity_by_sig.get(sig)
            if not ent or not ent.get("possible_repeat_visit"):
                continue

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
                    "rule_name": "Repeated Vehicle Visit",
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
    # Rule 5: Loitering beyond configured duration
    # ------------------------------------------------------------------
    if "LOITERING" in enabled:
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
                    severity = (
                        "high"
                        if is_nighttime(last_det["observed_at"], lighting, cfg.night_start_hour, cfg.night_end_hour)
                        else "medium"
                    )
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
    # Rule 6: Restricted-zone activity
    # ------------------------------------------------------------------
    if "RESTRICTED_ZONE" in enabled:
        for det in ordered_dets:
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

    # ------------------------------------------------------------------
    # Custom User-Defined Rules
    # ------------------------------------------------------------------
    for rule in cfg.custom_rules:
        if not rule.enabled:
            continue
        r_obj = (rule.object_type or "any").strip().lower()
        r_zone = (rule.zone or "any").strip().lower().replace(" ", "_")
        r_act = (rule.activity or "any").strip().lower()
        r_kw = (rule.keyword or "").strip().lower()

        matched: List[Dict[str, Any]] = []
        for det in ordered_dets:
            obj = normalize_object_type(det["object_type"])
            zone = det["zone"].lower().strip().replace(" ", "_")
            lighting = frame_lighting_map.get(det["frame_id"], det.get("lighting", "day"))
            night_flag = is_nighttime(det["observed_at"], lighting, cfg.night_start_hour, cfg.night_end_hour)

            if r_obj != "any":
                if r_obj == "vehicle" and not is_vehicle(obj):
                    continue
                if r_obj != "vehicle" and obj != normalize_object_type(r_obj):
                    continue
            if r_zone != "any" and zone != r_zone:
                continue
            if rule.time_scope == "night" and not night_flag:
                continue
            if rule.time_scope == "day" and night_flag:
                continue
            if r_act != "any" and r_act not in str(det.get("activity", "")).lower():
                continue
            if r_kw:
                hay = f"{det.get('description', '')} {det.get('activity', '')} {det.get('attributes', {})}".lower()
                if r_kw not in hay:
                    continue
            matched.append(det)

        if not matched:
            continue
        first = matched[0]
        frame_ids = list(dict.fromkeys([d["frame_id"] for d in matched]))
        frame_refs = list(dict.fromkeys([d["frame_ref"] for d in matched]))
        rule_tag = f"CUSTOM:{rule.id.upper()}"
        dedupe = f"{patrol_id}:{rule_tag}"
        add_alert(
            {
                "id": _alert_id(patrol_id, dedupe),
                "patrol_id": patrol_id,
                "rule_id": rule_tag,
                "rule_name": rule.name,
                "severity": rule.severity,
                "title": f"{rule.name} ({len(matched)} match{'es' if len(matched) > 1 else ''})",
                "explanation": (
                    f"Custom rule '{rule.name}' matched {len(matched)} observation(s) across frames "
                    f"{', '.join(frame_refs)}. First match: {first['description']}"
                ),
                "recommended_action": (
                    "Inspect the supporting frames to verify this custom-rule match and escalate if unexpected."
                ),
                "enrichment_note": None,
                "triggered_at": first["observed_at"],
                "zone": first["zone"],
                "entity_id": entity_by_sig.get(first["signature_key"], {}).get("id"),
                "supporting_frame_ids": frame_ids,
                "supporting_frame_refs": frame_refs,
                "context": {
                    "custom_rule": rule.model_dump(),
                    "match_count": len(matched),
                },
                "source_mode": first["source_mode"],
                "acknowledged": False,
                "dedupe_key": dedupe,
            }
        )
        notes.append(f"Custom rule '{rule.name}' fired across {', '.join(frame_refs)}.")

    if not alerts:
        notes.append("No deterministic security rules triggered — activity appears within normal parameters.")

    alerts.sort(key=lambda a: a["triggered_at"])
    return alerts, notes
