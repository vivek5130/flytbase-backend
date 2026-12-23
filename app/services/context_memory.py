"""Context memory: cautious entity matching, repeat-visit tracking, and dwell-time estimation."""

import hashlib
from datetime import datetime
from typing import Any, Dict, List, Tuple

VEHICLE_TYPES = {"vehicle", "pickup_truck", "truck", "van", "suv", "sedan", "car", "motorcycle"}


def normalize_object_type(raw: str) -> str:
    t = (raw or "unknown").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "pickup": "pickup_truck",
        "ford_f150": "pickup_truck",
        "f150": "pickup_truck",
        "truck": "pickup_truck",
        "automobile": "sedan",
        "human": "person",
        "individual": "person",
        "pedestrian": "person",
    }
    return aliases.get(t, t)


def is_vehicle(object_type: str) -> bool:
    return normalize_object_type(object_type) in VEHICLE_TYPES


def normalize_clothing(raw: str) -> str:
    """Collapse minor VLM phrasing differences so the same person isn't fragmented across entities."""
    c = (raw or "").strip().lower()
    if not c:
        return ""
    for suffix in (" and pants", " and trousers", " or coat", " and jeans", " and dark pants", " and dark trousers"):
        if c.endswith(suffix):
            c = c[: -len(suffix)].strip()
    if "dark" in c and any(w in c for w in ("jacket", "coat", "hoodie", "top")):
        return "dark jacket"
    if "grey" in c or "gray" in c:
        if "hoodie" in c or "hooded" in c or "sweatshirt" in c:
            return "grey hoodie"
    if "hooded sweatshirt" in c:
        return "grey hoodie"
    if "high-vis" in c or "high vis" in c or "hi-vis" in c:
        return "high-vis vest"
    return c


def build_signature_key(object_type: str, attributes: Dict[str, Any]) -> Tuple[str, str, str]:
    """Compute a conservative signature key for grouping similar detections.

    Returns (signature_key, display_label, match_basis).
    Never claims confirmed identity without a unique identifier like a plate number.
    """
    norm_type = normalize_object_type(object_type)
    color = str(attributes.get("color") or "").strip().lower()
    make_model = str(attributes.get("make_model") or "").strip().lower()
    clothing = normalize_clothing(str(attributes.get("clothing") or ""))
    plate = str(attributes.get("license_plate") or "").strip().upper()
    role = str(attributes.get("role_hint") or "").strip().lower()

    if plate:
        sig = f"{norm_type}:plate:{plate}"
        label = f"{color.title()} {make_model.title() or norm_type.replace('_', ' ').title()} ({plate})".strip()
        return sig, label, "license_plate_exact"

    if is_vehicle(norm_type):
        parts = [norm_type]
        basis_parts = ["vehicle_type"]
        if color:
            parts.append(color)
            basis_parts.append("color")
        if make_model:
            parts.append(make_model.replace(" ", "_"))
            basis_parts.append("make_model")
        sig = ":".join(parts)
        label_parts = [p for p in [color.title(), make_model.title() if make_model else norm_type.replace("_", " ").title()] if p]
        return sig, " ".join(label_parts), "+".join(basis_parts)

    if norm_type == "person":
        parts = ["person"]
        basis_parts = ["object_type"]
        if clothing:
            parts.append(clothing.replace(" ", "_"))
            basis_parts.append("clothing")
        if role:
            parts.append(role.replace(" ", "_"))
            basis_parts.append("role_hint")
        if len(parts) == 1:
            parts.append("unspecified")
        sig = ":".join(parts)
        descriptor = clothing.title() if clothing else (role.title() if role else "Unidentified")
        return sig, f"Person ({descriptor})", "+".join(basis_parts)

    sig = f"{norm_type}:{color or 'generic'}"
    label = f"{color.title()} {norm_type.replace('_', ' ').title()}".strip()
    return sig, label, "type+color"


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("::".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def build_entity_memory(
    *,
    patrol_id: str,
    detections: List[Dict[str, Any]],
    repeat_vehicle_min_gap_sec: int = 180,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Aggregate detections into cautious entity histories and observation links.

    Computes:
    - first/last observed timestamps
    - appearance count
    - possible repeat visit (when a vehicle reappears after a gap or across distinct sessions)
    - estimated dwell time (summing contiguous same-zone windows + single-event dwell hints)
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for det in sorted(detections, key=lambda d: d["observed_at"]):
        grouped.setdefault(det["signature_key"], []).append(det)

    entities: List[Dict[str, Any]] = []
    entity_observations: List[Dict[str, Any]] = []

    for sig, det_list in grouped.items():
        first = det_list[0]
        last = det_list[-1]
        norm_type = normalize_object_type(first["object_type"])
        _, display_label, match_basis = build_signature_key(norm_type, first["attributes"])
        entity_id = _stable_id("ent", patrol_id, sig)

        zones: List[str] = []
        frame_refs: List[str] = []
        merged_attrs: Dict[str, Any] = {}
        has_plate = False

        # Compute dwell time conservatively: sum intervals within <= 600s in the same zone
        # plus any explicit dwell_hint_sec provided on an observation (e.g., manual event test).
        dwell_sec = 0.0
        possible_repeat = False
        max_gap_sec = 0.0

        for idx, det in enumerate(det_list):
            if det["zone"] not in zones:
                zones.append(det["zone"])
            if det["frame_ref"] not in frame_refs:
                frame_refs.append(det["frame_ref"])
            for k, v in (det.get("attributes") or {}).items():
                if v not in (None, "", []):
                    merged_attrs[k] = v
            if det.get("attributes", {}).get("license_plate"):
                has_plate = True

            dwell_hint = det.get("attributes", {}).get("dwell_hint_sec")
            if isinstance(dwell_hint, (int, float)) and dwell_hint > dwell_sec:
                dwell_sec = max(dwell_sec, float(dwell_hint))

            if idx > 0:
                prev = det_list[idx - 1]
                gap = (det["observed_at"] - prev["observed_at"]).total_seconds()
                if gap > max_gap_sec:
                    max_gap_sec = gap
                if det["zone"] == prev["zone"] and 0 <= gap <= 600:
                    dwell_sec += gap
                if is_vehicle(norm_type) and gap >= repeat_vehicle_min_gap_sec:
                    prev_act = str(prev.get("activity", "")).lower()
                    curr_act = str(det.get("activity", "")).lower()
                    same_zone_parked = (
                        det["zone"] == prev["zone"]
                        and prev_act in {"parked", "unloading", "stopped"}
                        and curr_act in {"parked", "unloading", "stopped"}
                    )
                    if not same_zone_parked:
                        possible_repeat = True
                elif not is_vehicle(norm_type) and gap >= repeat_vehicle_min_gap_sec * 2:
                    possible_repeat = True

        # Also recognize distinct appearances in different frames when vehicle is explicitly seen leaving & returning
        if is_vehicle(norm_type) and len(det_list) >= 2 and not possible_repeat:
            activities = [str(d.get("activity", "")).lower() for d in det_list]
            if any("return" in a or "re-enter" in a or "reappear" in a for a in activities):
                possible_repeat = True

        if has_plate:
            confidence_note = (
                "Matched by license plate attribute extracted from observation; still subject to visual verification."
            )
            is_possible_match = False
        elif is_vehicle(norm_type) and len(det_list) > 1:
            confidence_note = (
                "Possible match based on visual attributes (type/color/model). "
                "Without a verified license plate, treat repeated appearances as similar-looking vehicles rather than confirmed identical."
            )
            is_possible_match = True
        elif norm_type == "person" and len(det_list) > 1:
            confidence_note = (
                "Grouped as a possible returning or continuing person using clothing/description cues only — "
                "no biometric or facial recognition is performed."
            )
            is_possible_match = True
        else:
            confidence_note = "Single observation recorded; no cross-frame identity link asserted."
            is_possible_match = False

        # Compute max same-zone continuous span cleanly
        if len(det_list) >= 2 and dwell_sec == 0.0:
            dwell_sec = max(
                0.0,
                round((last["observed_at"] - first["observed_at"]).total_seconds(), 1),
            ) if max_gap_sec <= 600 else 0.0

        entities.append(
            {
                "id": entity_id,
                "patrol_id": patrol_id,
                "object_type": norm_type,
                "display_label": display_label,
                "signature_key": sig,
                "attributes": merged_attrs,
                "first_seen_at": first["observed_at"],
                "last_seen_at": last["observed_at"],
                "appearance_count": len(det_list),
                "possible_repeat_visit": possible_repeat,
                "dwell_time_sec": round(dwell_sec, 1),
                "match_confidence_note": confidence_note,
                "zones": zones,
                "frame_refs": frame_refs,
            }
        )

        for det in det_list:
            entity_observations.append(
                {
                    "id": _stable_id("eo", entity_id, det["id"]),
                    "entity_id": entity_id,
                    "detection_id": det["id"],
                    "frame_id": det["frame_id"],
                    "patrol_id": patrol_id,
                    "observed_at": det["observed_at"],
                    "zone": det["zone"],
                    "match_basis": match_basis,
                    "is_possible_match": is_possible_match,
                }
            )

    return entities, entity_observations


def compute_entity_dwell_window(
    det_list: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return contiguous same-zone dwell segments for accurate loitering checks."""
    if not det_list:
        return []
    ordered = sorted(det_list, key=lambda d: d["observed_at"])
    segments: List[Dict[str, Any]] = []
    cur = {
        "zone": ordered[0]["zone"],
        "start": ordered[0]["observed_at"],
        "end": ordered[0]["observed_at"],
        "detections": [ordered[0]],
        "explicit_hint": float(ordered[0].get("attributes", {}).get("dwell_hint_sec") or 0),
    }
    for det in ordered[1:]:
        gap = (det["observed_at"] - cur["end"]).total_seconds()
        if det["zone"] == cur["zone"] and 0 <= gap <= 600:
            cur["end"] = det["observed_at"]
            cur["detections"].append(det)
            hint = float(det.get("attributes", {}).get("dwell_hint_sec") or 0)
            if hint > cur["explicit_hint"]:
                cur["explicit_hint"] = hint
        else:
            cur["duration_sec"] = max((cur["end"] - cur["start"]).total_seconds(), cur["explicit_hint"])
            segments.append(cur)
            cur = {
                "zone": det["zone"],
                "start": det["observed_at"],
                "end": det["observed_at"],
                "detections": [det],
                "explicit_hint": float(det.get("attributes", {}).get("dwell_hint_sec") or 0),
            }
    cur["duration_sec"] = max((cur["end"] - cur["start"]).total_seconds(), cur["explicit_hint"])
    segments.append(cur)
    return segments
