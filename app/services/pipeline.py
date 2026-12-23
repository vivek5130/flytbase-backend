"""Shared downstream processing pipeline used by Simulated, Vision, and Manual modes.

Simulated Mode ──┐
Vision Mode ─────┼──> FrameInput / ObservationInput
Manual Event ────┘          │
                            ▼
                 Telemetry Synchronization
                            │
                            ▼
                     Context Memory
                            │
                            ▼
               Deterministic Alert Engine
                            │
                            ▼
                Supabase PostgreSQL Storage
"""

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from app.db.repository import PatrolRepository
from app.logging_config import get_logger
from app.schemas.models import FrameInput, RuleConfig
from app.services.alert_engine import default_rule_config, evaluate_rules
from app.services.context_memory import build_entity_memory, build_signature_key, normalize_object_type
from app.services.telemetry import generate_telemetry_record

logger = get_logger(__name__)


def _id(prefix: str, *parts: str) -> str:
    return f"{prefix}_{hashlib.sha1('::'.join(parts).encode('utf-8')).hexdigest()[:16]}"


def run_shared_pipeline(
    *,
    repo: PatrolRepository,
    patrol_id: str,
    frame_inputs: List[FrameInput],
    rule_config: Optional[RuleConfig] = None,
    replace_derived: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Normalize frames, generate synced telemetry, update context memory, run rules, and persist."""
    cfg = rule_config or default_rule_config()
    ordered_frames = sorted(frame_inputs, key=lambda f: (f.observed_at, f.frame_index))

    frame_rows: List[Dict[str, Any]] = []
    telemetry_rows: List[Dict[str, Any]] = []
    detection_rows: List[Dict[str, Any]] = []
    frame_lighting_map: Dict[str, str] = {}

    prev_coords: Optional[Tuple[float, float]] = None

    for f in ordered_frames:
        frame_id = _id("frm", patrol_id, str(f.frame_index))
        zone = f.zone.lower().strip().replace(" ", "_")
        frame_rows.append(
            {
                "id": frame_id,
                "patrol_id": patrol_id,
                "frame_index": f.frame_index,
                "timestamp_sec": round(f.timestamp_sec, 2),
                "observed_at": f.observed_at,
                "zone": zone,
                "scene_description": f.scene_description,
                "image_url": f.image_url,
                "image_path": f.image_path,
                "is_real_frame": f.is_real_frame,
                "source_mode": f.source_mode,
                "provenance_label": f.provenance_label,
                "lighting": f.lighting,
                "raw_ai_json": f.raw_ai_json,
            }
        )
        frame_lighting_map[frame_id] = f.lighting

        tel = generate_telemetry_record(
            telemetry_id=_id("tel", patrol_id, frame_id),
            patrol_id=patrol_id,
            frame_id=frame_id,
            frame_index=f.frame_index,
            timestamp_sec=f.timestamp_sec,
            recorded_at=f.observed_at,
            zone=zone,
            prev_coords=prev_coords,
        )
        telemetry_rows.append(tel)
        prev_coords = (tel["latitude"], tel["longitude"])

        for idx, obs in enumerate(f.observations):
            norm_type = normalize_object_type(obs.object_type)
            sig, _, _ = build_signature_key(norm_type, obs.attributes)
            dedupe = f"{patrol_id}:{frame_id}:{idx}:{sig}:{obs.activity}"
            det_id = _id("det", dedupe)
            detection_rows.append(
                {
                    "id": det_id,
                    "patrol_id": patrol_id,
                    "frame_id": frame_id,
                    "observed_at": obs.observed_at,
                    "object_type": norm_type,
                    "attributes": obs.attributes,
                    "activity": obs.activity,
                    "description": obs.description,
                    "zone": obs.zone.lower().strip().replace(" ", "_"),
                    "confidence": obs.confidence,
                    "source_mode": obs.source_mode,
                    "frame_ref": obs.frame_ref,
                    "signature_key": sig,
                    "dedupe_key": dedupe,
                    "lighting": f.lighting,
                }
            )

    entities, entity_observations = build_entity_memory(
        patrol_id=patrol_id,
        detections=detection_rows,
        repeat_vehicle_min_gap_sec=cfg.repeat_vehicle_min_gap_sec,
    )

    alerts, rule_notes = evaluate_rules(
        patrol_id=patrol_id,
        detections=detection_rows,
        entities=entities,
        frame_lighting_map=frame_lighting_map,
        config=cfg,
    )

    repo.save_pipeline_bundle(
        patrol_id=patrol_id,
        frames=frame_rows,
        telemetry=telemetry_rows,
        detections=detection_rows,
        entities=entities,
        entity_observations=entity_observations,
        alerts=alerts,
        replace_derived=replace_derived,
    )

    logger.info(
        "Shared pipeline completed",
        extra={
            "event_data": {
                "patrol_id": patrol_id,
                "frames": len(frame_rows),
                "detections": len(detection_rows),
                "entities": len(entities),
                "alerts": len(alerts),
            }
        },
    )
    return detection_rows, entities, alerts, rule_notes


def rerun_patrol_context_and_rules(
    *,
    repo: PatrolRepository,
    patrol_id: str,
    new_frames: List[FrameInput],
    rule_config: Optional[RuleConfig] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Append new frame(s) (e.g., manual event) and re-evaluate context memory & alerts across the full patrol."""
    cfg = rule_config or default_rule_config()

    existing_frames = repo.get_frames_with_children(patrol_id)
    existing_raw_dets = repo.get_raw_detections_for_patrol(patrol_id)
    frame_lighting_map: Dict[str, str] = {f.id: f.lighting for f in existing_frames}

    # Build new frame/telemetry/detection records
    new_frame_rows: List[Dict[str, Any]] = []
    new_tel_rows: List[Dict[str, Any]] = []
    new_det_rows: List[Dict[str, Any]] = []
    prev_coords: Optional[Tuple[float, float]] = None
    if existing_frames and existing_frames[-1].telemetry:
        t = existing_frames[-1].telemetry
        prev_coords = (t.latitude, t.longitude)

    for f in new_frames:
        frame_id = _id("frm", patrol_id, str(f.frame_index))
        zone = f.zone.lower().strip().replace(" ", "_")
        new_frame_rows.append(
            {
                "id": frame_id,
                "patrol_id": patrol_id,
                "frame_index": f.frame_index,
                "timestamp_sec": round(f.timestamp_sec, 2),
                "observed_at": f.observed_at,
                "zone": zone,
                "scene_description": f.scene_description,
                "image_url": f.image_url,
                "image_path": f.image_path,
                "is_real_frame": f.is_real_frame,
                "source_mode": f.source_mode,
                "provenance_label": f.provenance_label,
                "lighting": f.lighting,
                "raw_ai_json": f.raw_ai_json,
            }
        )
        frame_lighting_map[frame_id] = f.lighting
        tel = generate_telemetry_record(
            telemetry_id=_id("tel", patrol_id, frame_id),
            patrol_id=patrol_id,
            frame_id=frame_id,
            frame_index=f.frame_index,
            timestamp_sec=f.timestamp_sec,
            recorded_at=f.observed_at,
            zone=zone,
            prev_coords=prev_coords,
        )
        new_tel_rows.append(tel)
        prev_coords = (tel["latitude"], tel["longitude"])

        for idx, obs in enumerate(f.observations):
            norm_type = normalize_object_type(obs.object_type)
            sig, _, _ = build_signature_key(norm_type, obs.attributes)
            dedupe = f"{patrol_id}:{frame_id}:{idx}:{sig}:{obs.activity}"
            det_id = _id("det", dedupe)
            new_det_rows.append(
                {
                    "id": det_id,
                    "patrol_id": patrol_id,
                    "frame_id": frame_id,
                    "observed_at": obs.observed_at,
                    "object_type": norm_type,
                    "attributes": obs.attributes,
                    "activity": obs.activity,
                    "description": obs.description,
                    "zone": obs.zone.lower().strip().replace(" ", "_"),
                    "confidence": obs.confidence,
                    "source_mode": obs.source_mode,
                    "frame_ref": obs.frame_ref,
                    "signature_key": sig,
                    "dedupe_key": dedupe,
                    "lighting": f.lighting,
                }
            )

    all_detections = existing_raw_dets + new_det_rows
    entities, entity_observations = build_entity_memory(
        patrol_id=patrol_id,
        detections=all_detections,
        repeat_vehicle_min_gap_sec=cfg.repeat_vehicle_min_gap_sec,
    )
    alerts, rule_notes = evaluate_rules(
        patrol_id=patrol_id,
        detections=all_detections,
        entities=entities,
        frame_lighting_map=frame_lighting_map,
        config=cfg,
    )

    repo.save_pipeline_bundle(
        patrol_id=patrol_id,
        frames=new_frame_rows,
        telemetry=new_tel_rows,
        detections=new_det_rows,
        entities=entities,
        entity_observations=entity_observations,
        alerts=alerts,
        replace_derived=True,
    )

    return new_det_rows, entities, alerts, rule_notes


def reevaluate_patrol_rules(
    *,
    repo: PatrolRepository,
    patrol_id: str,
    rule_config: RuleConfig,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Re-run entity matching and deterministic rules on stored detections (zero Gemini API calls)."""
    existing_frames = repo.get_frames_with_children(patrol_id)
    raw_dets = repo.get_raw_detections_for_patrol(patrol_id)
    frame_lighting_map: Dict[str, str] = {f.id: f.lighting for f in existing_frames}

    # Recompute signature keys with current normalization so improved matching applies retroactively
    rekeyed_dets: List[Dict[str, Any]] = []
    for d in raw_dets:
        norm_type = normalize_object_type(d["object_type"])
        sig, _, _ = build_signature_key(norm_type, d.get("attributes") or {})
        rekeyed_dets.append({**d, "object_type": norm_type, "signature_key": sig})

    entities, entity_observations = build_entity_memory(
        patrol_id=patrol_id,
        detections=rekeyed_dets,
        repeat_vehicle_min_gap_sec=rule_config.repeat_vehicle_min_gap_sec,
    )
    alerts, rule_notes = evaluate_rules(
        patrol_id=patrol_id,
        detections=rekeyed_dets,
        entities=entities,
        frame_lighting_map=frame_lighting_map,
        config=rule_config,
    )

    repo.save_pipeline_bundle(
        patrol_id=patrol_id,
        frames=[],
        telemetry=[],
        detections=[],
        entities=entities,
        entity_observations=entity_observations,
        alerts=alerts,
        replace_derived=True,
    )
    return entities, alerts, rule_notes
