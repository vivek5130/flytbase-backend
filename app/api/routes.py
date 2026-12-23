"""REST API endpoints for SkySentinel AI."""

import hashlib
import json
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, Query, UploadFile

from app.config import get_settings
from app.db.database import get_database
from app.db.repository import PatrolRepository
from app.errors import (
    APINotConfiguredError,
    NotFoundError,
    PayloadTooLargeError,
    ValidationError,
)
from app.logging_config import get_logger
from app.schemas.models import (
    AlertAckRequest,
    AlertOut,
    AssistantQuestionRequest,
    AssistantResponse,
    CustomEventRequest,
    CustomEventResponse,
    EntityOut,
    FrameInput,
    FrameOut,
    HealthResponse,
    ObservabilitySummaryOut,
    ObservationInput,
    PatrolDetailOut,
    PatrolOut,
    RuleConfig,
    ScenarioInfo,
    SimulatePatrolRequest,
    SummaryResponse,
)
from app.services.alert_engine import BUILTIN_RULES, default_rule_config
from app.services.evaluation import run_evaluation
from app.services.gemini_service import (
    analyze_frames_in_batches,
    answer_patrol_question,
    generate_patrol_summary,
)
from app.services.pipeline import (
    reevaluate_patrol_rules,
    rerun_patrol_context_and_rules,
    run_shared_pipeline,
)
from app.services.sample_data import SCENARIO_CATALOG, build_scenario_frames
from app.services.video_processor import (
    extract_representative_frames,
    upload_to_supabase_storage,
    validate_and_inspect_video,
    validate_upload_extension,
)

logger = get_logger(__name__)
router = APIRouter(prefix="/api")

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")
DEMO_PATROL_ID = "patrol_demo_vision_v1"


def _repo() -> PatrolRepository:
    return PatrolRepository(get_database())


def _safe_filename(name: str) -> str:
    base = Path(name or "upload.mp4").name
    cleaned = _SAFE_NAME_RE.sub("_", base)
    return cleaned[:100] or "upload.mp4"


def load_cached_demo_manifest() -> dict:
    path = get_settings().demo_manifest_path
    if not path.is_file():
        raise NotFoundError("Preloaded cached Vision demo manifest is missing on the server.")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Health & Metadata
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    settings = get_settings()
    db_ok, db_err = get_database().ping()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        database_connected=db_ok,
        database_error=db_err,
        gemini_configured=settings.gemini_configured,
        supabase_storage_configured=settings.supabase_storage_configured,
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/config/limits", tags=["system"])
def get_system_limits() -> dict:
    s = get_settings()
    return {
        "max_video_size_mb": s.max_video_size_mb,
        "max_video_duration_sec": s.max_video_duration_sec,
        "default_target_frames": s.default_target_frames,
        "max_extracted_frames": s.max_extracted_frames,
        "allowed_extensions": sorted(s.allowed_extensions_set),
        "gemini_configured": s.gemini_configured,
        "gemini_vision_model": s.gemini_vision_model,
        "supabase_storage_configured": s.supabase_storage_configured,
        "default_rules": default_rule_config().model_dump(),
        "available_builtin_rules": [r.model_dump() for r in BUILTIN_RULES],
    }


@router.get("/scenarios", response_model=List[ScenarioInfo], tags=["simulated"])
def list_scenarios() -> List[ScenarioInfo]:
    return SCENARIO_CATALOG


# ---------------------------------------------------------------------------
# Patrol CRUD & Detail
# ---------------------------------------------------------------------------


@router.get("/patrols", response_model=List[PatrolOut], tags=["patrols"])
def list_patrols() -> List[PatrolOut]:
    return _repo().list_patrols()


@router.get("/patrols/{patrol_id}", response_model=PatrolDetailOut, tags=["patrols"])
def get_patrol(patrol_id: str) -> PatrolDetailOut:
    detail = _repo().get_patrol_detail(patrol_id)
    if not detail:
        raise NotFoundError(f"Patrol '{patrol_id}' was not found.")
    return detail


@router.delete("/patrols/{patrol_id}", tags=["patrols"])
def delete_patrol(patrol_id: str) -> dict:
    deleted = _repo().delete_patrol(patrol_id)
    if not deleted:
        raise NotFoundError(f"Patrol '{patrol_id}' was not found.")
    return {"deleted": True, "patrol_id": patrol_id}


# ---------------------------------------------------------------------------
# Mode A — Simulated Patrol
# ---------------------------------------------------------------------------


@router.post("/patrols/simulate", response_model=PatrolDetailOut, tags=["simulated"])
def load_simulated_patrol(req: SimulatePatrolRequest) -> PatrolDetailOut:
    repo = _repo()
    name, notes, frames = build_scenario_frames(req.scenario_key)
    patrol_id = f"patrol_sim_{req.scenario_key}"

    duration = max((f.timestamp_sec for f in frames), default=0.0)
    repo.upsert_patrol(
        {
            "id": patrol_id,
            "name": name,
            "mode": "simulated",
            "scenario_key": req.scenario_key,
            "source_label": "Simulated Patrol Data (No API Key Required)",
            "video_filename": None,
            "video_sha256": None,
            "video_url": None,
            "duration_sec": duration,
            "frame_count": len(frames),
            "status": "ready",
            "summary": None,
            "summary_source": None,
            "notes": notes,
            "metadata": {"telemetry_source": "simulated", "scenario": req.scenario_key},
        }
    )

    run_shared_pipeline(
        repo=repo,
        patrol_id=patrol_id,
        frame_inputs=frames,
        rule_config=req.rule_config,
        replace_derived=True,
    )

    detail = repo.get_patrol_detail(patrol_id)
    assert detail is not None
    summary, _, label, _, _ = generate_patrol_summary(detail.name, detail.frames, detail.entities, detail.alerts, patrol_id=patrol_id)
    repo.update_patrol_summary(patrol_id, summary, label)
    detail.summary = summary
    detail.summary_source = label
    logger.info("Loaded simulated patrol", extra={"event_data": {"patrol_id": patrol_id, "scenario": req.scenario_key}})
    return detail


# ---------------------------------------------------------------------------
# Mode B — Preloaded Cached Vision Demo (Supabase Storage, Zero API Calls)
# ---------------------------------------------------------------------------


@router.post("/patrols/vision-demo", response_model=PatrolDetailOut, tags=["vision"])
def load_cached_vision_demo() -> PatrolDetailOut:
    repo = _repo()
    manifest = load_cached_demo_manifest()
    patrol_id = manifest.get("patrol_id", DEMO_PATROL_ID)

    frame_inputs: List[FrameInput] = []
    for f in manifest["frames"]:
        observed_at = datetime.fromisoformat(f["observed_at"])
        frame_ref = f"VIS-{f['frame_index'] + 1:02d}"
        observations = [
            ObservationInput(
                object_type=obj["object_type"],
                attributes={
                    k: v
                    for k, v in obj.items()
                    if k in {"color", "make_model", "clothing", "license_plate", "role_hint"} and v is not None
                },
                activity=obj["activity"],
                description=obj["description"],
                zone=f["zone"],
                confidence=obj.get("confidence"),
                source_mode="vision_cached",
                frame_ref=frame_ref,
                observed_at=observed_at,
            )
            for obj in f.get("objects", [])
        ]
        frame_inputs.append(
            FrameInput(
                frame_index=f["frame_index"],
                timestamp_sec=float(f["timestamp_sec"]),
                observed_at=observed_at,
                zone=f["zone"],
                scene_description=f["scene_description"],
                lighting=f["lighting"],
                image_url=f["image_url"],
                image_path=None,
                is_real_frame=True,
                source_mode="vision_cached",
                provenance_label="Cached Visually Verified Demo (Supabase Storage)",
                observations=observations,
                raw_ai_json={"cached_demo": True, "source": "supabase_storage"},
            )
        )

    repo.delete_patrol(patrol_id)
    repo.upsert_patrol(
        {
            "id": patrol_id,
            "name": manifest["name"],
            "mode": "vision_cached",
            "scenario_key": "demo_vision_cached",
            "source_label": "Cached Visually Verified Real Footage (Zero API Calls)",
            "video_filename": manifest["video_filename"],
            "video_sha256": "demo_vision_real_aerial_v2",
            "video_url": manifest["video_url"],
            "duration_sec": float(manifest["duration_sec"]),
            "frame_count": len(frame_inputs),
            "status": "ready",
            "summary": None,
            "summary_source": None,
            "notes": manifest["notes"],
            "metadata": {
                "cached": True,
                "api_calls_made": 0,
                "frame_extraction": "OpenCV",
                "storage": "supabase_storage",
                "telemetry_source": "simulated",
            },
        }
    )

    run_shared_pipeline(
        repo=repo,
        patrol_id=patrol_id,
        frame_inputs=frame_inputs,
        replace_derived=True,
    )

    detail = repo.get_patrol_detail(patrol_id)
    assert detail is not None
    summary, _, label, _, _ = generate_patrol_summary(detail.name, detail.frames, detail.entities, detail.alerts, patrol_id=patrol_id)
    repo.update_patrol_summary(patrol_id, summary, label)
    detail.summary = summary
    detail.summary_source = label
    logger.info("Loaded preloaded cached vision demo", extra={"event_data": {"patrol_id": patrol_id, "frames": len(frame_inputs)}})
    return detail


# ---------------------------------------------------------------------------
# Mode B — Fresh Video Upload (Ephemeral Temp -> Supabase Storage -> Gemini)
# ---------------------------------------------------------------------------


@router.post("/patrols/vision-upload", response_model=PatrolDetailOut, tags=["vision"])
async def upload_and_analyze_video(
    file: UploadFile = File(...),
    target_frames: int = Form(default=24),
    patrol_name: Optional[str] = Form(default=None),
    rule_config_json: Optional[str] = Form(default=None),
) -> PatrolDetailOut:
    settings = get_settings()
    safe_name = _safe_filename(file.filename or "upload.mp4")
    suffix = validate_upload_extension(safe_name)

    parsed_rule_config: Optional[RuleConfig] = None
    if rule_config_json and rule_config_json.strip():
        try:
            parsed_rule_config = RuleConfig.model_validate_json(rule_config_json)
        except Exception as exc:
            raise ValidationError(f"Invalid rule configuration JSON: {exc}", code="INVALID_RULE_CONFIG") from exc

    if target_frames < 5 or target_frames > settings.max_extracted_frames:
        raise ValidationError(
            f"target_frames must be between 5 and {settings.max_extracted_frames}.",
            code="INVALID_FRAME_COUNT",
        )

    # Use an OS temp directory exclusively during OpenCV decoding; auto-cleaned on exit
    with tempfile.TemporaryDirectory(prefix="skysentinel_") as tmpdir:
        tmp_root = Path(tmpdir)
        upload_id = uuid.uuid4().hex[:12]
        upload_path = tmp_root / f"{upload_id}_{safe_name}"
        bytes_written = 0
        sha = hashlib.sha256()

        with upload_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > settings.max_video_size_bytes:
                    raise PayloadTooLargeError(
                        f"Upload exceeds maximum allowed size of {settings.max_video_size_mb} MB.",
                        hint=f"Trim or compress your {suffix} clip below {settings.max_video_size_mb} MB.",
                    )
                sha.update(chunk)
                out.write(chunk)

        meta = validate_and_inspect_video(upload_path, safe_name)
        repo = _repo()

        # Return cached Supabase patrol if identical video was already analysed
        cached = repo.find_patrol_by_video_sha256(meta.sha256)
        if cached:
            logger.info(
                "Returning cached Vision analysis for identical video hash",
                extra={"event_data": {"patrol_id": cached["id"], "sha256_prefix": meta.sha256[:12]}},
            )
            if parsed_rule_config is not None:
                reevaluate_patrol_rules(
                    repo=repo,
                    patrol_id=cached["id"],
                    rule_config=parsed_rule_config,
                )
            detail = repo.get_patrol_detail(cached["id"])
            if detail:
                return detail

        if not settings.gemini_configured:
            raise APINotConfiguredError(
                "Video validated successfully, but GEMINI_API_KEY is not configured for fresh Vision analysis."
            )

        patrol_id = f"patrol_vis_{upload_id}"
        video_public_url = upload_to_supabase_storage(
            upload_path,
            f"{patrol_id}/{safe_name}",
            "video/mp4" if suffix == ".mp4" else "video/quicktime",
        )
        extracted = extract_representative_frames(
            video_path=upload_path,
            output_dir=tmp_root / "frames",
            patrol_id=patrol_id,
            target_frames=target_frames,
        )

        display_name = (patrol_name or f"Vision Upload: {safe_name}").strip()[:120]
        repo.upsert_patrol(
            {
                "id": patrol_id,
                "name": display_name,
                "mode": "vision_live",
                "scenario_key": None,
                "source_label": f"Fresh Gemini Vision Analysis ({settings.gemini_vision_model})",
                "video_filename": safe_name,
                "video_sha256": meta.sha256,
                "video_url": video_public_url,
                "duration_sec": meta.duration_sec,
                "frame_count": len(extracted),
                "status": "processing",
                "summary": None,
                "summary_source": None,
                "notes": f"Uploaded {safe_name} ({meta.duration_sec}s, {meta.width}x{meta.height}) to Supabase Storage. Extracted {len(extracted)} real frames.",
                "metadata": {
                    "fps": meta.fps,
                    "resolution": f"{meta.width}x{meta.height}",
                    "size_bytes": meta.size_bytes,
                    "model": settings.gemini_vision_model,
                    "storage": "supabase_storage",
                    "telemetry_source": "simulated",
                },
            }
        )

        try:
            items = [(ef.image_path, f"VIS-{ef.frame_index + 1:02d}") for ef in extracted]
            analyses = analyze_frames_in_batches(items, patrol_id=patrol_id)
        except Exception:
            repo.upsert_patrol(
                {
                    "id": patrol_id,
                    "name": display_name,
                    "mode": "vision_live",
                    "scenario_key": None,
                    "source_label": f"Fresh Gemini Vision Analysis ({settings.gemini_vision_model})",
                    "video_filename": safe_name,
                    "video_sha256": meta.sha256,
                    "video_url": video_public_url,
                    "duration_sec": meta.duration_sec,
                    "frame_count": len(extracted),
                    "status": "failed",
                    "summary": None,
                    "summary_source": None,
                    "notes": "Gemini Vision call failed or hit quota limit. Uploaded frames remain stored in Supabase Storage.",
                    "metadata": {"model": settings.gemini_vision_model, "error": "gemini_failed"},
                }
            )
            raise

    base_time = datetime.now(timezone.utc).replace(microsecond=0)
    frame_inputs: List[FrameInput] = []
    for ef, analysis in zip(extracted, analyses):
        obs_time = datetime.fromtimestamp(base_time.timestamp() + ef.timestamp_sec, tz=timezone.utc)
        frame_ref = f"VIS-{ef.frame_index + 1:02d}"
        observations = [
            ObservationInput(
                object_type=obj.object_type,
                attributes={
                    k: v
                    for k, v in {
                        "color": obj.color,
                        "make_model": obj.make_model,
                        "clothing": obj.clothing,
                    }.items()
                    if v
                },
                activity=obj.activity,
                description=obj.description,
                zone=obj.zone or analysis.detected_zone,
                confidence=obj.confidence,
                source_mode="vision_live",
                frame_ref=frame_ref,
                observed_at=obs_time,
            )
            for obj in analysis.objects
        ]
        frame_inputs.append(
            FrameInput(
                frame_index=ef.frame_index,
                timestamp_sec=ef.timestamp_sec,
                observed_at=obs_time,
                zone=analysis.detected_zone,
                scene_description=analysis.scene_description,
                lighting=analysis.lighting,
                image_url=ef.image_url,
                image_path=None,
                is_real_frame=True,
                source_mode="vision_live",
                provenance_label=f"Fresh Gemini Vision ({settings.gemini_vision_model})",
                observations=observations,
                raw_ai_json=analysis.model_dump(),
            )
        )

    run_shared_pipeline(
        repo=repo,
        patrol_id=patrol_id,
        frame_inputs=frame_inputs,
        rule_config=parsed_rule_config,
        replace_derived=True,
    )
    repo.upsert_patrol(
        {
            "id": patrol_id,
            "name": display_name,
            "mode": "vision_live",
            "scenario_key": None,
            "source_label": f"Fresh Gemini Vision Analysis ({settings.gemini_vision_model})",
            "video_filename": safe_name,
            "video_sha256": meta.sha256,
            "video_url": video_public_url,
            "duration_sec": meta.duration_sec,
            "frame_count": len(frame_inputs),
            "status": "ready",
            "summary": None,
            "summary_source": None,
            "notes": f"Completed live Gemini Vision analysis on {len(frame_inputs)} real frames stored in Supabase Storage.",
            "metadata": {
                "fps": meta.fps,
                "resolution": f"{meta.width}x{meta.height}",
                "model": settings.gemini_vision_model,
                "storage": "supabase_storage",
                "cached": False,
                "telemetry_source": "simulated",
            },
        }
    )

    detail = repo.get_patrol_detail(patrol_id)
    assert detail is not None
    summary, _, label, _, _ = generate_patrol_summary(detail.name, detail.frames, detail.entities, detail.alerts, patrol_id=patrol_id)
    repo.update_patrol_summary(patrol_id, summary, label)
    detail.summary = summary
    detail.summary_source = label
    return detail


# ---------------------------------------------------------------------------
# Frames / Timeline Filtering, Entities, Alerts
# ---------------------------------------------------------------------------


@router.get("/patrols/{patrol_id}/frames", response_model=List[FrameOut], tags=["timeline"])
def query_frames(
    patrol_id: str,
    search: Optional[str] = Query(default=None),
    object_type: Optional[str] = Query(default=None),
    zone: Optional[str] = Query(default=None),
    source_mode: Optional[str] = Query(default=None),
    start_time: Optional[datetime] = Query(default=None),
    end_time: Optional[datetime] = Query(default=None),
) -> List[FrameOut]:
    return _repo().get_frames_with_children(
        patrol_id,
        search=search,
        object_type=object_type,
        zone=zone,
        source_mode=source_mode,
        start_time=start_time,
        end_time=end_time,
    )


@router.get("/patrols/{patrol_id}/entities", response_model=List[EntityOut], tags=["entities"])
def list_entities(patrol_id: str) -> List[EntityOut]:
    return _repo().get_entities(patrol_id)


@router.get("/patrols/{patrol_id}/alerts", response_model=List[AlertOut], tags=["alerts"])
def list_alerts(patrol_id: str, severity: Optional[str] = Query(default=None)) -> List[AlertOut]:
    return _repo().get_alerts(patrol_id, severity=severity)


@router.post("/patrols/{patrol_id}/rules", response_model=PatrolDetailOut, tags=["alerts"])
def apply_rules_to_patrol(patrol_id: str, req: RuleConfig) -> PatrolDetailOut:
    """Re-run deterministic built-in and custom rules on an existing patrol (0 Gemini API calls)."""
    repo = _repo()
    existing = repo.get_patrol_detail(patrol_id)
    if not existing:
        raise NotFoundError(f"Patrol '{patrol_id}' was not found.")
    reevaluate_patrol_rules(repo=repo, patrol_id=patrol_id, rule_config=req)
    # Persist active rule config in patrol metadata for transparency
    repo.upsert_patrol(
        {
            "id": existing.id,
            "name": existing.name,
            "mode": existing.mode,
            "scenario_key": existing.scenario_key,
            "source_label": existing.source_label,
            "video_filename": existing.video_filename,
            "video_sha256": None,
            "video_url": existing.video_url,
            "duration_sec": existing.duration_sec,
            "frame_count": existing.frame_count,
            "status": existing.status,
            "summary": existing.summary,
            "summary_source": existing.summary_source,
            "notes": existing.notes,
            "metadata": {**(existing.metadata or {}), "rule_config": req.model_dump()},
        }
    )
    updated = repo.get_patrol_detail(patrol_id)
    assert updated is not None
    return updated


@router.patch("/alerts/{alert_id}", response_model=AlertOut, tags=["alerts"])
def acknowledge_alert(alert_id: str, req: AlertAckRequest) -> AlertOut:
    updated = _repo().acknowledge_alert(alert_id, req.acknowledged)
    if not updated:
        raise NotFoundError(f"Alert '{alert_id}' was not found.")
    return updated


# ---------------------------------------------------------------------------
# "Try Your Own Event" — runs through the exact same rule engine
# ---------------------------------------------------------------------------


def _parse_event_timestamp(raw: str) -> datetime:
    text = raw.strip()
    if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", text):
        parts = [int(p) for p in text.split(":")]
        h, m = parts[0], parts[1]
        s = parts[2] if len(parts) == 3 else 0
        if not (0 <= h <= 23 and 0 <= m <= 59 and 0 <= s <= 59):
            raise ValidationError("Time must be between 00:00 and 23:59.")
        return datetime(2026, 12, 22, h, m, s, tzinfo=timezone.utc)
    try:
        iso = text.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValidationError(
            "Invalid timestamp format. Use HH:MM (e.g., 23:45) or ISO-8601 (e.g., 2026-12-22T23:45:00Z)."
        ) from exc


def _infer_event_object(description: str, explicit_type: Optional[str], explicit_color: Optional[str]) -> tuple[str, dict, str]:
    desc = description.lower()
    obj = explicit_type.strip().lower() if explicit_type else ""
    if not obj:
        if any(w in desc for w in ("pickup", "f-150", "f150", "truck")):
            obj = "pickup_truck"
        elif "van" in desc:
            obj = "van"
        elif "suv" in desc:
            obj = "suv"
        elif any(w in desc for w in ("sedan", "car", "vehicle")):
            obj = "sedan"
        elif any(w in desc for w in ("person", "man", "woman", "someone", "individual", "intruder")):
            obj = "person"
        else:
            obj = "unknown"

    attrs = {}
    if explicit_color:
        attrs["color"] = explicit_color.strip().lower()
    else:
        for c in ("blue", "white", "black", "silver", "red", "grey", "gray", "green"):
            if c in desc:
                attrs["color"] = "grey" if c == "gray" else c
                break
    if "f-150" in desc or "f150" in desc:
        attrs["make_model"] = "Ford F-150"
    for cloth in ("dark jacket", "grey hoodie", "gray hoodie", "high-vis vest", "black coat"):
        if cloth in desc:
            attrs["clothing"] = cloth.replace("gray", "grey")
            break

    activity = "observed"
    for kw, act in [
        ("loiter", "loitering"),
        ("return", "re-entering_gate"),
        ("again", "re-entering_gate"),
        ("enter", "entering_gate"),
        ("park", "parked"),
        ("walk", "walking"),
        ("stand", "standing"),
        ("approach", "approaching_gate"),
    ]:
        if kw in desc:
            activity = act
            break
    return obj, attrs, activity


@router.post("/events/custom", response_model=CustomEventResponse, tags=["custom-event"])
def try_custom_event(req: CustomEventRequest) -> CustomEventResponse:
    repo = _repo()
    observed_at = _parse_event_timestamp(req.timestamp_iso)
    zone = req.zone.lower().strip().replace(" ", "_")

    cfg = req.rule_config or default_rule_config()
    if observed_at.hour >= cfg.night_start_hour or observed_at.hour < cfg.night_end_hour:
        lighting = "night"
    elif 18 <= observed_at.hour < cfg.night_start_hour:
        lighting = "dusk"
    else:
        lighting = "day"

    obj_type, attrs, inferred_act = _infer_event_object(req.description, req.object_type, req.color)
    activity = (req.activity or inferred_act).strip()
    if req.dwell_hint_sec and req.dwell_hint_sec > 0:
        attrs["dwell_hint_sec"] = req.dwell_hint_sec

    if req.patrol_id:
        detail = repo.get_patrol_detail(req.patrol_id)
        if not detail:
            raise NotFoundError(f"Patrol '{req.patrol_id}' not found.")
        patrol_id = req.patrol_id
        frame_idx = repo.get_next_frame_index(patrol_id)
        ts_sec = max((f.timestamp_sec for f in detail.frames), default=0.0) + 30.0
        before_alert_ids = {a.id for a in detail.alerts}
    else:
        patrol_id = f"patrol_manual_{uuid.uuid4().hex[:8]}"
        frame_idx = 0
        ts_sec = 0.0
        before_alert_ids = set()
        repo.upsert_patrol(
            {
                "id": patrol_id,
                "name": f"Manual Event Test ({zone.replace('_', ' ').title()})",
                "mode": "manual",
                "scenario_key": None,
                "source_label": "Manually Entered Event",
                "video_filename": None,
                "video_sha256": None,
                "video_url": None,
                "duration_sec": 0.0,
                "frame_count": 1,
                "status": "ready",
                "summary": None,
                "summary_source": None,
                "notes": "Created via 'Try Your Own Event' to test the deterministic alert engine.",
                "metadata": {"manual_test": True},
            }
        )

    frame_ref = f"MAN-{frame_idx + 1:02d}"
    frame_input = FrameInput(
        frame_index=frame_idx,
        timestamp_sec=ts_sec,
        observed_at=observed_at,
        zone=zone,
        scene_description=req.description.strip(),
        lighting=lighting,  # type: ignore[arg-type]
        image_url=None,
        is_real_frame=False,
        source_mode="manual",
        provenance_label="Manual Operator Event Test",
        observations=[
            ObservationInput(
                object_type=obj_type,
                attributes=attrs,
                activity=activity,
                description=req.description.strip(),
                zone=zone,
                confidence=1.0,
                source_mode="manual",
                frame_ref=frame_ref,
                observed_at=observed_at,
            )
        ],
    )

    if req.patrol_id:
        _, _, _, rule_notes = rerun_patrol_context_and_rules(
            repo=repo,
            patrol_id=patrol_id,
            new_frames=[frame_input],
            rule_config=cfg,
        )
    else:
        _, _, _, rule_notes = run_shared_pipeline(
            repo=repo,
            patrol_id=patrol_id,
            frame_inputs=[frame_input],
            rule_config=cfg,
            replace_derived=True,
        )

    updated = repo.get_patrol_detail(patrol_id)
    assert updated is not None
    new_frame = next(f for f in updated.frames if f.frame_index == frame_idx)
    new_alerts = [a for a in updated.alerts if a.id not in before_alert_ids]
    affected_sigs = {d.signature_key for d in new_frame.detections}
    affected_entities = [e for e in updated.entities if e.signature_key in affected_sigs]

    return CustomEventResponse(
        patrol_id=patrol_id,
        frame=new_frame,
        detections=new_frame.detections,
        entities_affected=affected_entities,
        alerts_triggered=new_alerts,
        rule_notes=rule_notes,
    )


# ---------------------------------------------------------------------------
# AI Patrol Assistant & Summary
# ---------------------------------------------------------------------------


@router.post("/patrols/{patrol_id}/summary", response_model=SummaryResponse, tags=["assistant"])
def regenerate_summary(patrol_id: str) -> SummaryResponse:
    repo = _repo()
    detail = repo.get_patrol_detail(patrol_id)
    if not detail:
        raise NotFoundError(f"Patrol '{patrol_id}' not found.")
    summary, engine, label, generated_at, trace = generate_patrol_summary(
        detail.name, detail.frames, detail.entities, detail.alerts, patrol_id=patrol_id
    )
    repo.update_patrol_summary(patrol_id, summary, label)
    return SummaryResponse(
        patrol_id=patrol_id,
        summary=summary,
        engine=engine,  # type: ignore[arg-type]
        engine_label=label,
        generated_at=generated_at,
        trace=trace,
    )


@router.post("/patrols/{patrol_id}/ask", response_model=AssistantResponse, tags=["assistant"])
def ask_assistant(patrol_id: str, req: AssistantQuestionRequest) -> AssistantResponse:
    detail = _repo().get_patrol_detail(patrol_id)
    if not detail:
        raise NotFoundError(f"Patrol '{patrol_id}' not found.")
    answer, citations, engine, label, evidence_count, trace = answer_patrol_question(
        patrol_name=detail.name,
        question=req.question,
        frames=detail.frames,
        entities=detail.entities,
        alerts=detail.alerts,
        patrol_id=patrol_id,
    )
    return AssistantResponse(
        patrol_id=patrol_id,
        answer=answer,
        citations=citations,
        engine=engine,  # type: ignore[arg-type]
        engine_label=label,
        evidence_count=evidence_count,
        trace=trace,
    )


# ---------------------------------------------------------------------------
# LLM Observability & Telemetry Endpoint
# ---------------------------------------------------------------------------


@router.get("/observability", response_model=ObservabilitySummaryOut, tags=["observability"])
def get_llm_observability(
    limit: int = Query(default=100, ge=1, le=300),
    patrol_id: Optional[str] = Query(default=None),
    operation: Optional[str] = Query(default=None),
) -> ObservabilitySummaryOut:
    return _repo().get_observability_summary(limit=limit, patrol_id=patrol_id, operation=operation)


# ---------------------------------------------------------------------------
# Evaluation Endpoint
# ---------------------------------------------------------------------------


@router.get("/evaluation", tags=["evaluation"])
def get_evaluation_results() -> dict:
    return run_evaluation()
