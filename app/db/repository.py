"""Idempotent SQL repository for all 7 SkySentinel AI Supabase tables."""

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.db.database import Database
from app.schemas.models import (
    AlertOut,
    DetectionOut,
    EntityObservationOut,
    EntityOut,
    FrameOut,
    LLMTraceOut,
    ObservabilityBreakdownItem,
    ObservabilitySummaryOut,
    PatrolDetailOut,
    PatrolOut,
    PatrolSummaryStats,
    TelemetryOut,
)


def _json(value: Any) -> str:
    return json.dumps(value, default=str)


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _as_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


class PatrolRepository:
    """Data-access layer encapsulating all queries against Supabase PostgreSQL."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Patrols
    # ------------------------------------------------------------------

    def upsert_patrol(self, patrol: Dict[str, Any]) -> None:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO patrols (
                        id, name, mode, scenario_key, source_label, video_filename,
                        video_sha256, video_url, duration_sec, frame_count, status,
                        summary, summary_source, notes, metadata
                    )
                    VALUES (
                        %(id)s, %(name)s, %(mode)s, %(scenario_key)s, %(source_label)s,
                        %(video_filename)s, %(video_sha256)s, %(video_url)s, %(duration_sec)s,
                        %(frame_count)s, %(status)s, %(summary)s, %(summary_source)s,
                        %(notes)s, %(metadata)s::jsonb
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        name = EXCLUDED.name,
                        status = EXCLUDED.status,
                        duration_sec = EXCLUDED.duration_sec,
                        frame_count = EXCLUDED.frame_count,
                        video_url = COALESCE(EXCLUDED.video_url, patrols.video_url),
                        summary = COALESCE(EXCLUDED.summary, patrols.summary),
                        summary_source = COALESCE(EXCLUDED.summary_source, patrols.summary_source),
                        notes = COALESCE(EXCLUDED.notes, patrols.notes),
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW()
                    """,
                    {
                        **patrol,
                        "metadata": _json(patrol.get("metadata") or {}),
                    },
                )

    def update_patrol_summary(self, patrol_id: str, summary: str, summary_source: str) -> None:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE patrols
                    SET summary = %s, summary_source = %s, updated_at = NOW()
                    WHERE id = %s
                    """,
                    (summary, summary_source, patrol_id),
                )

    def find_patrol_by_video_sha256(self, sha256: str) -> Optional[Dict[str, Any]]:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT * FROM patrols
                    WHERE video_sha256 = %s AND mode = 'vision_live' AND status IN ('ready', 'partial')
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (sha256,),
                )
                return cur.fetchone()

    def find_patrol_by_scenario(self, scenario_key: str, mode: str) -> Optional[Dict[str, Any]]:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT * FROM patrols
                    WHERE scenario_key = %s AND mode = %s
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (scenario_key, mode),
                )
                return cur.fetchone()

    def delete_patrol(self, patrol_id: str) -> bool:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM patrols WHERE id = %s", (patrol_id,))
                return cur.rowcount > 0

    def list_patrols(self) -> List[PatrolOut]:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM patrols ORDER BY created_at DESC")
                rows = cur.fetchall()
                if not rows:
                    return []
                patrol_ids = [r["id"] for r in rows]

                cur.execute(
                    """
                    SELECT patrol_id,
                           COUNT(*) AS total_frames,
                           ARRAY_AGG(DISTINCT zone) AS zones
                    FROM frames WHERE patrol_id = ANY(%s)
                    GROUP BY patrol_id
                    """,
                    (patrol_ids,),
                )
                frame_stats = {r["patrol_id"]: r for r in cur.fetchall()}

                cur.execute(
                    """
                    SELECT patrol_id, object_type, COUNT(*) AS cnt
                    FROM detections WHERE patrol_id = ANY(%s)
                    GROUP BY patrol_id, object_type
                    """,
                    (patrol_ids,),
                )
                det_stats: Dict[str, Dict[str, int]] = {}
                for r in cur.fetchall():
                    det_stats.setdefault(r["patrol_id"], {})[r["object_type"]] = r["cnt"]

                cur.execute(
                    """
                    SELECT patrol_id,
                           COUNT(*) AS unique_entities,
                           COUNT(*) FILTER (WHERE possible_repeat_visit) AS repeats
                    FROM entities WHERE patrol_id = ANY(%s)
                    GROUP BY patrol_id
                    """,
                    (patrol_ids,),
                )
                ent_stats = {r["patrol_id"]: r for r in cur.fetchall()}

                cur.execute(
                    """
                    SELECT patrol_id, severity, COUNT(*) AS cnt
                    FROM alerts WHERE patrol_id = ANY(%s)
                    GROUP BY patrol_id, severity
                    """,
                    (patrol_ids,),
                )
                alert_stats: Dict[str, Dict[str, int]] = {}
                for r in cur.fetchall():
                    alert_stats.setdefault(r["patrol_id"], {})[r["severity"]] = r["cnt"]

        result: List[PatrolOut] = []
        for r in rows:
            pid = r["id"]
            fs = frame_stats.get(pid) or {}
            ds = det_stats.get(pid) or {}
            es = ent_stats.get(pid) or {}
            als = alert_stats.get(pid) or {}
            stats = PatrolSummaryStats(
                total_frames=int(fs.get("total_frames") or r["frame_count"] or 0),
                total_detections=sum(ds.values()),
                unique_entities=int(es.get("unique_entities") or 0),
                possible_repeats=int(es.get("repeats") or 0),
                total_alerts=sum(als.values()),
                high_or_critical_alerts=int(als.get("high", 0) + als.get("critical", 0)),
                zones_covered=sorted(fs.get("zones") or []),
                object_breakdown=ds,
                severity_breakdown=als,
            )
            result.append(
                PatrolOut(
                    id=pid,
                    name=r["name"],
                    mode=r["mode"],
                    scenario_key=r["scenario_key"],
                    source_label=r["source_label"],
                    video_filename=r["video_filename"],
                    video_url=r["video_url"],
                    duration_sec=float(r["duration_sec"]),
                    frame_count=int(r["frame_count"]),
                    status=r["status"],
                    summary=r["summary"],
                    summary_source=r["summary_source"],
                    notes=r["notes"],
                    metadata=_as_dict(r["metadata"]),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    stats=stats,
                )
            )
        return result

    def get_patrol_detail(self, patrol_id: str) -> Optional[PatrolDetailOut]:
        patrols = [p for p in self.list_patrols() if p.id == patrol_id]
        if not patrols:
            return None
        patrol = patrols[0]
        frames = self.get_frames_with_children(patrol_id)
        entities = self.get_entities(patrol_id)
        alerts = self.get_alerts(patrol_id)
        return PatrolDetailOut(**patrol.model_dump(), frames=frames, entities=entities, alerts=alerts)

    # ------------------------------------------------------------------
    # Atomic save of derived pipeline outputs
    # ------------------------------------------------------------------

    def save_pipeline_bundle(
        self,
        *,
        patrol_id: str,
        frames: List[Dict[str, Any]],
        telemetry: List[Dict[str, Any]],
        detections: List[Dict[str, Any]],
        entities: List[Dict[str, Any]],
        entity_observations: List[Dict[str, Any]],
        alerts: List[Dict[str, Any]],
        replace_derived: bool = False,
    ) -> None:
        """Persist frames, telemetry, detections, entities, links, and alerts atomically."""
        with self.db.session() as conn:
            with conn.cursor() as cur:
                if replace_derived:
                    cur.execute("DELETE FROM alerts WHERE patrol_id = %s", (patrol_id,))
                    cur.execute("DELETE FROM entity_observations WHERE patrol_id = %s", (patrol_id,))
                    cur.execute("DELETE FROM entities WHERE patrol_id = %s", (patrol_id,))

                for f in frames:
                    cur.execute(
                        """
                        INSERT INTO frames (
                            id, patrol_id, frame_index, timestamp_sec, observed_at,
                            zone, scene_description, image_url, image_path, is_real_frame,
                            source_mode, provenance_label, lighting, raw_ai_json
                        ) VALUES (
                            %(id)s, %(patrol_id)s, %(frame_index)s, %(timestamp_sec)s, %(observed_at)s,
                            %(zone)s, %(scene_description)s, %(image_url)s, %(image_path)s, %(is_real_frame)s,
                            %(source_mode)s, %(provenance_label)s, %(lighting)s, %(raw_ai_json)s::jsonb
                        )
                        ON CONFLICT (patrol_id, frame_index) DO UPDATE SET
                            timestamp_sec = EXCLUDED.timestamp_sec,
                            observed_at = EXCLUDED.observed_at,
                            zone = EXCLUDED.zone,
                            scene_description = EXCLUDED.scene_description,
                            image_url = COALESCE(EXCLUDED.image_url, frames.image_url),
                            image_path = COALESCE(EXCLUDED.image_path, frames.image_path),
                            is_real_frame = EXCLUDED.is_real_frame,
                            provenance_label = EXCLUDED.provenance_label,
                            lighting = EXCLUDED.lighting,
                            raw_ai_json = EXCLUDED.raw_ai_json
                        """,
                        {**f, "raw_ai_json": _json(f.get("raw_ai_json") or {})},
                    )

                for t in telemetry:
                    cur.execute(
                        """
                        INSERT INTO telemetry (
                            id, patrol_id, frame_id, timestamp_sec, recorded_at,
                            latitude, longitude, altitude_m, battery_pct, speed_mps,
                            heading_deg, zone, is_simulated
                        ) VALUES (
                            %(id)s, %(patrol_id)s, %(frame_id)s, %(timestamp_sec)s, %(recorded_at)s,
                            %(latitude)s, %(longitude)s, %(altitude_m)s, %(battery_pct)s, %(speed_mps)s,
                            %(heading_deg)s, %(zone)s, %(is_simulated)s
                        )
                        ON CONFLICT (frame_id) DO UPDATE SET
                            timestamp_sec = EXCLUDED.timestamp_sec,
                            recorded_at = EXCLUDED.recorded_at,
                            latitude = EXCLUDED.latitude,
                            longitude = EXCLUDED.longitude,
                            altitude_m = EXCLUDED.altitude_m,
                            battery_pct = EXCLUDED.battery_pct,
                            speed_mps = EXCLUDED.speed_mps,
                            heading_deg = EXCLUDED.heading_deg,
                            zone = EXCLUDED.zone
                        """,
                        t,
                    )

                for d in detections:
                    cur.execute(
                        """
                        INSERT INTO detections (
                            id, patrol_id, frame_id, observed_at, object_type,
                            attributes, activity, description, zone, confidence,
                            source_mode, frame_ref, signature_key, dedupe_key
                        ) VALUES (
                            %(id)s, %(patrol_id)s, %(frame_id)s, %(observed_at)s, %(object_type)s,
                            %(attributes)s::jsonb, %(activity)s, %(description)s, %(zone)s, %(confidence)s,
                            %(source_mode)s, %(frame_ref)s, %(signature_key)s, %(dedupe_key)s
                        )
                        ON CONFLICT (dedupe_key) DO NOTHING
                        """,
                        {**d, "attributes": _json(d.get("attributes") or {})},
                    )

                for e in entities:
                    cur.execute(
                        """
                        INSERT INTO entities (
                            id, patrol_id, object_type, display_label, signature_key,
                            attributes, first_seen_at, last_seen_at, appearance_count,
                            possible_repeat_visit, dwell_time_sec, match_confidence_note,
                            zones, frame_refs
                        ) VALUES (
                            %(id)s, %(patrol_id)s, %(object_type)s, %(display_label)s, %(signature_key)s,
                            %(attributes)s::jsonb, %(first_seen_at)s, %(last_seen_at)s, %(appearance_count)s,
                            %(possible_repeat_visit)s, %(dwell_time_sec)s, %(match_confidence_note)s,
                            %(zones)s::jsonb, %(frame_refs)s::jsonb
                        )
                        ON CONFLICT (patrol_id, signature_key) DO UPDATE SET
                            display_label = EXCLUDED.display_label,
                            attributes = EXCLUDED.attributes,
                            first_seen_at = EXCLUDED.first_seen_at,
                            last_seen_at = EXCLUDED.last_seen_at,
                            appearance_count = EXCLUDED.appearance_count,
                            possible_repeat_visit = EXCLUDED.possible_repeat_visit,
                            dwell_time_sec = EXCLUDED.dwell_time_sec,
                            match_confidence_note = EXCLUDED.match_confidence_note,
                            zones = EXCLUDED.zones,
                            frame_refs = EXCLUDED.frame_refs,
                            updated_at = NOW()
                        """,
                        {
                            **e,
                            "attributes": _json(e.get("attributes") or {}),
                            "zones": _json(e.get("zones") or []),
                            "frame_refs": _json(e.get("frame_refs") or []),
                        },
                    )

                for eo in entity_observations:
                    cur.execute(
                        """
                        INSERT INTO entity_observations (
                            id, entity_id, detection_id, frame_id, patrol_id,
                            observed_at, zone, match_basis, is_possible_match
                        ) VALUES (
                            %(id)s, %(entity_id)s, %(detection_id)s, %(frame_id)s, %(patrol_id)s,
                            %(observed_at)s, %(zone)s, %(match_basis)s, %(is_possible_match)s
                        )
                        ON CONFLICT (entity_id, detection_id) DO NOTHING
                        """,
                        eo,
                    )

                for a in alerts:
                    cur.execute(
                        """
                        INSERT INTO alerts (
                            id, patrol_id, rule_id, rule_name, severity, title,
                            explanation, recommended_action, enrichment_note, triggered_at,
                            zone, entity_id, supporting_frame_ids, supporting_frame_refs,
                            context, source_mode, acknowledged, dedupe_key
                        ) VALUES (
                            %(id)s, %(patrol_id)s, %(rule_id)s, %(rule_name)s, %(severity)s, %(title)s,
                            %(explanation)s, %(recommended_action)s, %(enrichment_note)s, %(triggered_at)s,
                            %(zone)s, %(entity_id)s, %(supporting_frame_ids)s::jsonb, %(supporting_frame_refs)s::jsonb,
                            %(context)s::jsonb, %(source_mode)s, %(acknowledged)s, %(dedupe_key)s
                        )
                        ON CONFLICT (dedupe_key) DO NOTHING
                        """,
                        {
                            **a,
                            "supporting_frame_ids": _json(a.get("supporting_frame_ids") or []),
                            "supporting_frame_refs": _json(a.get("supporting_frame_refs") or []),
                            "context": _json(a.get("context") or {}),
                        },
                    )

    # ------------------------------------------------------------------
    # Reads & Search/Filter queries
    # ------------------------------------------------------------------

    def get_frames_with_children(
        self,
        patrol_id: str,
        *,
        search: Optional[str] = None,
        object_type: Optional[str] = None,
        zone: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        source_mode: Optional[str] = None,
    ) -> List[FrameOut]:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                conditions = ["patrol_id = %s"]
                params: List[Any] = [patrol_id]
                if zone:
                    conditions.append("LOWER(zone) = LOWER(%s)")
                    params.append(zone)
                if start_time:
                    conditions.append("observed_at >= %s")
                    params.append(start_time)
                if end_time:
                    conditions.append("observed_at <= %s")
                    params.append(end_time)
                if source_mode:
                    conditions.append("source_mode = %s")
                    params.append(source_mode)

                cur.execute(
                    f"SELECT * FROM frames WHERE {' AND '.join(conditions)} ORDER BY observed_at ASC, frame_index ASC",
                    params,
                )
                frame_rows = cur.fetchall()
                if not frame_rows:
                    return []
                frame_ids = [r["id"] for r in frame_rows]

                cur.execute("SELECT * FROM telemetry WHERE frame_id = ANY(%s)", (frame_ids,))
                tel_map = {r["frame_id"]: TelemetryOut(**r) for r in cur.fetchall()}

                cur.execute(
                    "SELECT * FROM detections WHERE frame_id = ANY(%s) ORDER BY observed_at ASC",
                    (frame_ids,),
                )
                det_map: Dict[str, List[DetectionOut]] = {}
                for r in cur.fetchall():
                    det_map.setdefault(r["frame_id"], []).append(
                        DetectionOut(
                            id=r["id"],
                            patrol_id=r["patrol_id"],
                            frame_id=r["frame_id"],
                            observed_at=r["observed_at"],
                            object_type=r["object_type"],
                            attributes=_as_dict(r["attributes"]),
                            activity=r["activity"],
                            description=r["description"],
                            zone=r["zone"],
                            confidence=r["confidence"],
                            source_mode=r["source_mode"],
                            frame_ref=r["frame_ref"],
                            signature_key=r["signature_key"],
                        )
                    )

        frames: List[FrameOut] = []
        q = search.strip().lower() if search else None
        ot = object_type.strip().lower() if object_type else None
        for r in frame_rows:
            dets = det_map.get(r["id"], [])
            if ot and not any(ot in d.object_type.lower() for d in dets):
                continue
            if q:
                haystack = " ".join(
                    [r["scene_description"], r["zone"], r["provenance_label"]]
                    + [f"{d.object_type} {d.activity} {d.description} {json.dumps(d.attributes)}" for d in dets]
                ).lower()
                if q not in haystack:
                    continue
            frames.append(
                FrameOut(
                    id=r["id"],
                    patrol_id=r["patrol_id"],
                    frame_index=r["frame_index"],
                    timestamp_sec=float(r["timestamp_sec"]),
                    observed_at=r["observed_at"],
                    zone=r["zone"],
                    scene_description=r["scene_description"],
                    image_url=r["image_url"],
                    is_real_frame=bool(r["is_real_frame"]),
                    source_mode=r["source_mode"],
                    provenance_label=r["provenance_label"],
                    lighting=r["lighting"],
                    telemetry=tel_map.get(r["id"]),
                    detections=dets,
                )
            )
        return frames

    def get_raw_detections_for_patrol(self, patrol_id: str) -> List[Dict[str, Any]]:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT d.*, f.lighting, f.id AS frame_id_ref, f.timestamp_sec
                    FROM detections d
                    JOIN frames f ON f.id = d.frame_id
                    WHERE d.patrol_id = %s
                    ORDER BY d.observed_at ASC
                    """,
                    (patrol_id,),
                )
                rows = cur.fetchall()
                for r in rows:
                    r["attributes"] = _as_dict(r["attributes"])
                return rows

    def get_next_frame_index(self, patrol_id: str) -> int:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COALESCE(MAX(frame_index), -1) + 1 AS next_idx FROM frames WHERE patrol_id = %s",
                    (patrol_id,),
                )
                row = cur.fetchone()
                return int(row["next_idx"]) if row else 0

    def get_entities(self, patrol_id: str) -> List[EntityOut]:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM entities WHERE patrol_id = %s ORDER BY possible_repeat_visit DESC, dwell_time_sec DESC, first_seen_at ASC",
                    (patrol_id,),
                )
                ent_rows = cur.fetchall()
                if not ent_rows:
                    return []
                ent_ids = [r["id"] for r in ent_rows]
                cur.execute(
                    "SELECT * FROM entity_observations WHERE entity_id = ANY(%s) ORDER BY observed_at ASC",
                    (ent_ids,),
                )
                obs_map: Dict[str, List[EntityObservationOut]] = {}
                for r in cur.fetchall():
                    obs_map.setdefault(r["entity_id"], []).append(
                        EntityObservationOut(
                            id=r["id"],
                            entity_id=r["entity_id"],
                            detection_id=r["detection_id"],
                            frame_id=r["frame_id"],
                            observed_at=r["observed_at"],
                            zone=r["zone"],
                            match_basis=r["match_basis"],
                            is_possible_match=bool(r["is_possible_match"]),
                        )
                    )

        return [
            EntityOut(
                id=r["id"],
                patrol_id=r["patrol_id"],
                object_type=r["object_type"],
                display_label=r["display_label"],
                signature_key=r["signature_key"],
                attributes=_as_dict(r["attributes"]),
                first_seen_at=r["first_seen_at"],
                last_seen_at=r["last_seen_at"],
                appearance_count=int(r["appearance_count"]),
                possible_repeat_visit=bool(r["possible_repeat_visit"]),
                dwell_time_sec=float(r["dwell_time_sec"]),
                match_confidence_note=r["match_confidence_note"],
                zones=_as_list(r["zones"]),
                frame_refs=_as_list(r["frame_refs"]),
                observations=obs_map.get(r["id"], []),
            )
            for r in ent_rows
        ]

    def get_alerts(self, patrol_id: str, severity: Optional[str] = None) -> List[AlertOut]:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                if severity:
                    cur.execute(
                        "SELECT * FROM alerts WHERE patrol_id = %s AND severity = %s ORDER BY triggered_at ASC",
                        (patrol_id, severity),
                    )
                else:
                    cur.execute(
                        "SELECT * FROM alerts WHERE patrol_id = %s ORDER BY triggered_at ASC",
                        (patrol_id,),
                    )
                rows = cur.fetchall()

        return [
            AlertOut(
                id=r["id"],
                patrol_id=r["patrol_id"],
                rule_id=r["rule_id"],
                rule_name=r["rule_name"],
                severity=r["severity"],
                title=r["title"],
                explanation=r["explanation"],
                recommended_action=r["recommended_action"],
                enrichment_note=r["enrichment_note"],
                triggered_at=r["triggered_at"],
                zone=r["zone"],
                entity_id=r["entity_id"],
                supporting_frame_ids=_as_list(r["supporting_frame_ids"]),
                supporting_frame_refs=_as_list(r["supporting_frame_refs"]),
                context=_as_dict(r["context"]),
                source_mode=r["source_mode"],
                acknowledged=bool(r["acknowledged"]),
            )
            for r in rows
        ]

    def acknowledge_alert(self, alert_id: str, acknowledged: bool) -> Optional[AlertOut]:
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE alerts SET acknowledged = %s WHERE id = %s RETURNING *",
                    (acknowledged, alert_id),
                )
                r = cur.fetchone()
                if not r:
                    return None
        return AlertOut(
            id=r["id"],
            patrol_id=r["patrol_id"],
            rule_id=r["rule_id"],
            rule_name=r["rule_name"],
            severity=r["severity"],
            title=r["title"],
            explanation=r["explanation"],
            recommended_action=r["recommended_action"],
            enrichment_note=r["enrichment_note"],
            triggered_at=r["triggered_at"],
            zone=r["zone"],
            entity_id=r["entity_id"],
            supporting_frame_ids=_as_list(r["supporting_frame_ids"]),
            supporting_frame_refs=_as_list(r["supporting_frame_refs"]),
            context=_as_dict(r["context"]),
            source_mode=r["source_mode"],
            acknowledged=bool(r["acknowledged"]),
        )

    # ------------------------------------------------------------------
    # LLM Observability & Tracing
    # ------------------------------------------------------------------

    def record_llm_trace(self, trace: Dict[str, Any]) -> None:
        """Persist an LLM call trace to Supabase PostgreSQL."""
        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO llm_traces (
                        id, patrol_id, operation, engine, model, status,
                        latency_ms, input_tokens, output_tokens, total_tokens,
                        context_chars, context_preview, response_preview,
                        error_message, correlation_id, created_at
                    ) VALUES (
                        %(id)s, %(patrol_id)s, %(operation)s, %(engine)s, %(model)s, %(status)s,
                        %(latency_ms)s, %(input_tokens)s, %(output_tokens)s, %(total_tokens)s,
                        %(context_chars)s, %(context_preview)s, %(response_preview)s,
                        %(error_message)s, %(correlation_id)s, %(created_at)s
                    )
                    ON CONFLICT (id) DO NOTHING
                    """,
                    trace,
                )

    def get_observability_summary(
        self,
        *,
        limit: int = 100,
        patrol_id: Optional[str] = None,
        operation: Optional[str] = None,
    ) -> ObservabilitySummaryOut:
        conditions: List[str] = []
        params: List[Any] = []
        if patrol_id:
            conditions.append("patrol_id = %s")
            params.append(patrol_id)
        if operation:
            conditions.append("operation = %s")
            params.append(operation)
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        with self.db.session() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT * FROM llm_traces
                    {where}
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    [*params, max(1, min(limit, 300))],
                )
                rows = cur.fetchall()

                cur.execute(
                    f"""
                    SELECT
                        COUNT(*) AS total_calls,
                        COUNT(*) FILTER (WHERE engine = 'gemini') AS gemini_calls,
                        COUNT(*) FILTER (WHERE status = 'fallback') AS fallback_calls,
                        COUNT(*) FILTER (WHERE status = 'error') AS error_calls,
                        COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                        COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0) AS p95_latency_ms,
                        COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                        COALESCE(SUM(total_tokens), 0) AS total_tokens
                    FROM llm_traces
                    {where}
                    """,
                    params,
                )
                agg = cur.fetchone() or {}

                cur.execute(
                    f"""
                    SELECT
                        operation,
                        COUNT(*) AS calls,
                        COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                        COALESCE(SUM(input_tokens), 0) AS input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS output_tokens,
                        COALESCE(SUM(total_tokens), 0) AS total_tokens,
                        COUNT(*) FILTER (WHERE status = 'error') AS error_count
                    FROM llm_traces
                    {where}
                    GROUP BY operation
                    ORDER BY calls DESC
                    """,
                    params,
                )
                breakdown_rows = cur.fetchall()

        traces = [LLMTraceOut(**r) for r in rows]
        breakdown = [
            ObservabilityBreakdownItem(
                operation=r["operation"],
                calls=int(r["calls"]),
                avg_latency_ms=round(float(r["avg_latency_ms"]), 1),
                input_tokens=int(r["input_tokens"]),
                output_tokens=int(r["output_tokens"]),
                total_tokens=int(r["total_tokens"]),
                error_count=int(r["error_count"]),
            )
            for r in breakdown_rows
        ]
        return ObservabilitySummaryOut(
            total_calls=int(agg.get("total_calls") or 0),
            gemini_calls=int(agg.get("gemini_calls") or 0),
            fallback_calls=int(agg.get("fallback_calls") or 0),
            error_calls=int(agg.get("error_calls") or 0),
            avg_latency_ms=round(float(agg.get("avg_latency_ms") or 0), 1),
            p95_latency_ms=round(float(agg.get("p95_latency_ms") or 0), 1),
            total_input_tokens=int(agg.get("total_input_tokens") or 0),
            total_output_tokens=int(agg.get("total_output_tokens") or 0),
            total_tokens=int(agg.get("total_tokens") or 0),
            by_operation=breakdown,
            traces=traces,
        )
