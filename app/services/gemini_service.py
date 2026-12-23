"""Gemini Vision & grounded AI Assistant service with retries, tracing, and safe fallback."""

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError as PydanticValidationError

from app.config import get_settings
from app.db.database import get_database
from app.db.repository import PatrolRepository
from app.errors import APINotConfiguredError, ExternalAPIError, QuotaExhaustedError
from app.logging_config import correlation_id_var, get_logger, redact_secrets
from app.schemas.models import (
    AlertOut,
    EntityOut,
    FrameOut,
    LLMTraceOut,
    VisionFrameAnalysis,
)

logger = get_logger(__name__)

_VISION_PROMPT = """You are a drone security frame analyst.
Analyze ONLY what is visibly present in this aerial security frame. Do not speculate or invent unseen details.
Return strict JSON matching this schema:
{
  "scene_description": "concise factual 1-2 sentence description",
  "lighting": "day" | "dusk" | "night",
  "detected_zone": "main_gate" | "driveway" | "parking_lot" | "garage" | "warehouse_yard" | "restricted_storage" | "loading_bay" | "north_fence" | "perimeter" | "dock",
  "objects": [
    {
      "object_type": "person" | "pickup_truck" | "van" | "suv" | "sedan" | "vehicle" | "animal" | "package" | "unknown",
      "color": string or null,
      "make_model": string or null,
      "clothing": string or null,
      "activity": "entering_gate" | "re-entering_gate" | "driving_through" | "parked" | "unloading" | "walking" | "standing" | "loitering" | "entering_restricted_area" | "approaching_gate" | "other",
      "description": "short factual sentence",
      "zone": string,
      "confidence": float between 0 and 1
    }
  ]
}
Respond with JSON only, no markdown fences."""


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "quota", "rate limit", "resource_exhausted", "resource exhausted"))


def _is_non_retryable_client_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (400, 401, 403, 404):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("404 not_found", "api key not valid", "permission_denied", "invalid_argument"))


def _extract_usage(resp: Any) -> Tuple[int, int, int]:
    """Read real prompt/output/total token counts from google-genai usage_metadata."""
    usage = getattr(resp, "usage_metadata", None)
    if not usage:
        return 0, 0, 0
    inp = int(getattr(usage, "prompt_token_count", 0) or 0)
    out = int(getattr(usage, "candidates_token_count", 0) or 0)
    tot = int(getattr(usage, "total_token_count", 0) or (inp + out))
    return inp, out, tot


def _record_trace(
    *,
    patrol_id: Optional[str],
    operation: str,
    engine: str,
    model: str,
    status: str,
    latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
    context_text: str,
    response_text: str,
    error_message: Optional[str] = None,
) -> LLMTraceOut:
    """Create a trace object and best-effort persist it to Supabase PostgreSQL."""
    now = datetime.now(timezone.utc)
    trace_dict = {
        "id": f"trc_{uuid.uuid4().hex[:14]}",
        "patrol_id": patrol_id,
        "operation": operation,
        "engine": engine,
        "model": model,
        "status": status,
        "latency_ms": round(max(0.0, latency_ms), 1),
        "input_tokens": max(0, int(input_tokens)),
        "output_tokens": max(0, int(output_tokens)),
        "total_tokens": max(0, int(total_tokens)),
        "context_chars": len(context_text or ""),
        "context_preview": redact_secrets((context_text or "")[:4000]),
        "response_preview": redact_secrets((response_text or "")[:3000]),
        "error_message": redact_secrets(error_message[:400]) if error_message else None,
        "correlation_id": correlation_id_var.get("-"),
        "created_at": now,
    }
    try:
        PatrolRepository(get_database()).record_llm_trace(trace_dict)
    except Exception as exc:
        logger.warning(
            "Could not persist LLM trace",
            extra={"event_data": {"error_type": type(exc).__name__, "operation": operation}},
        )
    return LLMTraceOut(**trace_dict)


def _get_genai_client():
    settings = get_settings()
    if not settings.gemini_configured:
        raise APINotConfiguredError()
    try:
        from google import genai
        from google.genai import types

        return genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(timeout=int(settings.gemini_timeout_sec * 1000)),
        )
    except ImportError as exc:
        raise ExternalAPIError("google-genai SDK is not installed on the server.") from exc


def _extract_json_block(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


_FALLBACK_VISION_MODELS = ("gemini-3.1-flash-lite", "gemini-3-flash-preview")


def _vision_model_chain(primary: str) -> List[str]:
    return list(dict.fromkeys([primary, *_FALLBACK_VISION_MODELS]))


def _is_transient_server_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("503", "unavailable", "overloaded", "deadline", "timeout", "internal"))


def analyze_single_frame_with_gemini(
    image_path: Path,
    frame_ref: str,
    patrol_id: Optional[str] = None,
) -> VisionFrameAnalysis:
    """Call Gemini Vision API for one extracted frame with model fallback on 503s, tracing, and Pydantic validation."""
    settings = get_settings()
    client = _get_genai_client()
    from google.genai import types

    img_bytes = image_path.read_bytes()
    last_exc: Exception | None = None
    ctx_label = f"Frame {frame_ref} ({len(img_bytes)} bytes JPEG)\n{_VISION_PROMPT}"
    models = _vision_model_chain(settings.gemini_vision_model)

    for model_idx, model_name in enumerate(models):
        # Primary model gets 2 tries; fallback models get 1 try each to stay snappy
        max_tries = 2 if model_idx == 0 else 1
        for attempt in range(max_tries):
            started = time.perf_counter()
            try:
                logger.info(
                    "Sending frame to Gemini Vision",
                    extra={
                        "event_data": {
                            "frame_ref": frame_ref,
                            "attempt": attempt + 1,
                            "model": model_name,
                        }
                    },
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                        _VISION_PROMPT,
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                latency_ms = (time.perf_counter() - started) * 1000
                inp, out, tot = _extract_usage(response)
                raw = _extract_json_block(response.text or "")
                parsed = json.loads(raw)
                validated = VisionFrameAnalysis.model_validate(parsed)
                _record_trace(
                    patrol_id=patrol_id,
                    operation="vision_frame",
                    engine="gemini",
                    model=model_name,
                    status="ok",
                    latency_ms=latency_ms,
                    input_tokens=inp,
                    output_tokens=out,
                    total_tokens=tot,
                    context_text=ctx_label,
                    response_text=raw,
                )
                return validated
            except (QuotaExhaustedError, APINotConfiguredError):
                raise
            except Exception as exc:
                last_exc = exc
                latency_ms = (time.perf_counter() - started) * 1000
                if _is_quota_error(exc):
                    _record_trace(
                        patrol_id=patrol_id,
                        operation="vision_frame",
                        engine="gemini",
                        model=model_name,
                        status="error",
                        latency_ms=latency_ms,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        context_text=ctx_label,
                        response_text="",
                        error_message="Quota or rate limit exceeded (429)",
                    )
                    logger.warning(
                        "Gemini Vision quota/rate limit hit",
                        extra={"event_data": {"frame_ref": frame_ref, "model": model_name}},
                    )
                    raise QuotaExhaustedError() from exc

                if _is_non_retryable_client_error(exc):
                    _record_trace(
                        patrol_id=patrol_id,
                        operation="vision_frame",
                        engine="gemini",
                        model=model_name,
                        status="error",
                        latency_ms=latency_ms,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        context_text=ctx_label,
                        response_text="",
                        error_message=f"{type(exc).__name__}: {str(exc)[:200]}",
                    )
                    logger.warning(
                        "Gemini Vision non-retryable client error on model; trying fallback if available",
                        extra={"event_data": {"frame_ref": frame_ref, "model": model_name, "code": getattr(exc, "code", None)}},
                    )
                    break

                if isinstance(exc, (json.JSONDecodeError, PydanticValidationError)):
                    _record_trace(
                        patrol_id=patrol_id,
                        operation="vision_frame",
                        engine="gemini",
                        model=model_name,
                        status="fallback",
                        latency_ms=latency_ms,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        context_text=ctx_label,
                        response_text="",
                        error_message="Invalid JSON schema returned by Gemini Vision",
                    )
                    logger.warning(
                        "Gemini Vision returned invalid structured JSON; recording safe fallback object",
                        extra={"event_data": {"frame_ref": frame_ref, "model": model_name}},
                    )
                    return VisionFrameAnalysis(
                        scene_description="Frame extracted successfully; Gemini output did not match structured schema.",
                        lighting="day",
                        detected_zone="perimeter",
                        objects=[],
                    )

                _record_trace(
                    patrol_id=patrol_id,
                    operation="vision_frame",
                    engine="gemini",
                    model=model_name,
                    status="error",
                    latency_ms=latency_ms,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    context_text=ctx_label,
                    response_text="",
                    error_message=f"{type(exc).__name__}: {str(exc)[:200]}",
                )
                if _is_transient_server_error(exc):
                    if attempt + 1 < max_tries:
                        time.sleep(1.0)
                        continue
                    logger.warning(
                        "Gemini Vision transient server error; failing over to next model",
                        extra={"event_data": {"frame_ref": frame_ref, "model": model_name}},
                    )
                    break
                if attempt + 1 < max_tries:
                    time.sleep(1.0)

    raise ExternalAPIError(
        f"Gemini Vision analysis failed for {frame_ref}: {type(last_exc).__name__ if last_exc else 'unknown'}",
        hint="Google Gemini returned a temporary 503 overload across models. Please retry in a moment or use the Preloaded Demo Clip.",
    )


def analyze_frames_in_batches(
    frame_items: List[Tuple[Path, str]],
    patrol_id: Optional[str] = None,
) -> List[VisionFrameAnalysis]:
    """Process frames in controlled batches with gentle spacing to respect rate limits."""
    settings = get_settings()
    if not settings.gemini_configured:
        raise APINotConfiguredError()

    results: List[VisionFrameAnalysis] = []
    batch_size = settings.gemini_batch_size
    for start in range(0, len(frame_items), batch_size):
        batch = frame_items[start : start + batch_size]
        for img_path, ref in batch:
            results.append(analyze_single_frame_with_gemini(img_path, ref, patrol_id=patrol_id))
        if start + batch_size < len(frame_items):
            time.sleep(0.6)
    return results


# ---------------------------------------------------------------------------
# Grounded Patrol Summary & Conversational Q&A
# ---------------------------------------------------------------------------


def _build_evidence_digest(
    patrol_name: str,
    frames: List[FrameOut],
    entities: List[EntityOut],
    alerts: List[AlertOut],
) -> Tuple[str, int]:
    lines: List[str] = [f"PATROL: {patrol_name}", f"FRAMES: {len(frames)}", f"ALERTS: {len(alerts)}"]
    lines.append("\nKEY FRAMES & OBSERVATIONS:")
    for f in frames[:30]:
        ts = f.observed_at.strftime("%H:%M:%S")
        det_txt = "; ".join(
            f"{d.object_type} ({d.activity}, attrs={d.attributes})" for d in f.detections
        ) or "no objects"
        lines.append(f"- [{f.frame_index + 1}] {ts} | zone={f.zone} | lighting={f.lighting} | {f.scene_description} | dets: {det_txt}")

    lines.append("\nENTITY HISTORY:")
    for e in entities:
        lines.append(
            f"- {e.display_label} | count={e.appearance_count} | possible_repeat={e.possible_repeat_visit} | "
            f"dwell={e.dwell_time_sec}s | zones={e.zones} | frames={e.frame_refs} | note={e.match_confidence_note}"
        )

    lines.append("\nALERTS (from deterministic rule engine):")
    for a in alerts:
        lines.append(
            f"- [{a.severity.upper()}] {a.rule_id} at {a.triggered_at.strftime('%H:%M:%S')} zone={a.zone} | "
            f"{a.title} | frames={a.supporting_frame_refs} | reason={a.explanation}"
        )

    return "\n".join(lines), len(frames) + len(entities) + len(alerts)


def _local_grounded_summary(
    patrol_name: str,
    frames: List[FrameOut],
    entities: List[EntityOut],
    alerts: List[AlertOut],
) -> str:
    if not frames:
        return f"No frames recorded yet for '{patrol_name}'."
    zones = sorted({f.zone.replace("_", " ") for f in frames})
    vehicles = [e for e in entities if e.object_type in {"pickup_truck", "van", "sedan", "suv", "vehicle"}]
    repeats = [e for e in entities if e.possible_repeat_visit]
    parts = [
        f"Patrol '{patrol_name}' covers {len(frames)} frames across {', '.join(zones[:5])}.",
        f"Tracked {len(entities)} entity group(s) ({len(vehicles)} vehicle group(s), {len(repeats)} possible repeat visit(s)).",
    ]
    if alerts:
        top = ", ".join(f"{a.severity.upper()} {a.rule_id} at {a.triggered_at.strftime('%H:%M')}" for a in alerts[:3])
        parts.append(f"Deterministic rules raised {len(alerts)} alert(s): {top}.")
    else:
        parts.append("No deterministic security alerts were triggered — observed activity appears routine.")
    return " ".join(parts)


def _local_grounded_answer(
    question: str,
    frames: List[FrameOut],
    entities: List[EntityOut],
    alerts: List[AlertOut],
) -> Tuple[str, List[str]]:
    q = question.lower()
    citations: List[str] = []

    if any(w in q for w in ("alert", "why", "trigger", "warning", "alarm", "suspicious", "critical", "high")):
        if not alerts:
            return (
                "No security alerts were triggered for this patrol. All recorded observations remained within the configured deterministic rule thresholds.",
                [f"frame #{f.frame_index + 1}" for f in frames[:3]],
            )
        lines = [f"{len(alerts)} deterministic alert(s) were raised for this patrol:"]
        for a in alerts:
            ts = a.triggered_at.strftime("%H:%M:%S")
            refs = ", ".join(a.supporting_frame_refs)
            lines.append(f"• [{a.severity.upper()}] {a.title} ({ts}, rule {a.rule_id}, evidence: {refs}). Action: {a.recommended_action}")
            citations.extend(a.supporting_frame_refs)
        return "\n".join(lines), list(dict.fromkeys(citations))

    if any(w in q for w in ("repeat", "twice", "again", "pickup", "truck", "ford", "blue", "vehicle", "car", "van")):
        veh_ents = [e for e in entities if e.object_type in {"pickup_truck", "van", "sedan", "suv", "vehicle"}]
        if not veh_ents:
            return "No vehicle observations are stored in this patrol's Supabase records.", []
        lines = ["Stored vehicle observations (cautious matching applied — no identity asserted without a plate):"]
        for e in veh_ents:
            tag = "POSSIBLE REPEAT VISIT" if e.possible_repeat_visit else "single/continuous sighting"
            lines.append(
                f"• {e.display_label}: {e.appearance_count} sighting(s) ({tag}), zones {', '.join(e.zones)}, "
                f"first {e.first_seen_at.strftime('%H:%M')}, last {e.last_seen_at.strftime('%H:%M')}, frames {', '.join(e.frame_refs)}."
            )
            citations.extend(e.frame_refs)
        return "\n".join(lines), list(dict.fromkeys(citations))

    if any(w in q for w in ("night", "dark", "midnight", "gate")):
        night_frames = [f for f in frames if f.lighting == "night" or "gate" in f.zone.lower()]
        if not night_frames:
            return "No nighttime or main-gate observations are recorded in this patrol.", []
        lines = ["Nighttime / main-gate observations from stored records:"]
        for f in night_frames:
            ts = f.observed_at.strftime("%H:%M:%S")
            lines.append(f"• {ts} ({f.zone}, {f.lighting}): {f.scene_description}")
            citations.append(f"#{f.frame_index + 1} {ts}")
        return "\n".join(lines), citations

    if any(w in q for w in ("person", "people", "loiter", "dwell", "hoodie", "jacket", "human")):
        people = [e for e in entities if e.object_type == "person"]
        if not people:
            return "No people were recorded in this patrol.", []
        lines = ["Stored person observations (grouped by visual attributes only, no facial recognition):"]
        for p in people:
            lines.append(
                f"• {p.display_label}: {p.appearance_count} sighting(s), est. dwell {int(round(p.dwell_time_sec))}s, "
                f"zones {', '.join(p.zones)}, frames {', '.join(p.frame_refs)}."
            )
            citations.extend(p.frame_refs)
        return "\n".join(lines), list(dict.fromkeys(citations))

    obj_counts: Dict[str, int] = {}
    for f in frames:
        for d in f.detections:
            obj_counts[d.object_type] = obj_counts.get(d.object_type, 0) + 1
    obj_text = ", ".join(f"{k.replace('_', ' ')} ({v})" for k, v in sorted(obj_counts.items())) or "none"
    summary = (
        f"Based on {len(frames)} stored frames, observed object counts are: {obj_text}. "
        f"Total entities tracked: {len(entities)}. Total deterministic alerts: {len(alerts)}."
    )
    return summary, [f"#{f.frame_index + 1} {f.observed_at.strftime('%H:%M')}" for f in frames[:4]]


def generate_patrol_summary(
    patrol_name: str,
    frames: List[FrameOut],
    entities: List[EntityOut],
    alerts: List[AlertOut],
    patrol_id: Optional[str] = None,
) -> Tuple[str, str, str, datetime, LLMTraceOut]:
    """Return (summary, engine, engine_label, generated_at, trace)."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    digest, _ = _build_evidence_digest(patrol_name, frames, entities, alerts)
    prompt = (
        "Write a concise 2-3 sentence executive security summary strictly grounded in the patrol data below. "
        "Use cautious wording for repeated vehicles ('possible match'). Do not invent facts.\n\n" + digest
    )

    if settings.gemini_configured and frames:
        started = time.perf_counter()
        try:
            client = _get_genai_client()
            resp = client.models.generate_content(model=settings.gemini_text_model, contents=prompt)
            latency_ms = (time.perf_counter() - started) * 1000
            inp, out, tot = _extract_usage(resp)
            text = (resp.text or "").strip()
            if text:
                trace = _record_trace(
                    patrol_id=patrol_id,
                    operation="summary",
                    engine="gemini",
                    model=settings.gemini_text_model,
                    status="ok",
                    latency_ms=latency_ms,
                    input_tokens=inp,
                    output_tokens=out,
                    total_tokens=tot,
                    context_text=prompt,
                    response_text=text,
                )
                return text, "gemini", f"Gemini ({settings.gemini_text_model})", now, trace
        except Exception as exc:
            logger.warning(
                "Gemini summary generation fell back to grounded local synthesis",
                extra={"event_data": {"error_type": type(exc).__name__}},
            )
            fallback_err = f"{type(exc).__name__}: {str(exc)[:180]}"
        else:
            fallback_err = "Empty response from Gemini"
    else:
        fallback_err = None

    started_local = time.perf_counter()
    summary = _local_grounded_summary(patrol_name, frames, entities, alerts)
    latency_local = (time.perf_counter() - started_local) * 1000
    trace = _record_trace(
        patrol_id=patrol_id,
        operation="summary",
        engine="grounded_local_fallback",
        model="local-deterministic",
        status="fallback",
        latency_ms=latency_local,
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        context_text=digest,
        response_text=summary,
        error_message=fallback_err,
    )
    return summary, "grounded_local_fallback", "Grounded Local Synthesis", now, trace


def answer_patrol_question(
    *,
    patrol_name: str,
    question: str,
    frames: List[FrameOut],
    entities: List[EntityOut],
    alerts: List[AlertOut],
    patrol_id: Optional[str] = None,
) -> Tuple[str, List[str], str, str, int, LLMTraceOut]:
    """Answer operator questions grounded strictly in Supabase patrol records, returning full trace."""
    settings = get_settings()
    digest, evidence_count = _build_evidence_digest(patrol_name, frames, entities, alerts)
    prompt = (
        "You are SkySentinel AI Patrol Assistant. Answer the operator's question using ONLY the stored "
        "Supabase patrol records below. Cite exact timestamps and frame references. If the requested "
        "information is not present, say so clearly. For similar-looking vehicles without a plate, say "
        "'possible match' rather than confirming identical identity. Do NOT invent alerts.\n\n"
        f"STORED RECORDS:\n{digest}\n\nQUESTION: {question}\n\n"
        "Return JSON: {\"answer\": \"...\", \"citations\": [\"...\"]}"
    )

    fallback_err: Optional[str] = None
    if settings.gemini_configured and evidence_count > 0:
        started = time.perf_counter()
        try:
            client = _get_genai_client()
            resp = client.models.generate_content(
                model=settings.gemini_text_model,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.1},
            )
            latency_ms = (time.perf_counter() - started) * 1000
            inp, out, tot = _extract_usage(resp)
            raw_text = _extract_json_block(resp.text or "")
            parsed = json.loads(raw_text)
            ans = str(parsed.get("answer") or "").strip()
            cits = [str(c) for c in (parsed.get("citations") or [])][:12]
            if ans:
                trace = _record_trace(
                    patrol_id=patrol_id,
                    operation="qa",
                    engine="gemini",
                    model=settings.gemini_text_model,
                    status="ok",
                    latency_ms=latency_ms,
                    input_tokens=inp,
                    output_tokens=out,
                    total_tokens=tot,
                    context_text=prompt,
                    response_text=raw_text,
                )
                return ans, cits, "gemini", f"Gemini ({settings.gemini_text_model})", evidence_count, trace
            fallback_err = "Empty JSON answer from Gemini"
        except Exception as exc:
            logger.warning(
                "Gemini Q&A fell back to grounded local synthesis",
                extra={"event_data": {"error_type": type(exc).__name__}},
            )
            fallback_err = f"{type(exc).__name__}: {str(exc)[:180]}"

    started_local = time.perf_counter()
    ans, cits = _local_grounded_answer(question, frames, entities, alerts)
    latency_local = (time.perf_counter() - started_local) * 1000
    trace = _record_trace(
        patrol_id=patrol_id,
        operation="qa",
        engine="grounded_local_fallback",
        model="local-deterministic",
        status="fallback",
        latency_ms=latency_local,
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        context_text=f"QUESTION: {question}\n\n{digest}",
        response_text=ans,
        error_message=fallback_err,
    )
    return ans, cits, "grounded_local_fallback", "Grounded Local Synthesis (Evidence-Only Fallback)", evidence_count, trace
