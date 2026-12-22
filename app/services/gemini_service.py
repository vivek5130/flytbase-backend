"""Gemini Vision & grounded AI Assistant service with retries, rate-limit handling, and safe fallback."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from pydantic import ValidationError as PydanticValidationError

from app.config import get_settings
from app.errors import APINotConfiguredError, ExternalAPIError, QuotaExhaustedError
from app.logging_config import get_logger
from app.schemas.models import (
    AlertOut,
    EntityOut,
    FrameOut,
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


def _is_non_retryable_client_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (400, 401, 403, 404):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("404 not_found", "api key not valid", "permission_denied", "invalid_argument"))


def analyze_single_frame_with_gemini(image_path: Path, frame_ref: str) -> VisionFrameAnalysis:
    """Call Gemini Vision API for one extracted frame with controlled retries and Pydantic validation."""
    settings = get_settings()
    client = _get_genai_client()
    from google.genai import types

    img_bytes = image_path.read_bytes()
    last_exc: Exception | None = None

    for attempt in range(settings.gemini_max_retries + 1):
        try:
            logger.info(
                "Sending frame to Gemini Vision",
                extra={"event_data": {"frame_ref": frame_ref, "attempt": attempt + 1, "model": settings.gemini_vision_model}},
            )
            response = client.models.generate_content(
                model=settings.gemini_vision_model,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    _VISION_PROMPT,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            raw = _extract_json_block(response.text or "")
            parsed = json.loads(raw)
            return VisionFrameAnalysis.model_validate(parsed)
        except (QuotaExhaustedError, APINotConfiguredError):
            raise
        except Exception as exc:
            last_exc = exc
            if _is_quota_error(exc):
                logger.warning("Gemini Vision quota/rate limit hit", extra={"event_data": {"frame_ref": frame_ref}})
                raise QuotaExhaustedError() from exc
            if _is_non_retryable_client_error(exc):
                logger.error(
                    "Gemini Vision non-retryable client error",
                    extra={"event_data": {"frame_ref": frame_ref, "code": getattr(exc, "code", None)}},
                )
                break
            if attempt < settings.gemini_max_retries:
                backoff = min(4.0, 1.0 * (2 ** attempt))
                time.sleep(backoff)
            else:
                if isinstance(exc, (json.JSONDecodeError, PydanticValidationError)):
                    logger.warning(
                        "Gemini Vision returned invalid structured JSON; recording safe fallback object",
                        extra={"event_data": {"frame_ref": frame_ref}},
                    )
                    return VisionFrameAnalysis(
                        scene_description="Frame extracted successfully; Gemini output did not match structured schema.",
                        lighting="day",
                        detected_zone="perimeter",
                        objects=[],
                    )

    raise ExternalAPIError(
        f"Gemini Vision analysis failed for {frame_ref}: {type(last_exc).__name__ if last_exc else 'unknown'}",
        hint="Check API key validity, network connectivity, or use the Preloaded Vision Demo.",
    )


def analyze_frames_in_batches(
    frame_items: List[Tuple[Path, str]],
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
            results.append(analyze_single_frame_with_gemini(img_path, ref))
        # Brief pause between batches when more remain
        if start + batch_size < len(frame_items):
            time.sleep(0.4)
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
        night_frames = [
            f for f in frames if f.lighting == "night" or "gate" in f.zone.lower()
        ]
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

    # General objects/overview answer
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
) -> Tuple[str, str, str, datetime]:
    """Return (summary, engine, engine_label, generated_at)."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    if settings.gemini_configured and frames:
        digest, _ = _build_evidence_digest(patrol_name, frames, entities, alerts)
        try:
            client = _get_genai_client()
            resp = client.models.generate_content(
                model=settings.gemini_text_model,
                contents=(
                    "Write a concise 2-3 sentence executive security summary strictly grounded in the patrol data below. "
                    "Use cautious wording for repeated vehicles ('possible match'). Do not invent facts.\n\n" + digest
                ),
            )
            text = (resp.text or "").strip()
            if text:
                return text, "gemini", f"Gemini ({settings.gemini_text_model})", now
        except Exception as exc:
            logger.warning(
                "Gemini summary generation fell back to grounded local synthesis",
                extra={"event_data": {"error_type": type(exc).__name__}},
            )

    summary = _local_grounded_summary(patrol_name, frames, entities, alerts)
    return summary, "grounded_local_fallback", "Grounded Local Synthesis (No Gemini API Key)", now


def answer_patrol_question(
    *,
    patrol_name: str,
    question: str,
    frames: List[FrameOut],
    entities: List[EntityOut],
    alerts: List[AlertOut],
) -> Tuple[str, List[str], str, str, int]:
    """Answer operator questions grounded strictly in Supabase patrol records."""
    settings = get_settings()
    digest, evidence_count = _build_evidence_digest(patrol_name, frames, entities, alerts)

    if settings.gemini_configured and evidence_count > 0:
        try:
            client = _get_genai_client()
            prompt = (
                "You are SkySentinel AI Patrol Assistant. Answer the operator's question using ONLY the stored "
                "Supabase patrol records below. Cite exact timestamps and frame references. If the requested "
                "information is not present, say so clearly. For similar-looking vehicles without a plate, say "
                "'possible match' rather than confirming identical identity. Do NOT invent alerts.\n\n"
                f"STORED RECORDS:\n{digest}\n\nQUESTION: {question}\n\n"
                "Return JSON: {\"answer\": \"...\", \"citations\": [\"...\"]}"
            )
            resp = client.models.generate_content(
                model=settings.gemini_text_model,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.1},
            )
            parsed = json.loads(_extract_json_block(resp.text or ""))
            ans = str(parsed.get("answer") or "").strip()
            cits = [str(c) for c in (parsed.get("citations") or [])][:12]
            if ans:
                return ans, cits, "gemini", f"Gemini ({settings.gemini_text_model})", evidence_count
        except Exception as exc:
            logger.warning(
                "Gemini Q&A fell back to grounded local synthesis",
                extra={"event_data": {"error_type": type(exc).__name__}},
            )

    ans, cits = _local_grounded_answer(question, frames, entities, alerts)
    return ans, cits, "grounded_local_fallback", "Grounded Local Synthesis (Evidence-Only Fallback)", evidence_count
