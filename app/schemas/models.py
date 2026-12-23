"""Shared Pydantic v2 schemas used across Simulated Mode, Vision Mode, and API endpoints."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

SourceMode = Literal["simulated", "vision_cached", "vision_live", "manual"]
Severity = Literal["low", "medium", "high", "critical"]
PatrolStatus = Literal["processing", "ready", "partial", "failed"]
Lighting = Literal["day", "dusk", "night"]


# ---------------------------------------------------------------------------
# Common pipeline input schema (shared by Simulated, Vision, and Manual modes)
# ---------------------------------------------------------------------------


class ObservationInput(BaseModel):
    """Canonical observation emitted by any ingestion mode into the shared pipeline."""

    object_type: str = Field(..., min_length=1, max_length=64)
    attributes: Dict[str, Any] = Field(default_factory=dict)
    activity: str = Field(..., min_length=1, max_length=128)
    description: str = Field(..., min_length=1, max_length=1000)
    zone: str = Field(..., min_length=1, max_length=64)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source_mode: SourceMode
    frame_ref: str = Field(..., min_length=1, max_length=64)
    observed_at: datetime


class FrameInput(BaseModel):
    """Normalized frame record accepted by the shared processing pipeline."""

    frame_index: int = Field(..., ge=0)
    timestamp_sec: float = Field(..., ge=0.0)
    observed_at: datetime
    zone: str = Field(..., min_length=1, max_length=64)
    scene_description: str = Field(..., min_length=1, max_length=2000)
    lighting: Lighting = "day"
    image_url: Optional[str] = None
    image_path: Optional[str] = None
    is_real_frame: bool = False
    source_mode: SourceMode
    provenance_label: str = Field(..., min_length=1, max_length=120)
    observations: List[ObservationInput] = Field(default_factory=list)
    raw_ai_json: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Gemini Vision structured output validation schema
# ---------------------------------------------------------------------------


class VisionObjectOutput(BaseModel):
    """Validated per-object entry returned by Gemini Vision."""

    object_type: str = Field(..., description="Canonical noun: person, vehicle, pickup_truck, van, suv, sedan, animal, package, unknown")
    color: Optional[str] = None
    make_model: Optional[str] = None
    clothing: Optional[str] = None
    activity: str = Field(..., description="Brief observed action, e.g., entering_gate, parked, walking, loitering, driving_through")
    description: str = Field(..., description="Concise factual description grounded strictly in the image")
    zone: str = Field(default="perimeter", description="Detected zone name")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class VisionFrameAnalysis(BaseModel):
    """Validated Gemini Vision analysis for a single extracted frame."""

    scene_description: str
    lighting: Lighting = "day"
    detected_zone: str = "perimeter"
    objects: List[VisionObjectOutput] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# API response models
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    error: str
    code: str
    correlation_id: str
    hint: Optional[str] = None


class TelemetryOut(BaseModel):
    id: str
    patrol_id: str
    frame_id: str
    timestamp_sec: float
    recorded_at: datetime
    latitude: float
    longitude: float
    altitude_m: float
    battery_pct: float
    speed_mps: float
    heading_deg: float
    zone: str
    is_simulated: bool = True


class DetectionOut(BaseModel):
    id: str
    patrol_id: str
    frame_id: str
    observed_at: datetime
    object_type: str
    attributes: Dict[str, Any] = Field(default_factory=dict)
    activity: str
    description: str
    zone: str
    confidence: Optional[float] = None
    source_mode: SourceMode
    frame_ref: str
    signature_key: str


class FrameOut(BaseModel):
    id: str
    patrol_id: str
    frame_index: int
    timestamp_sec: float
    observed_at: datetime
    zone: str
    scene_description: str
    image_url: Optional[str] = None
    is_real_frame: bool
    source_mode: SourceMode
    provenance_label: str
    lighting: Lighting
    telemetry: Optional[TelemetryOut] = None
    detections: List[DetectionOut] = Field(default_factory=list)


class EntityObservationOut(BaseModel):
    id: str
    entity_id: str
    detection_id: str
    frame_id: str
    observed_at: datetime
    zone: str
    match_basis: str
    is_possible_match: bool


class EntityOut(BaseModel):
    id: str
    patrol_id: str
    object_type: str
    display_label: str
    signature_key: str
    attributes: Dict[str, Any] = Field(default_factory=dict)
    first_seen_at: datetime
    last_seen_at: datetime
    appearance_count: int
    possible_repeat_visit: bool
    dwell_time_sec: float
    match_confidence_note: str
    zones: List[str] = Field(default_factory=list)
    frame_refs: List[str] = Field(default_factory=list)
    observations: List[EntityObservationOut] = Field(default_factory=list)


class AlertOut(BaseModel):
    id: str
    patrol_id: str
    rule_id: str
    rule_name: str
    severity: Severity
    title: str
    explanation: str
    recommended_action: str
    enrichment_note: Optional[str] = None
    triggered_at: datetime
    zone: str
    entity_id: Optional[str] = None
    supporting_frame_ids: List[str] = Field(default_factory=list)
    supporting_frame_refs: List[str] = Field(default_factory=list)
    context: Dict[str, Any] = Field(default_factory=dict)
    source_mode: SourceMode
    acknowledged: bool = False


class PatrolSummaryStats(BaseModel):
    total_frames: int = 0
    total_detections: int = 0
    unique_entities: int = 0
    possible_repeats: int = 0
    total_alerts: int = 0
    high_or_critical_alerts: int = 0
    zones_covered: List[str] = Field(default_factory=list)
    object_breakdown: Dict[str, int] = Field(default_factory=dict)
    severity_breakdown: Dict[str, int] = Field(default_factory=dict)


class PatrolOut(BaseModel):
    id: str
    name: str
    mode: SourceMode
    scenario_key: Optional[str] = None
    source_label: str
    video_filename: Optional[str] = None
    video_url: Optional[str] = None
    duration_sec: float
    frame_count: int
    status: PatrolStatus
    summary: Optional[str] = None
    summary_source: Optional[str] = None
    notes: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    stats: Optional[PatrolSummaryStats] = None


class PatrolDetailOut(PatrolOut):
    frames: List[FrameOut] = Field(default_factory=list)
    entities: List[EntityOut] = Field(default_factory=list)
    alerts: List[AlertOut] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class BuiltinRuleMeta(BaseModel):
    """Metadata describing a built-in deterministic alert rule."""

    id: str
    name: str
    description: str
    default_severity: Severity


class CustomRuleSpec(BaseModel):
    """User-defined deterministic alert rule evaluated alongside built-in rules."""

    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=2, max_length=100)
    object_type: str = Field(default="any", max_length=64)
    zone: str = Field(default="any", max_length=64)
    time_scope: Literal["any", "night", "day"] = "any"
    activity: str = Field(default="any", max_length=64)
    keyword: Optional[str] = Field(default=None, max_length=80)
    severity: Severity = "medium"
    enabled: bool = True


DEFAULT_BUILTIN_RULE_IDS = [
    "NIGHT_GATE_PERSON",
    "REPEAT_VEHICLE",
    "LOITERING",
    "RESTRICTED_ZONE",
    "NIGHT_PERIMETER_PERSON",
    "NIGHT_VEHICLE_DEPARTURE",
]


class RuleConfig(BaseModel):
    """Configurable thresholds, toggles, and custom rules for the deterministic alert engine."""

    night_start_hour: int = Field(default=22, ge=0, le=23)
    night_end_hour: int = Field(default=5, ge=0, le=23)
    loitering_threshold_sec: int = Field(default=120, ge=15, le=3600)
    repeat_vehicle_min_gap_sec: int = Field(default=180, ge=30, le=86400)
    restricted_zones: List[str] = Field(default_factory=lambda: ["restricted_storage", "fuel_depot", "server_annex"])
    enabled_rules: List[str] = Field(default_factory=lambda: list(DEFAULT_BUILTIN_RULE_IDS))
    custom_rules: List[CustomRuleSpec] = Field(default_factory=list)


class SimulatePatrolRequest(BaseModel):
    scenario_key: Literal[
        "composite_full",
        "blue_pickup_repeat",
        "night_gate_person",
        "loitering_person",
        "normal_day_activity",
    ] = "composite_full"
    rule_config: Optional[RuleConfig] = None


class CustomEventRequest(BaseModel):
    """Payload for 'Try Your Own Event' tested through the exact same rule engine."""

    patrol_id: Optional[str] = None
    description: str = Field(..., min_length=5, max_length=1000)
    timestamp_iso: str = Field(..., description="ISO timestamp or HH:MM (e.g., '23:45' or '2026-12-22T23:45:00Z')")
    zone: str = Field(..., min_length=2, max_length=64)
    object_type: Optional[str] = Field(default=None, max_length=64)
    color: Optional[str] = Field(default=None, max_length=40)
    activity: Optional[str] = Field(default=None, max_length=128)
    dwell_hint_sec: Optional[float] = Field(default=None, ge=0, le=7200)
    rule_config: Optional[RuleConfig] = None


class CustomEventResponse(BaseModel):
    patrol_id: str
    frame: FrameOut
    detections: List[DetectionOut]
    entities_affected: List[EntityOut]
    alerts_triggered: List[AlertOut]
    rule_notes: List[str]


class LLMTraceOut(BaseModel):
    id: str
    patrol_id: Optional[str] = None
    operation: Literal["vision_frame", "summary", "qa"]
    engine: Literal["gemini", "grounded_local_fallback"]
    model: str
    status: Literal["ok", "fallback", "error"]
    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    context_chars: int
    context_preview: str
    response_preview: str
    error_message: Optional[str] = None
    correlation_id: Optional[str] = None
    created_at: datetime


class ObservabilityBreakdownItem(BaseModel):
    operation: str
    calls: int
    avg_latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    error_count: int


class ObservabilitySummaryOut(BaseModel):
    total_calls: int
    gemini_calls: int
    fallback_calls: int
    error_calls: int
    avg_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    by_operation: List[ObservabilityBreakdownItem] = Field(default_factory=list)
    traces: List[LLMTraceOut] = Field(default_factory=list)


class AssistantQuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)


class AssistantResponse(BaseModel):
    patrol_id: str
    answer: str
    citations: List[str] = Field(default_factory=list)
    engine: Literal["gemini", "grounded_local_fallback"]
    engine_label: str
    evidence_count: int
    trace: Optional[LLMTraceOut] = None


class SummaryResponse(BaseModel):
    patrol_id: str
    summary: str
    engine: Literal["gemini", "grounded_local_fallback"]
    engine_label: str
    generated_at: datetime
    trace: Optional[LLMTraceOut] = None


class AlertAckRequest(BaseModel):
    acknowledged: bool = True


class ScenarioInfo(BaseModel):
    key: str
    name: str
    description: str
    expected_alerts: str
    frame_count: int
    duration_label: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    database_connected: bool
    database_error: Optional[str] = None
    gemini_configured: bool
    supabase_storage_configured: bool
    timestamp: datetime
