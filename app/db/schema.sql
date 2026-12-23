-- SkySentinel AI — Supabase PostgreSQL Schema
-- Seven core tables with foreign keys, constraints, indexes, and idempotent keys.

CREATE TABLE IF NOT EXISTS patrols (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('simulated', 'vision_cached', 'vision_live', 'manual')),
    scenario_key TEXT,
    source_label TEXT NOT NULL,
    video_filename TEXT,
    video_sha256 TEXT,
    video_url TEXT,
    duration_sec DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (duration_sec >= 0),
    frame_count INTEGER NOT NULL DEFAULT 0 CHECK (frame_count >= 0),
    status TEXT NOT NULL DEFAULT 'ready' CHECK (status IN ('processing', 'ready', 'partial', 'failed')),
    summary TEXT,
    summary_source TEXT,
    notes TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_patrols_mode ON patrols(mode);
CREATE INDEX IF NOT EXISTS idx_patrols_created_at ON patrols(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_patrols_video_sha256 ON patrols(video_sha256) WHERE video_sha256 IS NOT NULL;

CREATE TABLE IF NOT EXISTS frames (
    id TEXT PRIMARY KEY,
    patrol_id TEXT NOT NULL REFERENCES patrols(id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL CHECK (frame_index >= 0),
    timestamp_sec DOUBLE PRECISION NOT NULL CHECK (timestamp_sec >= 0),
    observed_at TIMESTAMPTZ NOT NULL,
    zone TEXT NOT NULL,
    scene_description TEXT NOT NULL,
    image_url TEXT,
    image_path TEXT,
    is_real_frame BOOLEAN NOT NULL DEFAULT FALSE,
    source_mode TEXT NOT NULL CHECK (source_mode IN ('simulated', 'vision_cached', 'vision_live', 'manual')),
    provenance_label TEXT NOT NULL,
    lighting TEXT NOT NULL DEFAULT 'day',
    raw_ai_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (patrol_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_frames_patrol_ts ON frames(patrol_id, observed_at ASC);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(patrol_id, zone);

CREATE TABLE IF NOT EXISTS telemetry (
    id TEXT PRIMARY KEY,
    patrol_id TEXT NOT NULL REFERENCES patrols(id) ON DELETE CASCADE,
    frame_id TEXT NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    timestamp_sec DOUBLE PRECISION NOT NULL CHECK (timestamp_sec >= 0),
    recorded_at TIMESTAMPTZ NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    altitude_m DOUBLE PRECISION NOT NULL CHECK (altitude_m >= 0),
    battery_pct DOUBLE PRECISION NOT NULL CHECK (battery_pct >= 0 AND battery_pct <= 100),
    speed_mps DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (speed_mps >= 0),
    heading_deg DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (heading_deg >= 0 AND heading_deg < 360),
    zone TEXT NOT NULL,
    is_simulated BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (frame_id)
);

CREATE INDEX IF NOT EXISTS idx_telemetry_patrol_ts ON telemetry(patrol_id, recorded_at ASC);

CREATE TABLE IF NOT EXISTS detections (
    id TEXT PRIMARY KEY,
    patrol_id TEXT NOT NULL REFERENCES patrols(id) ON DELETE CASCADE,
    frame_id TEXT NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    observed_at TIMESTAMPTZ NOT NULL,
    object_type TEXT NOT NULL,
    attributes JSONB NOT NULL DEFAULT '{}'::jsonb,
    activity TEXT NOT NULL,
    description TEXT NOT NULL,
    zone TEXT NOT NULL,
    confidence DOUBLE PRECISION CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    source_mode TEXT NOT NULL CHECK (source_mode IN ('simulated', 'vision_cached', 'vision_live', 'manual')),
    frame_ref TEXT NOT NULL,
    signature_key TEXT NOT NULL,
    dedupe_key TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_detections_patrol_ts ON detections(patrol_id, observed_at ASC);
CREATE INDEX IF NOT EXISTS idx_detections_object_type ON detections(patrol_id, object_type);
CREATE INDEX IF NOT EXISTS idx_detections_zone ON detections(patrol_id, zone);

CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    patrol_id TEXT NOT NULL REFERENCES patrols(id) ON DELETE CASCADE,
    object_type TEXT NOT NULL,
    display_label TEXT NOT NULL,
    signature_key TEXT NOT NULL,
    attributes JSONB NOT NULL DEFAULT '{}'::jsonb,
    first_seen_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    appearance_count INTEGER NOT NULL DEFAULT 1 CHECK (appearance_count >= 1),
    possible_repeat_visit BOOLEAN NOT NULL DEFAULT FALSE,
    dwell_time_sec DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (dwell_time_sec >= 0),
    match_confidence_note TEXT NOT NULL,
    zones JSONB NOT NULL DEFAULT '[]'::jsonb,
    frame_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (patrol_id, signature_key)
);

CREATE INDEX IF NOT EXISTS idx_entities_patrol ON entities(patrol_id, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_entities_object_type ON entities(patrol_id, object_type);

CREATE TABLE IF NOT EXISTS entity_observations (
    id TEXT PRIMARY KEY,
    entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    detection_id TEXT NOT NULL REFERENCES detections(id) ON DELETE CASCADE,
    frame_id TEXT NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    patrol_id TEXT NOT NULL REFERENCES patrols(id) ON DELETE CASCADE,
    observed_at TIMESTAMPTZ NOT NULL,
    zone TEXT NOT NULL,
    match_basis TEXT NOT NULL,
    is_possible_match BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (entity_id, detection_id)
);

CREATE INDEX IF NOT EXISTS idx_entity_obs_entity ON entity_observations(entity_id, observed_at ASC);
CREATE INDEX IF NOT EXISTS idx_entity_obs_patrol ON entity_observations(patrol_id, observed_at ASC);

CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    patrol_id TEXT NOT NULL REFERENCES patrols(id) ON DELETE CASCADE,
    rule_id TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    title TEXT NOT NULL,
    explanation TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    enrichment_note TEXT,
    triggered_at TIMESTAMPTZ NOT NULL,
    zone TEXT NOT NULL,
    entity_id TEXT REFERENCES entities(id) ON DELETE SET NULL,
    supporting_frame_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    supporting_frame_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
    context JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_mode TEXT NOT NULL CHECK (source_mode IN ('simulated', 'vision_cached', 'vision_live', 'manual')),
    acknowledged BOOLEAN NOT NULL DEFAULT FALSE,
    dedupe_key TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_alerts_patrol_ts ON alerts(patrol_id, triggered_at ASC);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(patrol_id, severity);

CREATE TABLE IF NOT EXISTS llm_traces (
    id TEXT PRIMARY KEY,
    patrol_id TEXT REFERENCES patrols(id) ON DELETE SET NULL,
    operation TEXT NOT NULL CHECK (operation IN ('vision_frame', 'summary', 'qa')),
    engine TEXT NOT NULL CHECK (engine IN ('gemini', 'grounded_local_fallback')),
    model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'fallback', 'error')),
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    input_tokens INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    total_tokens INTEGER NOT NULL DEFAULT 0 CHECK (total_tokens >= 0),
    context_chars INTEGER NOT NULL DEFAULT 0 CHECK (context_chars >= 0),
    context_preview TEXT NOT NULL DEFAULT '',
    response_preview TEXT NOT NULL DEFAULT '',
    error_message TEXT,
    correlation_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_llm_traces_created_at ON llm_traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_llm_traces_patrol ON llm_traces(patrol_id);
CREATE INDEX IF NOT EXISTS idx_llm_traces_op ON llm_traces(operation);
