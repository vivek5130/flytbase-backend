# SkySentinel AI — Technical Report

**Role:** FlytBase Agentic AI Engineer Hiring Assignment  
**System:** Dual-Mode Drone Security Analyst Prototype  
**Date:** December 2026  

---

## 1. Executive Summary & Feature Specification

### Problem Statement
Docked autonomous drones capture daily patrol video and flight telemetry across industrial and commercial properties. Reviewing hours of footage manually is slow, error-prone, and reactive. Property owners need an analyst agent that **ingests video + telemetry**, **maintains context across frames**, **flags high-priority anomalies immediately with clear evidence**, and **answers follow-up questions without hallucinating**.

### Value to a Property Owner
1. **Faster incident triage:** Surfaces nighttime perimeter presence, restricted-zone entries, loitering, and possible repeat vehicle appearances with supporting frames and recommended operator actions.
2. **Lower false-alarm fatigue:** Separates routine daytime deliveries/parking from actionable events using explicit, configurable deterministic rules.
3. **Auditable evidence & zero vendor lock-in to fragile AI:** Every alert is traceable to stored frame records, timestamps, telemetry, and Python rule logic — never to an opaque LLM decision.

### Key Requirements
- **Dual Processing Modes:** Deterministic *Simulated Patrol* mode and *AI Vision Analysis* mode (preloaded cached demo + fresh MP4/MOV video uploads).
- **Single Shared Pipeline:** Both modes + manual event tests emit one canonical observation schema into Supabase PostgreSQL, context memory, and the rule engine.
- **Resilience Without External APIs:** Simulated mode and the preloaded real-frame Vision demo remain 100% functional without a Gemini API key or when quota is exhausted.
- **Cautious Reasoning & Grounded Q&A:** Avoid overclaiming vehicle identity across frames without a plate number; answer assistant queries strictly from stored Supabase records.

---

## 2. Architecture

```mermaid
flowchart TD
    A["Mode A: Simulated Patrol"] --> O["Canonical FrameInput / ObservationInput"]
    B["Mode B: Cached Vision Demo (Real OpenCV Frames)"] --> O
    C["Mode B: Uploaded MP4/MOV + OpenCV + Gemini Vision"] --> O
    D["Try Your Own Event (Manual Test)"] --> O

    O --> T["Simulated Telemetry Sync (lat, lon, alt, battery)"]
    T --> S["Supabase PostgreSQL (7 Tables)"]
    S --> M["Context Memory (Cautious Matching, Repeat Visits, Dwell Time)"]
    M --> R["Deterministic Alert Engine (4 Configurable Rules)"]
    R --> AL["Alerts + Evidence Frames + Recommended Actions"]
    AL --> UI["React + Tailwind Security Operations Dashboard"]
    S --> QA["Grounded AI Assistant (Gemini or Local Fallback)"]
    QA --> UI
```

### Database Schema (Supabase PostgreSQL)
Seven normalized tables connected via foreign keys, indexes, check constraints, and idempotent `UNIQUE` dedupe keys:
- `patrols` (includes `video_sha256` for upload caching)
- `frames` (indexed by `(patrol_id, observed_at)`)
- `telemetry` (1:1 synced to `frames` via `UNIQUE(frame_id)`)
- `detections` (unique `dedupe_key` prevents duplicate inserts on retries)
- `entities` (unique `(patrol_id, signature_key)`)
- `entity_observations` (join table linking entities to frames/detections)
- `alerts` (unique `dedupe_key` prevents duplicate alerts during re-evaluation)

Connection handling uses `psycopg` v3 with `prepare_threshold=None` for full compatibility with the Supabase PgBouncer transaction pooler (port `6543`).

---

## 3. Technology & Design Choices

| Layer | Choice | Rationale |
| --- | --- | --- |
| Frontend | React 18 + Vite + TypeScript + Tailwind CSS | Fast build, clean responsive security-ops layout, strong type safety aligned with backend Pydantic models. |
| Backend | Python 3.13 + FastAPI + Pydantic v2 | Clean async uploads, automatic OpenAPI docs, strict schema validation for both API and Gemini Vision JSON outputs. |
| Database | Supabase PostgreSQL | Managed relational store with JSONB support, FKs, indexes, and zero need for an unnecessary vector database for structured patrol indexing. |
| Video Processing | OpenCV (`opencv-python-headless`) | Lightweight server-side validation, duration/FPS checks, evenly spaced representative frame extraction (20–30 frames), JPEG export. |
| Vision & Q&A | Google Gemini (`google-genai`, `gemini-3.5-flash-lite`) | Fast multimodal JSON-mode extraction + grounded Q&A. Isolated behind retries, timeouts, batching, and explicit fallback. (Initially targeted `gemini-2.5-flash`, which returned `404 NOT_FOUND` for new API keys — switched to `gemini-3.5-flash-lite` and verified live.) |
| Alerting | Deterministic Python Rule Engine | Explainable, testable, zero hallucinated alerts. Gemini never independently triggers security alerts. |

### Key Design Trade-offs
- **No vector DB or multi-agent framework:** Patrol records are compact structured time-series data (~20–30 frames per clip). SQL filtering + attribute signatures + deterministic rules deliver higher reliability, easier debugging, and lower latency than embeddings or autonomous multi-agent loops.
- **Provenance labeling everywhere:** Every UI badge distinguishes `SIMULATED`, `CACHED VISION`, `FRESH AI`, `MANUAL`, `REAL VIDEO FRAME`, and `SIMULATED TELEMETRY`.
- **SHA-256 caching:** Re-uploading the same video clip returns the cached Supabase patrol without spending Gemini quota.

---

## 4. Cautious Context Memory & Deterministic Rules

### Entity Grouping Policy
- Vehicles are grouped by `object_type + color + make_model` (or exact `license_plate` when available).
- Without a license plate, entities carry `is_possible_match=True` and explicit wording: *"Possible match based on visual attributes... treat repeated appearances as similar-looking vehicles rather than confirmed identical."*
- People are grouped using coarse clothing cues only — **no facial recognition or biometric tracking**.

### Six Configurable Alert Rules + Custom Rule Builder
1. **`NIGHT_GATE_PERSON` (High):** Person near `main_gate` during nighttime (`22:00–05:00` or `lighting == 'night'`).
2. **`NIGHT_PERIMETER_PERSON` (High/Medium):** Person spotted at night in `driveway`, `garage`, `parking_lot`, `warehouse_yard`, `loading_bay`, `north_fence`, or `perimeter` (grouped once per entity).
3. **`NIGHT_VEHICLE_DEPARTURE` (Critical):** Parked vehicle seen in `>= 2` night frames with a person nearby that subsequently disappears from the same zone (possible theft / unauthorized departure).
4. **`REPEAT_VEHICLE` (Medium):** Similar-looking vehicle appearing again after `repeat_vehicle_min_gap_sec` (default `180s`). Stationary vehicles remaining `parked`/`unloading`/`stopped` in the same zone are excluded to suppress false positives.
5. **`LOITERING` (Medium/High):** Person remaining in the same zone for `>= 120s` (estimated from contiguous same-zone timestamp windows; escalated to `high` at night).
6. **`RESTRICTED_ZONE` (Critical/High):** Any activity inside configured restricted zones (`restricted_storage`, `fuel_depot`, `server_annex`). Critical for people, High for vehicles.
7. **Custom User-Defined Rules (`CUSTOM:<RULE_ID>`):** Toggle built-in rules on/off and add/delete custom rules (object, zone, day/night, action, optional keyword, severity) during upload or retroactively via `POST /api/patrols/{id}/rules` (0 API calls).

### Real-World Case Study: Keyless BMW Theft Clip (`patrol_vis_5d3b354f41a1`)
Uploading a real 57s night CCTV clip (12 frames) initially yielded **0 alerts** because Gemini labeled the zone `driveway` (not `main_gate`) and the clip was shorter than the `120s` loiter threshold. Clothing-phrase differences (`"dark jacket and pants"`, `"dark jacket and trousers"`, `"dark jacket or coat"`) also split one suspect across 3 entities. Adding `NIGHT_PERIMETER_PERSON`, `NIGHT_VEHICLE_DEPARTURE`, and `normalize_clothing()` produced **3 accurate alerts** on re-evaluation with 0 extra Gemini calls:
- `HIGH` `NIGHT_PERIMETER_PERSON` — `Person (Dark Jacket) spotted in Driveway at night (5 frame(s))`
- `HIGH` `NIGHT_PERIMETER_PERSON` — `Person (Grey Hoodie) spotted in Driveway at night (2 frame(s))`
- `CRITICAL` `NIGHT_VEHICLE_DEPARTURE` — `Possible unauthorized departure: Silver BMW left Driveway at night (VIS-02, VIS-08, VIS-09)`

### Live LLM Observability Telemetry (`llm_traces`)
Captured automatically across 32 live calls (28 Gemini, 4 fallback, 2 transient `503` errors): avg latency **3,426 ms** (p95 **7,369 ms**), **40,247** input tokens, **4,643** output tokens, **44,890** total tokens (`vision_frame`: 17 calls / 24,645 tok; `summary`: 9 calls / 15,081 tok; `qa`: 6 calls / 5,164 tok).

Gemini Vision failover chain: `gemini-3.5-flash-lite` (2 tries) → `gemini-3.1-flash-lite` → `gemini-3-flash-preview`.

---

## 5. Evaluation & Iterative Bug Catch

Evaluated on a manually labelled 24-frame benchmark (`backend/data/eval_dataset.json`) spanning day, dusk, and night zones, executed directly through `context_memory.py` and `alert_engine.py`.

> **Important honesty note:** Predicted object entries in `eval_dataset.json` represent baseline structured vision-style outputs with **intentional realistic error cases** (1 shadow false positive, 1 missed dusk pedestrian, 1 activity verb mismatch). Live Gemini Vision accuracy on real uploaded drone videos must be re-measured after configuring `GEMINI_API_KEY`.

### Measured Results

| Metric | Detection (Obj + Activity) | Alerts (Initial Run) | Alerts (After Fix) |
| --- | --- | --- | --- |
| True Positives (TP) | 15 | 4 | **4** |
| False Positives (FP) | 2 | 1 | **0** |
| False Negatives (FN) | 2 | 0 | **0** |
| Precision | **88.2%** | 80.0% | **100.0%** |
| Recall | **88.2%** | 100.0% | **100.0%** |
| F1 Score | **88.2%** | 88.9% | **100.0%** |

### Real Bug Caught by Evaluation
On the **initial** benchmark run, Alert Precision was **80.0% (FP=1)** because the `Silver Sedan` parked in `parking_lot` at `08:17` and still parked in `parking_lot` at `10:00` exceeded the `180s` repeat-visit gap, triggering a spurious `REPEAT_VEHICLE` alert. Updating `context_memory.py` to exclude stationary `parked`/`unloading`/`stopped` vehicles remaining in the same zone eliminated that false positive cleanly while preserving true repeat-visit detection on the moving `Blue Ford F-150`.

### Dwell-Time Accuracy
- Entity `person:grey_hoodie` (warehouse yard, frames `EV-13`–`EV-16`): Expected **200.0s**, Estimated **200.0s**, Absolute Error **0.0s** (within ±30s tolerance).

### Live Gemini Vision Spot-Check (`gemini-3.5-flash-lite`)
Verified live against real frames from `demo_patrol.mp4` (`person-bicycle-car-detection.mp4`) and live Supabase Q&A:
- `frame_001.jpg`: `person` (`blue`, `walking`, conf `0.98`) — exact match.
- `frame_006.jpg`: `suv` (`white`, `parked`, conf `0.98`) — object/color exact; single-frame motion ambiguity labelled it `parked` instead of `driving_through` (a genuine multi-frame reasoning opportunity!).
- `frame_018.jpg`: `sedan` (`light blue`, `driving_through`, conf `0.98`) + `person` (`driving_through`, conf `0.95`) — both objects detected accurately; activity verb mapped cycling to `driving_through`.
- Grounded Q&A (`engine=gemini`, 27 Supabase records inspected): accurately summarized all sightings with exact timestamps and frame citations (`10:00:03 [2]`, `10:00:15 [7]`, `10:00:46 [19]`, etc.).

### Known Limitations
1. Small benchmark (24 frames) from one stylized compound layout — not yet validated on diverse outdoor UAV footage with glare, rain, or partial occlusion.
2. Dwell-time accuracy is bounded by frame sampling intervals (up to half the gap between sampled frames).
3. No license plate OCR or re-ID embeddings — repeated vehicle alerts remain cautious visual heuristics.
4. Simulated telemetry is synthesized from zone waypoints rather than real MAVLink/DJI flight logs.

---

## 6. Reliability, Security & Backend Engineering

- **Structured JSON logging** with request/correlation IDs (`X-Correlation-ID`) and automatic regex redaction of API keys, JWTs, bearer tokens, and database passwords.
- **Centralized exception handling** mapping domain errors (`UNSUPPORTED_FORMAT` 415, `PAYLOAD_TOO_LARGE` 413, `GEMINI_QUOTA_EXHAUSTED` 429, `GEMINI_NOT_CONFIGURED` 503, `DATABASE_ERROR` 503) to consistent user-facing JSON envelopes without leaking stack traces.
- **Upload guardrails:** Strict `.mp4`/`.mov` allowlist, streaming size cutoff (50 MB), OpenCV decode & duration validation (180s max), frame extraction cap (30 frames), safe filename sanitization, and path-traversal protection on media routes.
- **Idempotency:** Deterministic SHA-1 IDs + `ON CONFLICT` upserts ensure retries never create duplicate detections, entities, or alerts.
- **Automated Tests:** `pytest` suite (`backend/tests/test_pipeline.py`) passes **7/7 tests** against live Supabase PostgreSQL covering normal activity (0 alerts), cautious repeat-vehicle wording, nighttime gate alerts, loitering dwell accumulation, honest evaluation metrics, cached demo frames, API endpoints, upload rejection (415), custom event testing, and grounded Q&A fallback.

---

## 7. Scalability Path (1 Docked Drone → 100+ Sites)

1. **Ingestion decoupling:** Move video uploads & OpenCV extraction behind an async job queue (e.g., Redis/SQS + worker pool) returning `202 Accepted` with WebSocket/SSE progress updates.
2. **Event-driven frame sampling:** Replace uniform sampling with motion/keyframe gating (optical flow / MOG2 background subtraction) to cut VLM API calls by 60–80% on empty perimeter footage.
3. **Time-series partitioning:** Partition `frames`, `telemetry`, and `detections` by `(site_id, month)` in PostgreSQL (or TimescaleDB) with automated object-storage lifecycle tiering.
4. **Tiered Vision Pipeline:** Run a fast edge/local detector (YOLO/RT-DETR) to filter frames containing people/vehicles first; invoke Gemini Vision only on candidate frames for rich semantic descriptions and attributes.
5. **Multi-tenant RBAC & audit logs:** Add org/site scoping via Supabase Row-Level Security (RLS), operator roles, and immutable alert acknowledgment audit trails.

---

## 8. AI Tool Usage & Development Process

This prototype was built iteratively with an AI coding agent in Antigravity IDE:
1. **Architecture & schema first:** Defined the shared `FrameInput` / `ObservationInput` contract and 7-table Supabase DDL before writing UI code so both modes genuinely share downstream logic.
2. **Database & backend verification:** Verified live connectivity to the Supabase transaction pooler (port 6543) and configured `prepare_threshold=None` to prevent PgBouncer prepared-statement conflicts.
3. **Real open-source demo footage + Supabase Storage migration:** Replaced the initial synthetic OpenCV video with a real 53.9s aerial parking lot surveillance clip (Intel IoT DevKit `person-bicycle-car-detection.mp4`), extracted 22 real JPEG frames via OpenCV, visually inspected all frames, and uploaded both the MP4 and all 22 frames to the public `skysentinel-media` Supabase Storage bucket. Removed all persistent local `/data/uploads` and `/data/frames` fallbacks — uploads now decode inside an OS `tempfile.TemporaryDirectory()` and clean up automatically.
4. **Live Gemini model debugging:** Running the first live smoke test with `GEMINI_API_KEY` hit `404 NOT_FOUND` on `gemini-2.5-flash` (deprecated for new keys). Listed available models, switched to `gemini-3.5-flash-lite`, added early exit for non-retryable `4xx` errors, and verified both Vision JSON extraction and grounded Supabase Q&A live.
5. **Evaluation-driven debugging:** Ran the real 24-frame benchmark, inspected the unexpected `fp: 1` on `alert_metrics`, traced it to the stationary parked silver sedan in `context_memory.py`, and fixed it with automated regression coverage (80% → 100% alert precision).
6. **UX iteration for readability:** Replaced an overly dark navy navbar and dense text blocks with a clean collapsible white sidebar, Plus Jakarta Sans typography, hover `?` tooltips, interactive **Recharts** visualizations (*Activity Over Time*, *What Was Spotted*, *Benchmark Scores*), a compound flight-track mini-map (`TelemetryMap.tsx`), and time-of-day / UTC clock-range filtering in the Timeline.

### New Tools & Key Learnings
- **Supabase Transaction Pooler (port 6543) + Storage REST API:** Learned to pass `prepare_threshold=None` with `psycopg` v3 for PgBouncer compatibility and to use `SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY` (separate from `SUPABASE_DB_URL`) for durable object storage in container deployments.
- **OpenCV headless video indexing:** Learned to validate FPS/duration/dimensions safely before evenly sampling representative frames and resizing JPEGs before upload.
- **Gemini structured JSON mode (`google-genai`):** Learned to validate VLM responses strictly with Pydantic v2 and separate probabilistic perception from deterministic alert rules.
- **Recharts + light-first ops UI:** Built clean, accessible visualizations with smooth transitions and `prefers-reduced-motion` support so non-technical reviewers can grasp patrol insights immediately.

---

## 9. Voiceover Walkthrough Outline (5–8 Minutes)

Target split: **~80% live product demonstration, ~20% engineering process.**

1. **0:00–0:45 — Intro & Problem:** Docked drone security analyst concept, dual-mode architecture, and why deterministic rules + cautious matching matter.
2. **0:45–2:00 — Mode A (Simulated Patrol):** Load *Full 24h Compound Patrol* (4 alerts) vs *Normal Daytime Activity* (0 alerts). Highlight provenance badges and Supabase status indicator.
3. **2:00–3:30 — Mode B (Cached Vision Demo + Replay):** Load the pre-analysed Vision Demo (22 real OpenCV frames, 0 API calls). Scrub & play sequential replay — watch telemetry HUD update and alerts fire dynamically at their timestamps. Mention fresh MP4/MOV upload limits & graceful handling when no Gemini key is set.
4. **3:30–4:30 — Timeline, Entity History & Alert Center:** Filter timeline by object/zone, show cautious *"possible repeat visit"* wording on the Blue Ford F-150, inspect alert explanations, evidence frames, and acknowledge toggle.
5. **4:30–5:30 — AI Assistant & Try Your Own Event:** Ask *"Why were alerts triggered?"* and *"Did a blue pickup appear more than once?"* Show timestamp citations & transparent engine badge. Test a custom event (`23:45` at `main_gate` or `restricted_storage`) hitting the exact same rule engine.
6. **5:30–6:15 — Evaluation Tab:** Walk through the 24-frame benchmark, intentional detection errors, limitations, and the real parked-sedan false-positive fix.
7. **6:15–7:30 — Development Process (20%):** Initial architecture prompt, Supabase schema + shared pipeline design, `pytest` run, and how you'd scale to 100+ docked drones.
