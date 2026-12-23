"""End-to-end automated tests for SkySentinel AI shared pipeline, rules, memory, demo, and API."""

import io
from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.routes import load_cached_demo_manifest
from app.main import app
from app.services.alert_engine import default_rule_config, evaluate_rules
from app.services.context_memory import build_entity_memory, build_signature_key
from app.services.evaluation import run_evaluation
from app.services.sample_data import build_scenario_frames


def _obs_dict(det_id: str, frame_id: str, obs_at: datetime, obj: str, attrs: dict, activity: str, zone: str, lighting: str = "day"):
    sig, _, _ = build_signature_key(obj, attrs)
    return {
        "id": det_id,
        "patrol_id": "test",
        "frame_id": frame_id,
        "observed_at": obs_at,
        "object_type": obj,
        "attributes": attrs,
        "activity": activity,
        "description": f"{obj} {activity} in {zone}",
        "zone": zone,
        "confidence": 0.92,
        "source_mode": "simulated",
        "frame_ref": frame_id,
        "signature_key": sig,
        "dedupe_key": det_id,
        "lighting": lighting,
    }


def test_normal_day_activity_triggers_zero_alerts():
    _, _, frames = build_scenario_frames("normal_day_activity")
    dets = []
    lighting = {}
    for f in frames:
        fid = f"f_{f.frame_index}"
        lighting[fid] = f.lighting
        for i, o in enumerate(f.observations):
            dets.append(_obs_dict(f"d_{f.frame_index}_{i}", fid, o.observed_at, o.object_type, o.attributes, o.activity, o.zone, f.lighting))

    entities, _ = build_entity_memory(patrol_id="test", detections=dets)
    alerts, _ = evaluate_rules(patrol_id="test", detections=dets, entities=entities, frame_lighting_map=lighting, config=default_rule_config())
    assert alerts == [], f"Expected zero alerts for normal activity, got: {alerts}"


def test_blue_pickup_repeat_uses_cautious_matching():
    _, _, frames = build_scenario_frames("blue_pickup_repeat")
    dets = []
    lighting = {}
    for f in frames:
        fid = f"f_{f.frame_index}"
        lighting[fid] = f.lighting
        for i, o in enumerate(f.observations):
            dets.append(_obs_dict(f"d_{f.frame_index}_{i}", fid, o.observed_at, o.object_type, o.attributes, o.activity, o.zone, f.lighting))

    entities, _ = build_entity_memory(patrol_id="test", detections=dets)
    pickup = next(e for e in entities if e["object_type"] == "pickup_truck")
    assert pickup["possible_repeat_visit"] is True
    assert "possible match" in pickup["match_confidence_note"].lower()
    assert "confirmed identical" not in pickup["match_confidence_note"].lower() or "rather than confirmed identical" in pickup["match_confidence_note"].lower()

    alerts, _ = evaluate_rules(patrol_id="test", detections=dets, entities=entities, frame_lighting_map=lighting, config=default_rule_config())
    assert any(a["rule_id"] == "REPEAT_VEHICLE" for a in alerts)
    repeat_alert = next(a for a in alerts if a["rule_id"] == "REPEAT_VEHICLE")
    assert "possible" in repeat_alert["title"].lower()


def test_night_gate_person_triggers_high_alert():
    _, _, frames = build_scenario_frames("night_gate_person")
    dets = []
    lighting = {}
    for f in frames:
        fid = f"f_{f.frame_index}"
        lighting[fid] = f.lighting
        for i, o in enumerate(f.observations):
            dets.append(_obs_dict(f"d_{f.frame_index}_{i}", fid, o.observed_at, o.object_type, o.attributes, o.activity, o.zone, f.lighting))

    entities, _ = build_entity_memory(patrol_id="test", detections=dets)
    alerts, _ = evaluate_rules(patrol_id="test", detections=dets, entities=entities, frame_lighting_map=lighting, config=default_rule_config())
    assert any(a["rule_id"] == "NIGHT_GATE_PERSON" and a["severity"] == "high" for a in alerts)


def test_loitering_person_accumulates_dwell_and_alerts():
    _, _, frames = build_scenario_frames("loitering_person")
    dets = []
    lighting = {}
    for f in frames:
        fid = f"f_{f.frame_index}"
        lighting[fid] = f.lighting
        for i, o in enumerate(f.observations):
            dets.append(_obs_dict(f"d_{f.frame_index}_{i}", fid, o.observed_at, o.object_type, o.attributes, o.activity, o.zone, f.lighting))

    entities, _ = build_entity_memory(patrol_id="test", detections=dets)
    person = next(e for e in entities if e["object_type"] == "person")
    assert person["dwell_time_sec"] >= 180.0

    alerts, _ = evaluate_rules(patrol_id="test", detections=dets, entities=entities, frame_lighting_map=lighting, config=default_rule_config())
    assert any(a["rule_id"] == "LOITERING" for a in alerts)


def test_evaluation_reports_honest_non_perfect_metrics():
    res = run_evaluation()
    assert res["dataset_size_frames"] == 24
    # Intentionally includes real FP/FN so detection precision/recall are < 1.0 (not fabricated)
    assert res["detection_metrics"]["fp"] >= 1
    assert res["detection_metrics"]["fn"] >= 1
    assert res["detection_metrics"]["precision"] < 1.0
    assert res["detection_metrics"]["recall"] < 1.0
    assert res["alert_metrics"]["tp"] == 4
    assert len(res["dwell_time_accuracy"]) == 1
    assert res["dwell_time_accuracy"][0]["within_30s_tolerance"] is True


def test_cached_vision_demo_manifest_uses_supabase_storage():
    manifest = load_cached_demo_manifest()
    assert manifest["frame_count"] >= 20
    assert manifest["video_url"].startswith("https://")
    assert all(f["image_url"].startswith("https://") for f in manifest["frames"])


def test_api_end_to_end_flows():
    with TestClient(app) as client:
        # Health
        h = client.get("/api/health")
        assert h.status_code == 200
        h_data = h.json()
        assert h_data["database_connected"] is True

        # Simulated composite patrol (no Gemini API key needed)
        sim = client.post("/api/patrols/simulate", json={"scenario_key": "composite_full"})
        assert sim.status_code == 200
        sim_data = sim.json()
        assert sim_data["mode"] == "simulated"
        assert len(sim_data["frames"]) == 16
        assert len(sim_data["alerts"]) >= 4
        # Every frame carries synchronized simulated telemetry
        assert all(f["telemetry"] is not None and f["telemetry"]["is_simulated"] is True for f in sim_data["frames"])

        # Preloaded Vision Demo (zero API calls, real OpenCV frames)
        vis = client.post("/api/patrols/vision-demo")
        assert vis.status_code == 200
        vis_data = vis.json()
        assert vis_data["mode"] == "vision_cached"
        assert len(vis_data["frames"]) >= 20
        assert all(f["is_real_frame"] is True and f["image_url"] for f in vis_data["frames"])

        # Verify real JPEG bytes are served directly from Supabase Storage public URL
        assert vis_data["frames"][0]["image_url"].startswith("https://")
        img_resp = httpx.get(vis_data["frames"][0]["image_url"], timeout=15.0)
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/jpeg")
        assert len(img_resp.content) > 2000

        # Grounded Q&A without Gemini API key uses transparent local fallback
        ask = client.post(
            f"/api/patrols/{sim_data['id']}/ask",
            json={"question": "Why were alerts triggered and was there a blue pickup repeat?"},
        )
        assert ask.status_code == 200
        assert ask.json()["evidence_count"] > 0
        assert len(ask.json()["citations"]) > 0

        # Timeline filter by object_type
        flt = client.get(f"/api/patrols/{sim_data['id']}/frames", params={"object_type": "pickup_truck"})
        assert flt.status_code == 200
        assert len(flt.json()) >= 4

        # Unsupported upload format rejected cleanly (415)
        bad = client.post(
            "/api/patrols/vision-upload",
            files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
        )
        assert bad.status_code == 415
        assert bad.json()["code"] == "UNSUPPORTED_FORMAT"

        # Try Your Own Event (restricted zone + night gate -> deterministic alerts)
        custom = client.post(
            "/api/events/custom",
            json={
                "description": "Person in black coat standing inside restricted storage cage at night",
                "timestamp_iso": "23:40",
                "zone": "restricted_storage",
            },
        )
        assert custom.status_code == 200
        c_data = custom.json()
        assert any(a["rule_id"] == "RESTRICTED_ZONE" for a in c_data["alerts_triggered"])
        # Clean up temporary manual patrol from DB
        client.delete(f"/api/patrols/{c_data['patrol_id']}")

        # Evaluation endpoint
        ev = client.get("/api/evaluation")
        assert ev.status_code == 200
        assert ev.json()["dataset_size_frames"] == 24

        # Inline trace returned from Q&A + persisted observability endpoint
        assert ask.json()["trace"] is not None
        assert ask.json()["trace"]["latency_ms"] >= 0
        obs = client.get("/api/observability", params={"limit": 20})
        assert obs.status_code == 200
        obs_data = obs.json()
        assert obs_data["total_calls"] >= 1
        assert len(obs_data["traces"]) >= 1

        # Custom rule toggle & re-evaluation endpoint (0 Gemini calls)
        custom_rule_resp = client.post(
            f"/api/patrols/{sim_data['id']}/rules",
            json={
                "enabled_rules": [],
                "custom_rules": [
                    {
                        "id": "blue_pickup_watch",
                        "name": "Blue Pickup Watch",
                        "object_type": "pickup_truck",
                        "zone": "main_gate",
                        "time_scope": "day",
                        "activity": "any",
                        "keyword": "blue",
                        "severity": "high",
                        "enabled": True,
                    }
                ],
            },
        )
        assert custom_rule_resp.status_code == 200
        cr_alerts = custom_rule_resp.json()["alerts"]
        assert len(cr_alerts) == 1
        assert cr_alerts[0]["rule_id"] == "CUSTOM:BLUE_PICKUP_WATCH"
        # Restore default rules on composite_full
        client.post(f"/api/patrols/{sim_data['id']}/rules", json={})
