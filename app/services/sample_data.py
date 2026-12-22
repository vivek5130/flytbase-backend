"""Predefined Simulated Patrol scenarios (Mode A) with zero API key dependency."""

from datetime import datetime, timezone
from typing import Dict, List, Tuple

from app.schemas.models import FrameInput, ObservationInput, ScenarioInfo

BASE_DATE = datetime(2026, 12, 22, 0, 0, 0, tzinfo=timezone.utc)


def _ts(hour: int, minute: int, second: int = 0) -> datetime:
    return BASE_DATE.replace(hour=hour, minute=minute, second=second)


def _frame(
    idx: int,
    t_sec: float,
    observed_at: datetime,
    zone: str,
    lighting: str,
    scene: str,
    obs_specs: List[Tuple[str, Dict, str, str, float | None]],
) -> FrameInput:
    frame_ref = f"SIM-{idx + 1:02d}"
    observations = [
        ObservationInput(
            object_type=obj_type,
            attributes=attrs,
            activity=activity,
            description=desc,
            zone=zone,
            confidence=conf,
            source_mode="simulated",
            frame_ref=frame_ref,
            observed_at=observed_at,
        )
        for obj_type, attrs, activity, desc, conf in obs_specs
    ]
    return FrameInput(
        frame_index=idx,
        timestamp_sec=t_sec,
        observed_at=observed_at,
        zone=zone,
        scene_description=scene,
        lighting=lighting,  # type: ignore[arg-type]
        image_url=None,
        is_real_frame=False,
        source_mode="simulated",
        provenance_label="Simulated Patrol Observation",
        observations=observations,
    )


SCENARIO_CATALOG: List[ScenarioInfo] = [
    ScenarioInfo(
        key="composite_full",
        name="Full 24h Compound Patrol (All Scenarios)",
        description=(
            "Complete multi-phase simulated patrol combining normal daytime vehicle activity, "
            "a blue pickup returning hours later (possible repeat visit), daytime loitering in the warehouse yard, "
            "and a person spotted near the main gate at night."
        ),
        expected_alerts="3–4 alerts (repeat vehicle, loitering, nighttime gate person, restricted zone)",
        frame_count=16,
        duration_label="Simulated 24h window",
    ),
    ScenarioInfo(
        key="blue_pickup_repeat",
        name="Blue Pickup Repeat Visit",
        description="A blue pickup truck (Ford F-150 style) enters the main gate in the morning and appears again near the garage ~3 hours later.",
        expected_alerts="1 medium alert (Possible Repeated Vehicle Appearance)",
        frame_count=6,
        duration_label="08:15 – 11:42",
    ),
    ScenarioInfo(
        key="night_gate_person",
        name="Person Near Main Gate at Night",
        description="After midnight, an unidentified person in a dark jacket walks up to the closed main gate and lingers briefly.",
        expected_alerts="1 high alert (Nighttime Main Gate Presence)",
        frame_count=5,
        duration_label="23:48 – 00:06",
    ),
    ScenarioInfo(
        key="loitering_person",
        name="Person Loitering in Monitored Area",
        description="An individual in a grey hoodie stays inside the warehouse yard for ~4 minutes without moving toward an entrance.",
        expected_alerts="1 medium alert (Extended Dwell / Loitering)",
        frame_count=5,
        duration_label="16:10 – 16:14",
    ),
    ScenarioInfo(
        key="normal_day_activity",
        name="Normal Daytime Vehicle Activity",
        description="Routine daytime deliveries and staff parking across the driveway, parking lot, and loading bay. Designed to verify zero false positives.",
        expected_alerts="0 alerts (baseline normal patrol)",
        frame_count=5,
        duration_label="10:00 – 10:12",
    ),
]


def build_scenario_frames(scenario_key: str) -> Tuple[str, str, List[FrameInput]]:
    """Return (patrol_name, notes, frames) for the chosen simulated scenario."""
    if scenario_key == "blue_pickup_repeat":
        frames = [
            _frame(0, 0, _ts(8, 15, 0), "main_gate", "day",
                   "Clear morning view of the main gate. A blue pickup truck rolls in past the barrier arm.",
                   [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "entering_gate",
                     "Blue Ford F-150 pickup truck entering through main gate.", 0.96)]),
            _frame(1, 90, _ts(8, 16, 30), "driveway", "day",
                   "Drone tracks east along the driveway. The blue pickup proceeds toward the service garage.",
                   [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "driving_through",
                     "Blue Ford F-150 driving north along main driveway.", 0.95)]),
            _frame(2, 180, _ts(8, 18, 0), "garage", "day",
                   "Exterior garage apron in full daylight. The blue pickup pauses outside bay 2 before departing.",
                   [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "departing",
                     "Blue Ford F-150 exiting garage apron.", 0.94)]),
            _frame(3, 600, _ts(9, 45, 0), "parking_lot", "day",
                   "Mid-morning sweep over the staff parking lot. A silver sedan is parked neatly in row B.",
                   [("sedan", {"color": "silver", "make_model": "Toyota Corolla"}, "parked",
                     "Silver sedan parked in visitor row B.", 0.93)]),
            _frame(4, 1200, _ts(11, 40, 0), "main_gate", "day",
                   "Second pass over the main gate. A similar-looking blue pickup truck approaches the entrance again.",
                   [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "re-entering_gate",
                     "Similar-looking blue Ford F-150 pickup returning to main gate (~3h 25m later).", 0.92)]),
            _frame(5, 1320, _ts(11, 42, 0), "garage", "day",
                   "Drone follows the vehicle to the garage. Blue pickup slows down near bay 2.",
                   [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "slowing_down",
                     "Blue Ford F-150 pausing near garage bay 2.", 0.91)]),
        ]
        return "Simulated: Blue Pickup Repeat Visit", "Demonstrates cautious vehicle repeat-visit matching without claiming confirmed identity.", frames

    if scenario_key == "night_gate_person":
        frames = [
            _frame(0, 0, _ts(23, 48, 0), "perimeter", "night",
                   "Night IR-assisted sweep over the south perimeter. Roadway outside the fence is quiet.",
                   []),
            _frame(1, 120, _ts(23, 50, 0), "north_fence", "night",
                   "Calm nighttime view of the north fence line. Exterior floodlights illuminated.",
                   []),
            _frame(2, 240, _ts(23, 52, 0), "main_gate", "night",
                   "Main gate closed for the night. No vehicles present; security lighting casts long shadows.",
                   []),
            _frame(3, 540, _ts(23, 57, 0), "main_gate", "night",
                   "Person in a dark jacket walks close to the closed main gate keypad from the street side.",
                   [("person", {"clothing": "dark jacket"}, "approaching_gate",
                     "Person wearing a dark jacket standing near the main gate keypad after dark.", 0.90)]),
            _frame(4, 600, _ts(23, 58, 0), "driveway", "night",
                   "Drone repositions above the inner driveway to monitor the gate area; perimeter gate remains latched.",
                   []),
        ]
        return "Simulated: Nighttime Main Gate Person", "Demonstrates deterministic NIGHT_GATE_PERSON alerting under nighttime rules.", frames

    if scenario_key == "loitering_person":
        frames = [
            _frame(0, 0, _ts(16, 10, 0), "warehouse_yard", "day",
                   "Afternoon sweep across the warehouse yard. One person in a grey hoodie enters near the south rack.",
                   [("person", {"clothing": "grey hoodie"}, "walking",
                     "Person in grey hoodie entering warehouse yard.", 0.93)]),
            _frame(1, 60, _ts(16, 11, 0), "warehouse_yard", "day",
                   "The same-looking person in a grey hoodie stands beside stacked pallets looking toward the doors.",
                   [("person", {"clothing": "grey hoodie"}, "standing",
                     "Person in grey hoodie remaining beside pallet stacks in warehouse yard.", 0.92)]),
            _frame(2, 120, _ts(16, 12, 0), "warehouse_yard", "day",
                   "Drone holds station over warehouse yard. Person in grey hoodie paces slowly in the same sector.",
                   [("person", {"clothing": "grey hoodie"}, "loitering",
                     "Person in grey hoodie pacing in warehouse yard for ~2 minutes.", 0.91)]),
            _frame(3, 180, _ts(16, 13, 0), "warehouse_yard", "day",
                   "Continued observation: person in grey hoodie remains near the side roll-up door.",
                   [("person", {"clothing": "grey hoodie"}, "loitering",
                     "Person in grey hoodie still in warehouse yard (~3 minutes elapsed).", 0.92)]),
            _frame(4, 240, _ts(16, 14, 0), "warehouse_yard", "day",
                   "Person in grey hoodie still positioned by the pallets with no visible equipment or cart.",
                   [("person", {"clothing": "grey hoodie"}, "loitering",
                     "Person in grey hoodie remains in warehouse yard (~4 minutes elapsed).", 0.90)]),
        ]
        return "Simulated: Warehouse Yard Loitering", "Demonstrates dwell-time accumulation and deterministic LOITERING alert.", frames

    if scenario_key == "normal_day_activity":
        frames = [
            _frame(0, 0, _ts(10, 0, 0), "main_gate", "day",
                   "Sunny mid-morning patrol. White delivery van enters cleanly through the main gate.",
                   [("van", {"color": "white", "make_model": "Transit Van"}, "entering_gate",
                     "White delivery van entering through open main gate.", 0.97)]),
            _frame(1, 120, _ts(10, 2, 0), "loading_bay", "day",
                   "White delivery van backs up to loading bay 1 for a routine daytime drop-off.",
                   [("van", {"color": "white", "make_model": "Transit Van"}, "unloading",
                     "White delivery van parked at loading bay 1.", 0.96)]),
            _frame(2, 240, _ts(10, 4, 0), "parking_lot", "day",
                   "Staff parking lot at ~65% capacity. Silver hatchback parked cleanly within marked bay.",
                   [("sedan", {"color": "silver", "make_model": "Honda Civic"}, "parked",
                     "Silver hatchback parked in staff lot.", 0.95)]),
            _frame(3, 420, _ts(10, 7, 0), "driveway", "day",
                   "Maintenance cart rolls south along the service driveway during normal operating hours.",
                   [("person", {"clothing": "high-vis vest", "role_hint": "staff"}, "walking",
                     "Staff member in high-vis vest walking across driveway.", 0.93)]),
            _frame(4, 720, _ts(10, 12, 0), "loading_bay", "day",
                   "Routine daytime patrol concludes with no anomalies detected across loading bay.",
                   [("sedan", {"color": "red", "make_model": "Compact SUV"}, "parked",
                     "Red compact SUV parked outside visitor reception.", 0.94)]),
        ]
        return "Simulated: Normal Daytime Activity", "Baseline patrol verifying zero unnecessary alerts during routine operations.", frames

    # Default: composite_full (16 frames spanning morning -> afternoon -> evening -> night)
    frames = [
        _frame(0, 0, _ts(8, 15, 0), "main_gate", "day",
               "Morning patrol launch. A blue Ford F-150 pickup passes through the open main gate.",
               [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "entering_gate",
                 "Blue Ford F-150 pickup entering the compound via the main gate.", 0.96)]),
        _frame(1, 60, _ts(8, 16, 0), "driveway", "day",
               "Aerial track over the driveway. The blue pickup heads toward the service garage.",
               [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "driving_through",
                 "Blue Ford F-150 driving north along driveway.", 0.95)]),
        _frame(2, 180, _ts(8, 18, 0), "garage", "day",
               "Garage bay exterior. The blue pickup stops briefly before pulling away toward the exit.",
               [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "departing",
                 "Blue Ford F-150 leaving garage apron.", 0.94)]),
        _frame(3, 600, _ts(10, 0, 0), "loading_bay", "day",
               "Routine daytime logistics check. A white delivery van is docked at loading bay 1.",
               [("van", {"color": "white", "make_model": "Transit Van"}, "unloading",
                 "White delivery van conducting routine unloading at loading bay 1.", 0.97)]),
        _frame(4, 900, _ts(10, 5, 0), "parking_lot", "day",
               "Mid-morning parking lot overview. Silver sedan parked neatly in row A.",
               [("sedan", {"color": "silver", "make_model": "Honda Civic"}, "parked",
                 "Silver sedan parked in staff lot row A.", 0.95)]),
        _frame(5, 1320, _ts(11, 40, 0), "main_gate", "day",
               "Late-morning gate sweep. A similar-looking blue Ford F-150 pickup approaches the main gate again.",
               [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "re-entering_gate",
                 "Similar-looking blue Ford F-150 pickup observed near main gate (~3h 25m after first sighting).", 0.92)]),
        _frame(6, 1440, _ts(11, 42, 0), "garage", "day",
               "Drone checks garage apron. Blue pickup slows near bay 2.",
               [("pickup_truck", {"color": "blue", "make_model": "Ford F-150"}, "slowing_down",
                 "Blue Ford F-150 slowing near garage bay 2.", 0.91)]),
        _frame(7, 2100, _ts(14, 30, 0), "perimeter", "day",
               "Afternoon perimeter orbit. Fence line clear; calm daytime visibility.",
               []),
        _frame(8, 2500, _ts(16, 10, 0), "warehouse_yard", "day",
               "Warehouse yard monitoring pass. A person in a grey hoodie enters near the south pallet rack.",
               [("person", {"clothing": "grey hoodie"}, "walking",
                 "Person in grey hoodie entering warehouse yard.", 0.93)]),
        _frame(9, 2560, _ts(16, 11, 0), "warehouse_yard", "day",
               "Person in a grey hoodie remains standing beside stacked pallets.",
               [("person", {"clothing": "grey hoodie"}, "standing",
                 "Person in grey hoodie standing beside pallet stacks.", 0.92)]),
        _frame(10, 2620, _ts(16, 12, 0), "warehouse_yard", "day",
               "Warehouse yard follow-up. Person in grey hoodie paces slowly without cargo or equipment.",
               [("person", {"clothing": "grey hoodie"}, "loitering",
                 "Person in grey hoodie pacing in warehouse yard (~2 minutes).", 0.91)]),
        _frame(11, 2690, _ts(16, 13, 10), "warehouse_yard", "day",
               "Continued hover above warehouse yard. Person in grey hoodie remains near the side shutter.",
               [("person", {"clothing": "grey hoodie"}, "loitering",
                 "Person in grey hoodie remains in warehouse yard (>3 minutes).", 0.90)]),
        _frame(12, 3200, _ts(19, 15, 0), "north_fence", "dusk",
               "Dusk perimeter check along the north fence. Motion lighting active; no anomalies.",
               []),
        _frame(13, 3800, _ts(22, 42, 0), "restricted_storage", "night",
               "Nighttime sweep detects a person entering the restricted storage cage boundary.",
               [("person", {"clothing": "dark jacket"}, "entering_restricted_area",
                 "Person in dark jacket observed inside restricted_storage boundary at night.", 0.89)]),
        _frame(14, 4100, _ts(23, 52, 0), "main_gate", "night",
               "Main gate exterior under floodlight. A person in a dark jacket stands close to the closed keypad.",
               [("person", {"clothing": "dark jacket"}, "approaching_gate",
                 "Person wearing dark jacket near main gate keypad at 23:52.", 0.91)]),
        _frame(15, 4220, _ts(23, 54, 0), "dock", "night",
               "Drone completes final orbit and begins return-to-dock approach. Battery reserve nominal.",
               []),
    ]
    return (
        "Simulated: Full 24h Compound Patrol",
        "All core scenarios combined in chronological order. All observations and telemetry are clearly labeled as simulated.",
        frames,
    )
