"""Simulated drone telemetry generator synchronized to frame timestamps."""

import math
from datetime import datetime
from typing import Dict, Tuple

# Property coordinate waypoints around a fictional industrial compound (near Bengaluru outskirts)
ZONE_COORDS: Dict[str, Tuple[float, float, float]] = {
    "main_gate": (12.97160, 77.59460, 18.5),
    "driveway": (12.97188, 77.59472, 22.0),
    "parking_lot": (12.97212, 77.59505, 25.0),
    "garage": (12.97228, 77.59528, 24.0),
    "warehouse_yard": (12.97245, 77.59482, 28.0),
    "restricted_storage": (12.97268, 77.59445, 26.5),
    "fuel_depot": (12.97255, 77.59418, 29.0),
    "server_annex": (12.97218, 77.59430, 21.0),
    "north_fence": (12.97290, 77.59495, 30.0),
    "loading_bay": (12.97236, 77.59540, 23.5),
    "perimeter": (12.97205, 77.59480, 27.0),
    "dock": (12.97150, 77.59450, 10.0),
}


def generate_telemetry_record(
    *,
    telemetry_id: str,
    patrol_id: str,
    frame_id: str,
    frame_index: int,
    timestamp_sec: float,
    recorded_at: datetime,
    zone: str,
    prev_coords: Tuple[float, float] | None = None,
) -> Dict:
    """Create a deterministic, realistic simulated telemetry point synced to a frame."""
    zone_key = zone.lower().strip().replace(" ", "_")
    base_lat, base_lon, base_alt = ZONE_COORDS.get(zone_key, ZONE_COORDS["perimeter"])

    # Gentle patrol drift so sequential frames show plausible drone motion
    lat = round(base_lat + math.sin(frame_index * 0.7) * 0.00008, 6)
    lon = round(base_lon + math.cos(frame_index * 0.7) * 0.00008, 6)
    altitude_m = round(base_alt + math.sin(frame_index * 0.5) * 1.4, 1)

    # Drain ~0.6% battery per minute of patrol + slight baseline drop per frame
    battery_pct = round(max(14.0, 96.0 - (timestamp_sec / 60.0) * 0.55 - frame_index * 0.25), 1)

    speed_mps = round(3.2 + abs(math.sin(frame_index * 0.9)) * 4.5, 1)
    if prev_coords is not None:
        dlat = lat - prev_coords[0]
        dlon = lon - prev_coords[1]
        angle = math.degrees(math.atan2(dlon, dlat))
        heading_deg = round((angle + 360.0) % 360.0, 1)
    else:
        heading_deg = round((frame_index * 37.0) % 360.0, 1)

    return {
        "id": telemetry_id,
        "patrol_id": patrol_id,
        "frame_id": frame_id,
        "timestamp_sec": round(float(timestamp_sec), 2),
        "recorded_at": recorded_at,
        "latitude": lat,
        "longitude": lon,
        "altitude_m": altitude_m,
        "battery_pct": battery_pct,
        "speed_mps": speed_mps,
        "heading_deg": heading_deg,
        "zone": zone_key,
        "is_simulated": True,
    }
