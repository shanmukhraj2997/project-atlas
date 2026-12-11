"""Perception and environment-interpretation helpers for ATLAS-6R."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def scan_world(client: Any) -> Dict[str, Any]:
    """Scan the workspace and return environment metadata."""
    resp = client.scan_environment()
    if not resp.get("ok"):
        raise RuntimeError(f"scanEnvironment failed: {resp.get('code')} - {resp.get('message')}")
    return resp["data"]


def find_target_object(env: Dict[str, Any], object_id: Optional[str] = None) -> Dict[str, Any]:
    """Locate the target object in the scanned environment."""
    objects: List[Dict[str, Any]] = env.get("objects", [])
    if not objects:
        raise RuntimeError("No objects found in environment scan.")

    desired_id = object_id or env.get("destination", {}).get("targetObjectId") or "EM-01"
    for obj in objects:
        if obj.get("id") == desired_id:
            return obj
    return objects[0]


def get_fresh_object_pose(client: Any, object_id: str) -> Dict[str, Any]:
    """Query the latest pose of an object without adding arbitrary XY offsets."""
    resp = client.get_object_pose(object_id)
    if not resp.get("ok"):
        raise RuntimeError(f"getObjectPose({object_id}) failed: {resp.get('code')} - {resp.get('message')}")
    return resp["data"]


def get_destination_info(env: Dict[str, Any]) -> Dict[str, Any]:
    """Extract destination coordinates and surface/tolerance parameters."""
    dest = env.get("destination")
    if not dest:
        raise RuntimeError("No destination found in environment scan.")

    # Cross-check with destination platform if present
    dest_id = dest.get("id")
    platform = next((p for p in env.get("platforms", []) if p.get("id") == dest_id), None)
    surface_z = dest.get("surfaceZ")
    if surface_z is None and platform is not None:
        surface_z = platform["position"][2] + platform["size"][2] * 0.5

    return {
        "id": dest_id,
        "position": list(dest["position"]),
        "surfaceZ": float(surface_z if surface_z is not None else 0.04),
        "tolerance": float(dest.get("tolerance", 0.025)),
        "zTolerance": float(dest.get("zTolerance", 0.012)),
        "yaw": float(platform.get("yaw", 0.0)) if platform else 0.0,
    }


def obstacle_bounding_radius_xy(obs: Dict[str, Any]) -> Tuple[float, float, float]:
    """Return (cx, cy, radius_xy) for a box or cylinder obstacle."""
    pos = obs["position"]
    cx, cy = float(pos[0]), float(pos[1])
    if obs.get("type") == "cylinder":
        r = float(obs.get("radius", 0.08))
    else:
        sx, sy = float(obs["size"][0]), float(obs["size"][1])
        r = 0.5 * (sx * sx + sy * sy) ** 0.5
    return cx, cy, r
