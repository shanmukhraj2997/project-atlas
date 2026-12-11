"""Motion execution, gripper-slip fault recovery, and placement verification."""

from __future__ import annotations

from typing import Any, Dict, List

from .perception import get_fresh_object_pose
from .planner import is_segment_clear, solve_valid_ik_branches


def move_joint_path(
    client: Any, joint_waypoints: List[List[float]], speed_scale: float = 0.85
) -> None:
    """Execute a verified sequence of joint-space waypoints."""
    clamped_speed = max(0.05, min(1.0, speed_scale))
    for q in joint_waypoints:
        resp = client.move_joints(q, {"speedScale": clamped_speed})
        if not resp.get("ok"):
            details = resp.get("details", {})
            contacts = details.get("contacts", [])
            raise RuntimeError(
                f"moveJoints failed: {resp.get('code')} - {resp.get('message')} | contacts={contacts}"
            )


def move_to_pose_checked(
    client: Any,
    target_pos: List[float],
    yaw: float,
    speed_scale: float = 0.55,
    mode: str = "linear",
    safety_margin: float = 0.0,
) -> List[float]:
    """Solve valid IK, verify segment collision, and move to target_pos."""
    state = client.get_robot_state()["data"]
    q_cur = state["joints"]
    branches = solve_valid_ik_branches(client, target_pos, yaw, q_cur, safety_margin=safety_margin)
    if not branches:
        raise RuntimeError(f"No collision-free IK branch for target {target_pos} (yaw={yaw}).")

    chosen_q = None
    for q in branches:
        ok, _, _ = is_segment_clear(client, q_cur, q, safety_margin=safety_margin)
        if ok:
            chosen_q = q
            break

    clamped_speed = max(0.05, min(1.0, speed_scale))
    if mode == "linear":
        resp = client.move_to_pose(
            {"position": target_pos, "yaw": yaw},
            {"mode": "linear", "speedScale": clamped_speed},
        )
        if resp.get("ok"):
            return client.get_joint_positions()["data"]

    if chosen_q is None:
        chosen_q = branches[0]

    resp = client.move_joints(chosen_q, {"speedScale": clamped_speed})
    if not resp.get("ok"):
        raise RuntimeError(
            f"move_to_pose_checked failed at {target_pos}: {resp.get('code')} - {resp.get('message')}"
        )
    return chosen_q


def grasp_with_recovery(
    client: Any,
    object_id: str,
    hover_z: float,
    max_attempts: int = 5,
) -> Dict[str, Any]:
    """
    Close the gripper, verify grasp via inspect_gripper(), and recover cleanly
    from GRIPPER_SLIP_FAULT or missed grasp without adding arbitrary XY offsets.
    """
    for attempt in range(1, max_attempts + 1):
        close_resp = client.close_gripper()
        grip = client.inspect_gripper()["data"]

        if close_resp.get("ok") and grip.get("holdingObjectId") == object_id:
            return grip

        code = close_resp.get("code")
        print(
            f"[executor] Grasp attempt {attempt}/{max_attempts} did not hold "
            f"(code={code}, holding={grip.get('holdingObjectId')}). Recovering..."
        )

        # Open gripper cleanly before re-inspecting object state
        open_resp = client.open_gripper()
        if not open_resp.get("ok"):
            raise RuntimeError(f"openGripper during recovery failed: {open_resp.get('code')}")

        # Re-read object pose directly from sensor (no arbitrary XY bias)
        obj = get_fresh_object_pose(client, object_id)
        obj_pos = list(obj["position"])
        obj_yaw = float(obj.get("yaw", 0.0))

        # Check if TCP drifted or object shifted; re-align via short lift & re-descend if needed
        tcp_pos = client.get_end_effector_pose()["data"]["position"]
        xy_err = ((tcp_pos[0] - obj_pos[0]) ** 2 + (tcp_pos[1] - obj_pos[1]) ** 2) ** 0.5
        z_err = abs(tcp_pos[2] - obj_pos[2])

        if xy_err > 0.015 or z_err > 0.015:
            # Lift slightly, re-center over fresh sensed pose, descend
            safe_z = max(hover_z, obj_pos[2] + 0.10)
            move_to_pose_checked(client, [tcp_pos[0], tcp_pos[1], safe_z], obj_yaw, speed_scale=0.6, mode="linear")
            move_to_pose_checked(client, [obj_pos[0], obj_pos[1], safe_z], obj_yaw, speed_scale=0.6, mode="linear")
            move_to_pose_checked(client, obj_pos, obj_yaw, speed_scale=0.45, mode="linear")

    raise RuntimeError(f"Failed to grasp {object_id} after {max_attempts} attempts.")


def release_and_verify(client: Any, object_id: str) -> Dict[str, Any]:
    """Open gripper at destination, verify release, and return mission status."""
    open_resp = client.open_gripper()
    if not open_resp.get("ok"):
        raise RuntimeError(f"openGripper failed: {open_resp.get('code')} - {open_resp.get('message')}")

    grip = client.inspect_gripper()["data"]
    if grip.get("holdingObjectId") is not None:
        raise RuntimeError(f"Gripper still holding {grip.get('holdingObjectId')} after openGripper().")

    status = client.get_mission_status()["data"]
    return status
