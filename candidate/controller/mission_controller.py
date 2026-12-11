"""
PROJECT ATLAS — Level 1 Fault-Resilient Mission Controller (Python)

Dynamically scans the workspace, plans collision-free 3D paths using
swept collision checking and multi-branch IK, handles bounded sensor
uncertainty without arbitrary XY bias, and recovers from GRIPPER_SLIP_FAULT.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))
sys.path.insert(0, str(REPO_ROOT / "candidate"))

from atlas_client import AtlasClient  # noqa: E402
from strategies.executor import (  # noqa: E402
    grasp_with_recovery,
    move_joint_path,
    move_to_pose_checked,
    release_and_verify,
)
from strategies.perception import (  # noqa: E402
    find_target_object,
    get_destination_info,
    get_fresh_object_pose,
    scan_world,
)
from strategies.planner import (  # noqa: E402
    is_segment_clear,
    plan_joint_path,
    solve_valid_ik_branches,
    visualize_joint_path,
)


def _choose_hover_config(
    client: AtlasClient,
    xy: list[float],
    base_z: float,
    yaw: float,
    seed_joints: list[float],
) -> tuple[list[float], list[float]]:
    """Select the lowest-cost collision-free hover pose above [x, y, base_z]."""
    for dz in (0.14, 0.18, 0.24, 0.10):
        pos = [xy[0], xy[1], base_z + dz]
        branches = solve_valid_ik_branches(client, pos, yaw, seed_joints, safety_margin=0.002)
        if branches:
            return pos, branches[0]
    raise RuntimeError(f"No valid hover IK configuration above {xy}.")


def run_mission(client: AtlasClient) -> None:
    env = scan_world(client)
    state = client.get_robot_state()["data"]
    q_home = state["joints"]
    p_home = state["endEffectorPose"]["position"]

    target_obj = find_target_object(env)
    obj_id = target_obj["id"]
    obj = get_fresh_object_pose(client, obj_id)
    obj_pos = list(obj["position"])
    obj_size = list(obj.get("size", [0.07, 0.07, 0.08]))
    obj_yaw = float(obj.get("yaw", 0.0))

    dest = get_destination_info(env)
    dest_pos = dest["position"]
    dest_yaw = dest["yaw"]

    print(
        f"[mission] Scenario={env['scenarioId']} | Target={obj_id}@{obj_pos} "
        f"| Dest={dest['id']}@{dest_pos} | Obstacles={len(env.get('obstacles', []))}"
    )

    # 1. Plan & execute collision-free transit from Home -> Pick Hover
    pick_hover_pos, q_pick_hover = _choose_hover_config(
        client, obj_pos[:2], obj_pos[2], obj_yaw, q_home
    )
    path_to_pick = plan_joint_path(
        client, q_home, p_home, q_pick_hover, pick_hover_pos, obj_yaw, env
    )
    visualize_joint_path(client, q_home, path_to_pick)
    move_joint_path(client, path_to_pick, speed_scale=0.9)

    # 2. Descend to grasp pose (using fresh sensed pose directly, no arbitrary XY offset)
    move_to_pose_checked(client, obj_pos, obj_yaw, speed_scale=0.5, mode="linear")

    # 3. Grasp with slip-fault recovery & inspect_gripper verification
    grip = grasp_with_recovery(client, obj_id, pick_hover_pos[2])
    print(f"[mission] Grasped {obj_id} (quality={grip.get('graspQuality')})")

    # 4. Lift to pick hover (check_collision now accounts for carried box)
    move_to_pose_checked(client, pick_hover_pos, obj_yaw, speed_scale=0.6, mode="linear")
    cur_state = client.get_robot_state()["data"]
    q_cur = cur_state["joints"]
    p_cur = cur_state["endEffectorPose"]["position"]

    # 5. Plan & execute collision-free transit from Pick Hover -> Dest Hover (with carried box)
    dest_hover_pos, q_dest_hover = _choose_hover_config(
        client, dest_pos[:2], dest_pos[2], dest_yaw, q_cur
    )
    path_to_dest = plan_joint_path(
        client, q_cur, p_cur, q_dest_hover, dest_hover_pos, dest_yaw, env
    )
    visualize_joint_path(client, q_cur, path_to_dest)
    move_joint_path(client, path_to_dest, speed_scale=0.85)

    # 6. Descend to safe release height (4 mm above resting center = 4 mm above surface)
    release_z = dest["surfaceZ"] + obj_size[2] * 0.5 + 0.004
    release_pos = [dest_pos[0], dest_pos[1], release_z]
    move_to_pose_checked(client, release_pos, dest_yaw, speed_scale=0.45, mode="linear")

    # 7. Release & verify mission status
    status = release_and_verify(client, obj_id)
    print(
        f"[mission] Released {obj_id} | success={status.get('success')} "
        f"| reason={status.get('reason')} | placementError={status.get('placementError')}"
    )

    # 8. Retract cleanly to destination hover if clear
    q_after = client.get_joint_positions()["data"]
    ok_retract, _, _ = is_segment_clear(client, q_after, q_dest_hover)
    if ok_retract:
        move_joint_path(client, [q_dest_hover], speed_scale=0.8)

    if not status.get("success"):
        raise RuntimeError(f"Mission failed: {status.get('reason')} | {status.get('criteria')}")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
