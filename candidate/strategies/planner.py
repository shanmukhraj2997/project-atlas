"""Collision-free 3D path planning and IK branch selection for ATLAS-6R."""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Optional, Tuple

from .perception import obstacle_bounding_radius_xy

# ATLAS-6R motor speed limits (rad/s) from docs/API_AND_ROBOT.md
MAX_JOINT_SPEEDS = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0]


def joint_distance(q1: List[float], q2: List[float]) -> float:
    """Euclidean distance in 6-DOF joint space."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(q1, q2)))


def estimate_motion_cost(q1: List[float], q2: List[float]) -> float:
    """Estimated motion time (s) based on slowest motor + small smoothness term."""
    dt = max(abs(a - b) / spd for a, b, spd in zip(q1, q2, MAX_JOINT_SPEEDS))
    return 0.15 + dt + 0.01 * joint_distance(q1, q2)


def clamp_to_workspace(
    pos: List[float], workspace: Dict[str, Any], margin: float = 0.06
) -> List[float]:
    """Clamp a 3D point inside the workspace bounds with a safety margin."""
    x = max(workspace["xMin"] + margin, min(workspace["xMax"] - margin, pos[0]))
    y = max(workspace["yMin"] + margin, min(workspace["yMax"] - margin, pos[1]))
    z = max(workspace["zMin"] + 0.08, min(workspace["zMax"] - margin, pos[2]))
    return [x, y, z]


def check_pose_collision(
    client: Any, joints: List[float], safety_margin: float = 0.0
) -> Tuple[bool, List[Dict[str, Any]], float]:
    """Check if a single joint configuration is colliding."""
    opts = {"safetyMargin": safety_margin} if safety_margin > 0 else {}
    resp = client.check_collision(joints, opts)
    if not resp.get("ok"):
        return True, [], -1.0
    data = resp["data"]
    return bool(data["colliding"]), data.get("contacts", []), float(data.get("minClearance", 0.0))


def is_segment_clear(
    client: Any, q_from: List[float], q_to: List[float], safety_margin: float = 0.0
) -> Tuple[bool, List[Dict[str, Any]], float]:
    """Check swept collision along the joint-space segment from q_from to q_to."""
    opts = {"safetyMargin": safety_margin} if safety_margin > 0 else {}
    resp = client.check_collision({"fromJoints": q_from, "toJoints": q_to}, opts)
    if not resp.get("ok"):
        return False, [], -1.0
    data = resp["data"]
    return (not bool(data["colliding"])), data.get("contacts", []), float(data.get("minClearance", 0.0))


def solve_valid_ik_branches(
    client: Any,
    position: List[float],
    yaw: float,
    seed_joints: List[float],
    safety_margin: float = 0.0,
) -> List[List[float]]:
    """Return all collision-free IK solutions sorted by motion cost from seed_joints."""
    resp = client.solve_ik({"position": position, "yaw": yaw}, {"seedJoints": seed_joints})
    if not resp.get("ok"):
        return []
    data = resp["data"]
    candidates: List[List[float]] = []
    if data.get("joints"):
        candidates.append(data["joints"])
    for sol in data.get("allSolutions", []):
        q = sol["joints"] if isinstance(sol, dict) else sol
        if q and q not in candidates:
            candidates.append(q)

    valid: List[List[float]] = []
    for q in candidates:
        colliding, contacts, _ = check_pose_collision(client, q, safety_margin=safety_margin)
        if not colliding:
            valid.append(q)
        elif not valid:
            # Keep track in case all collide; caller can inspect if needed
            pass

    valid.sort(key=lambda q: estimate_motion_cost(seed_joints, q))
    return valid


def _generate_candidate_waypoints(
    p_start: List[float],
    p_goal: List[float],
    env: Dict[str, Any],
) -> List[List[float]]:
    """Generate deterministic 3D candidate waypoints for 1-waypoint obstacle avoidance."""
    ws = env["workspace"]
    mx = 0.5 * (p_start[0] + p_goal[0])
    my = 0.5 * (p_start[1] + p_goal[1])
    dx = p_goal[0] - p_start[0]
    dy = p_goal[1] - p_start[1]
    seg_len = math.hypot(dx, dy) or 1.0
    # Unit perpendicular vector in XY
    px, py = -dy / seg_len, dx / seg_len

    candidates: List[List[float]] = []

    # 1. Overhead & mid-corridor midpoint candidates + start/goal vertical-lateral pullbacks
    for z in (0.36, 0.42, 0.48, 0.56, 0.68, 0.80):
        candidates.append(clamp_to_workspace([mx, my, z], ws))
    for dy_off in (-0.22, 0.22):
        candidates.append(clamp_to_workspace([p_start[0], p_start[1] + dy_off, p_start[2]], ws))
        candidates.append(clamp_to_workspace([p_start[0], p_start[1] + dy_off, 0.62], ws))
        candidates.append(clamp_to_workspace([p_goal[0], p_goal[1] + dy_off, 0.55], ws))
    for z in (0.45, 0.62, 0.78):
        candidates.append(clamp_to_workspace([p_goal[0], p_goal[1], z], ws))

    # 2. Lateral / radial detours around each obstacle
    for obs in env.get("obstacles", []):
        cx, cy, r_obs = obstacle_bounding_radius_xy(obs)
        for clearance in (0.14, 0.22):
            offset = r_obs + clearance
            # Perpendicular to start->goal line around obstacle
            for sign in (1.0, -1.0):
                for z in (0.30, 0.48, 0.65):
                    candidates.append(clamp_to_workspace([cx + sign * px * offset, cy + sign * py * offset, z], ws))
            # Radial inward (toward base) and outward (away from base) around obstacle
            rad = math.hypot(cx, cy) or 1.0
            rx, ry = cx / rad, cy / rad
            for sign in (1.0, -1.0):
                for z in (0.30, 0.48, 0.65):
                    candidates.append(clamp_to_workspace([cx + sign * rx * offset, cy + sign * ry * offset, z], ws))

    # 3. General cylindrical arc waypoints (inner & outer corridors)
    a_start = math.atan2(p_start[1], p_start[0])
    a_goal = math.atan2(p_goal[1], p_goal[0])
    a_mid = math.atan2(math.sin(a_start) + math.sin(a_goal), math.cos(a_start) + math.cos(a_goal))
    for r in (0.24, 0.36, 0.56, 0.68):
        for z in (0.35, 0.55, 0.72):
            candidates.append(clamp_to_workspace([r * math.cos(a_mid), r * math.sin(a_mid), z], ws))

    # Deduplicate while preserving deterministic order (rounded to 1 cm)
    seen = set()
    unique: List[List[float]] = []
    for pt in candidates:
        key = (round(pt[0], 2), round(pt[1], 2), round(pt[2], 2))
        if key not in seen:
            seen.add(key)
            unique.append(pt)
    return unique


def _prm_dijkstra_plan(
    client: Any,
    q_start: List[float],
    p_start: List[float],
    q_goal: List[float],
    p_goal: List[float],
    yaw: float,
    env: Dict[str, Any],
    safety_margin: float,
) -> Optional[List[List[float]]]:
    """Deterministic multi-waypoint roadmap + Dijkstra fallback for complex obstacle layouts."""
    ws = env["workspace"]
    sample_points: List[List[float]] = []

    # Add a deterministic cylindrical lattice covering reachable angles and radii first
    angles = [-1.35, -0.85, -0.40, 0.0, 0.40, 0.85, 1.35]
    for r in (0.26, 0.42, 0.60):
        for ang in angles:
            for z in (0.30, 0.55, 0.75):
                sample_points.append(clamp_to_workspace([r * math.cos(ang), r * math.sin(ang), z], ws))

    # Append obstacle-clearance and start/goal-specific candidates
    sample_points.extend(_generate_candidate_waypoints(p_start, p_goal, env))

    # Nodes: 0 = q_start, 1 = q_goal, 2..N = valid IK configs
    nodes: List[List[float]] = [q_start, q_goal]
    mid_seed = [0.5 * (a + b) for a, b in zip(q_start, q_goal)]

    seen_q = set()
    for pt in sample_points:
        branches = solve_valid_ik_branches(client, pt, yaw, mid_seed, safety_margin=safety_margin)
        for q in branches[:1]:
            q_key = tuple(round(v, 3) for v in q)
            if q_key not in seen_q:
                seen_q.add(q_key)
                nodes.append(q)
        if len(nodes) >= 95:
            break

    n = len(nodes)
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]

    # Connect each node to its k nearest neighbors in joint space if segment is clear
    k_neighbors = 12
    for i in range(n):
        dists = []
        for j in range(n):
            if i == j:
                continue
            dists.append((estimate_motion_cost(nodes[i], nodes[j]), j))
        dists.sort()
        connected = 0
        for cost, j in dists[: k_neighbors * 2]:
            if connected >= k_neighbors:
                break
            # Avoid duplicate edge checks
            if any(nbr == j for nbr, _ in adj[i]):
                connected += 1
                continue
            ok, _, _ = is_segment_clear(client, nodes[i], nodes[j], safety_margin=safety_margin)
            if ok:
                adj[i].append((j, cost))
                adj[j].append((i, cost))
                connected += 1

    # Dijkstra from 0 (q_start) to 1 (q_goal)
    dist_arr = [float("inf")] * n
    parent = [-1] * n
    dist_arr[0] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, 0)]

    while pq:
        d, u = heapq.heappop(pq)
        if u == 1:
            break
        if d > dist_arr[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist_arr[v]:
                dist_arr[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))

    if parent[1] == -1:
        return None

    # Reconstruct path
    idx_path: List[int] = []
    cur = 1
    while cur != -1:
        idx_path.append(cur)
        cur = parent[cur]
    idx_path.reverse()

    raw_path = [nodes[idx] for idx in idx_path]

    # Greedy shortcutting to remove unnecessary intermediate waypoints
    smoothed = [raw_path[0]]
    i = 0
    while i < len(raw_path) - 1:
        next_idx = i + 1
        for j in range(len(raw_path) - 1, i + 1, -1):
            ok, _, _ = is_segment_clear(client, raw_path[i], raw_path[j], safety_margin=safety_margin)
            if ok:
                next_idx = j
                break
        smoothed.append(raw_path[next_idx])
        i = next_idx

    return smoothed[1:]  # exclude q_start


def plan_joint_path(
    client: Any,
    q_start: List[float],
    p_start: List[float],
    q_goal: List[float],
    p_goal: List[float],
    yaw: float,
    env: Dict[str, Any],
    safety_margin: float = 0.002,
) -> List[List[float]]:
    """Plan a collision-free joint-space path from q_start to q_goal."""
    # 1. Direct segment check
    ok, _, _ = is_segment_clear(client, q_start, q_goal, safety_margin=safety_margin)
    if ok:
        return [q_goal]

    # 2. Fast 1-waypoint deterministic search
    mid_seed = [0.5 * (a + b) for a, b in zip(q_start, q_goal)]
    best_cost = float("inf")
    best_mid: Optional[List[float]] = None

    for pt in _generate_candidate_waypoints(p_start, p_goal, env):
        branches = solve_valid_ik_branches(client, pt, yaw, mid_seed, safety_margin=safety_margin)
        for q_mid in branches:
            c1 = estimate_motion_cost(q_start, q_mid)
            c2 = estimate_motion_cost(q_mid, q_goal)
            if c1 + c2 >= best_cost:
                continue
            ok1, _, _ = is_segment_clear(client, q_start, q_mid, safety_margin=safety_margin)
            if not ok1:
                continue
            ok2, _, _ = is_segment_clear(client, q_mid, q_goal, safety_margin=safety_margin)
            if ok2:
                best_cost = c1 + c2
                best_mid = q_mid

    if best_mid is not None:
        return [best_mid, q_goal]

    # 3. Multi-waypoint PRM + Dijkstra fallback
    prm_path = _prm_dijkstra_plan(client, q_start, p_start, q_goal, p_goal, yaw, env, safety_margin)
    if prm_path is not None:
        return prm_path

    # 4. Retry PRM with zero extra margin if tight clearance
    if safety_margin > 0.0:
        prm_tight = _prm_dijkstra_plan(client, q_start, p_start, q_goal, p_goal, yaw, env, 0.0)
        if prm_tight is not None:
            return prm_tight

    raise RuntimeError(
        f"Failed to find collision-free path from {p_start} to {p_goal}."
    )


def visualize_joint_path(client: Any, q_start: List[float], joint_waypoints: List[List[float]]) -> None:
    """Compute FK along planned joint waypoints and display preview in 3D dashboard."""
    tcp_pts: List[List[float]] = []
    for q in [q_start] + joint_waypoints:
        fk = client.compute_fk(q)
        if fk.get("ok"):
            d = fk["data"]
            if isinstance(d, dict):
                if "endEffectorPose" in d:
                    tcp_pts.append(d["endEffectorPose"]["position"])
                elif "tcp" in d:
                    pos = d["tcp"]["position"] if isinstance(d["tcp"], dict) else d["tcp"]
                    tcp_pts.append(pos)
                elif "position" in d:
                    tcp_pts.append(d["position"])
    if len(tcp_pts) >= 2:
        client.set_planned_path(tcp_pts)
