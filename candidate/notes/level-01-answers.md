# Level 1 Engineering Questionnaire Answers

1. **Language & Routing Approach**:
   I chose **Python** using `AtlasClient` (`mode: "command"` in `candidate/atlas.config.json`) with modular helpers in `candidate/strategies/` (`perception.py`, `planner.py`, `executor.py`). The planner first checks direct swept joint-space segments with `check_collision`, then searches deterministic 1-waypoint overhead, obstacle-circumference, and cylindrical-arc detours across all valid `solve_ik` branches (`allSolutions`), and falls back to a deterministic cylindrical-lattice PRM + Dijkstra search with greedy shortcutting when needed.

2. **Physical Limits & Swept Collisions**:
   **Swept link and carried-box collision checking** (`check_collision({ fromJoints, toJoints })`) combined with **multi-branch IK selection** mattered most. A pose or segment that clears obstacles empty-handed can collide once the `0.07 × 0.07 × 0.08 m` energy module is attached, and releasing slightly above `surfaceZ + obj_height / 2` (`+4 mm`) avoids platform contact during collision checks while staying well below the `45 mm` `UNSAFE_DROP_HEIGHT` limit.

3. **Fault & Uncertainty Recovery**:
   In `soak_test_fault`, `close_gripper()` returned `GRIPPER_SLIP_FAULT` on the first attempt and `inspect_gripper()` confirmed `holdingObjectId` was `None`. The recovery loop calls `open_gripper()`, re-queries `get_object_pose("EM-01")` directly without adding any arbitrary XY bias (since `±10 mm` bounded noise is inside the `32 mm` XY grasp envelope), re-aligns only if needed, and retries `close_gripper()` until `inspect_gripper()` confirms the grasp.

4. **Custom Scenario & Verification**:
   I added `candidate/experiments/custom_dual_corridor.json`, which combines a `0.88 m` tall central cylinder (`[0.54, 0.0, 0.44]`) with an inner equipment rack (`[0.26, 0.0, 0.24]`) and shifted stations, forcing an outer-corridor transit. A dense multi-wall maze with narrow `< 12 cm` gaps or an obstacle placed directly above a station would still challenge the 65–95 node lattice without finer sampling. I directly verified `candidate/atlas.config.json` formatting by running `npm run sim -- --scenario baseline --seed 42`—which initially fell back to the JS starter because of JSONC `//` comments until I removed them—and verified all 5 public scenarios, baseline repeatability, and `npm run validate -- --level 1`.
