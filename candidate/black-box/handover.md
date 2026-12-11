# ATLAS-6R Engineering Black Box — Shift Handover Summary

**System:** ATLAS-6R 6-Axis Robot Arm | **Active Controller:** Python (`candidate/controller/mission_controller.py`, configured via `candidate/atlas.config.json`)  
**Persistent Knowledge Store:** `candidate/black-box/handover.json` (queried programmatically via `candidate/black-box/store.js`)

---

## 1. VERIFIED Facts, Physical Limits & API Rules

- **[BB-01] Tool Offset & Carried-Box Clearance (`VERIFIED`)**: Wrist-to-TCP offset `dTool = 0.14 m`; `EM-01` is `0.07 × 0.07 × 0.08 m`. Swept collision checking covers all arm links, gripper, AND the carried `EM-01` OBB, so TCP must clear obstacle tops by at least `0.04 m` plus margin.  
  *Sources:* `01_shift_alpha_log.md`, `packages/robot-model/index.js`, `docs/API_AND_ROBOT.md`.
- **[BB-02] Safe Release Height (`VERIFIED`)**: Releasing `EM-01` (`openGripper`) more than `45 mm` above the destination surface triggers `UNSAFE_DROP_HEIGHT`. Our Python controller releases at `surfaceZ + obj_height / 2 + 0.004 m` (`4 mm` above surface).  
  *Sources:* `01_shift_alpha_log.md`, `docs/API_AND_ROBOT.md`, `candidate/controller/mission_controller.py`.
- **[BB-05] IK Branch Continuity (`VERIFIED`)**: Passing `seedJoints` (previous/current joints) to `solveIK` prevents ~180° J4/J6 wrist flips near `y = 0` or negative `x`, cutting joint travel and avoiding forearm sweeps. Implemented in `candidate/strategies/planner.py`.  
  *Sources:* `03_experiment_ik_flip.md (REC-03)`, `candidate/strategies/planner.py`.
- **[BB-07] Shifted Station B & Bounded Sensor Uncertainty (`VERIFIED`)**: Station B is shifted (`+40 mm Y` in `soak_test_fault`), and unheld object scans have bounded optical noise (`<= 10–12 mm XY`). This stays inside `graspRadiusXY = 0.032 m` and `tolerance = 0.025 m` **only if** the controller adds no arbitrary XY offset.  
  *Sources:* `04_maintenance_change_order.txt (MC-412)`, `07_open_questions.md (REC-07)`, `scenarios/public/soak_test_fault.json`.
- **[BB-08] Python Controller & Slip Recovery (`VERIFIED`)**: `GRIPPER_SLIP_FAULT` recovery (`openGripper()` → re-query `get_object_pose()` → retry `closeGripper()`) and dynamic 3D obstacle routing are implemented in Python and pass all 7 Level 1 validator checks (`0` collisions, `0` violations).  
  *Sources:* `candidate/controller/mission_controller.py`, `candidate/strategies/executor.py`, `assessment/results.json`.
- **[BB-09] Command Timing Overhead (`VERIFIED`)**: Every move command (`moveJoints` / `moveToPose`) adds `0.15 s` dispatch/settle overhead plus motion time governed by the slowest motor; `closeGripper` / `openGripper` take `0.35 s` each.  
  *Sources:* `docs/API_AND_ROBOT.md`.

---

## 2. OUTDATED & INCORRECT / FALSE Claims (Do Not Repeat)

- **[BB-03] `OUTDATED` — `baffle_main` is `0.28 m` tall and `z = 0.36 m` always clears barriers** (`01_shift_alpha_log.md`):  
  *Why:* `MC-412` (`04_maintenance_change_order.txt`) upgraded the central partition to `0.42 m`, making `z = 0.36 m` collide. Moreover, `obstacle_pillar_shifted` has a `0.88 m` tall cylinder (cannot fly over) and `efficiency_corridor` has a `0.68 m` overhead duct.
- **[BB-04] `INCORRECT / FALSE` — Safe maximum `speedScale` is `0.80`** (`02_experiment_speed_cap.json (REC-02)`, `05_shift_beta_contradiction.md`):  
  *Why:* Engineer M. Chen tested `speedScale = 1.2`, which failed with `"Invalid speedScale 1.2; must be within [0.05, 1]."`, and guessed `0.80` as a cap. Both `docs/API_AND_ROBOT.md` and the simulator engine allow `speedScale` up to `1.0`.
- **[BB-06] `INCORRECT / FALSE` — Station A grasp failure was an IK bug requiring edits to `packages/kinematics/index.js`** (`05_shift_beta_contradiction.md`):  
  *Why:* `06_raw_fault_trace.json (REC-06)` proves IK was accurate (`dXY = 9.4 mm` within `32 mm` grasp radius) and the real cause was `GRIPPER_SLIP_FAULT` on attempt #1, which recovered cleanly via `openGripper()` + retry. Also `packages/` is protected.

---

## 3. Current Baseline & Level 2 Next Actions

- **[BB-10] Baseline Benchmark (`candidate/experiments/baseline_metrics.json`, 35 runs across 7 scenarios):**
  - `avgSimTime`: `7.0072 s` | `avgJointMovement`: `9.8187 rad` | `avgPathLength`: `1.9919 m` | `avgCommandCount`: `9.43` | `successRate`: `100%` (`0` collisions, `0` violations).
  - `efficiency_corridor`: `7.2393 s`, `9.0208 rad`, `1.9157 m`, `10 cmds`.
- **Next Actions for Any Fresh Engineer / AI Agent:**
  1. Keep `candidate/experiments/baseline_metrics.json` intact as the pre-optimization reference.
  2. Optimize `candidate/controller/mission_controller.py` and `candidate/strategies/planner.py` (e.g., use `speedScale = 1.0` where safe, eliminate unnecessary final retract, reduce hover height when clear, and optimize 1-waypoint/direct routing) while keeping `0` collisions and `0` violations.
  3. Verify with:
     - `npm run benchmark -- --scenario all --runs 5 --compare-baseline`
     - `npm run validate -- --level 2`
     - `npm run test`
