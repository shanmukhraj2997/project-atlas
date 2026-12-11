# Level 2 Engineering Questionnaire & Optimization Report

## Part A — Questionnaire Answers

1. **Black Box Design**:
   I implemented a persistent JSON-backed knowledge store ([`candidate/black-box/handover.json`](../black-box/handover.json)) paired with [`candidate/black-box/store.js`](../black-box/store.js) (`saveEntry`, `listEntries`, `queryEntries`, `exportHandover`) and a human/LLM-readable summary ([`candidate/black-box/handover.md`](../black-box/handover.md)). Every entry carries an explicit reliability status (`VERIFIED`, `OUTDATED`, `INCORRECT / FALSE`, or `UNVERIFIED`), evidence, and source citations (`MC-412`, `REC-02`, `REC-03`, `REC-06`, `REC-07`, and simulator source files) so a fresh engineer or AI chat can query or read the truth in one pass without repeating old investigations.

2. **Contradictions Caught**:
   - **False `speedScale <= 0.80` cap (`02_experiment_speed_cap.json` / `05_shift_beta_contradiction.md`)**: Engineer M. Chen tested `speedScale = 1.2`, which failed with `"Invalid speedScale 1.2; must be within [0.05, 1]."`, and guessed `0.80` as the limit. Cross-checking against `docs/API_AND_ROBOT.md` and `tests/engine.test.js` confirmed `speedScale = 1.0` is legal and safe.
   - **Misdiagnosed Station A grasp failure (`05_shift_beta_contradiction.md` vs. `06_raw_fault_trace.json`)**: Shift Beta blamed IK accuracy and proposed editing `packages/kinematics/index.js`, whereas `REC-06` proved IK landed at `dXY = 9.4 mm` (well inside `graspRadiusXY = 32 mm`) and the real cause was `GRIPPER_SLIP_FAULT`, which recovers via `openGripper()` and retry.
   - **Outdated `0.28 m` barrier height (`01_shift_alpha_log.md` vs. `04_maintenance_change_order.txt`)**: `MC-412` upgraded `baffle_main` to `0.42 m`, making Shift Alpha's `z = 0.36 m` clearance assumption obsolete.

3. **Optimization Hypothesis & Result**:
   From `candidate/experiments/baseline_metrics.json`, the main bottlenecks were: (a) sub-maximal `speedScale` (`0.45–0.90` instead of `1.0` on collision-checked moves), (b) an unnecessary post-release retract move (`+1` command and `+0.15 s` overhead + joint travel), (c) unnecessarily tall `+0.14 m` default hover offsets, and (d) missing mid-corridor `z` candidates (`0.36–0.48 m`) for `efficiency_corridor`. Updating `mission_controller.py` and `planner.py` cut aggregate `avgSimTime` from **`7.0072 s` to `5.2218 s` (`-25.48%`)**, `avgJointMovement` from **`9.8187 rad` to `9.6395 rad` (`-1.83%`)**, `avgPathLength` from **`1.9919 m` to `1.8881 m` (`-5.21%`)**, and `avgCommandCount` from **`9.43` to `8.57` (`-9.12%`)** across 35 runs with `100%` pass rate and `0` collisions.

4. **Trade-Offs & Continuity**:
   Lowering the default hover offset from `0.14 m` to `0.08 m`, reducing planner `safety_margin` from `0.004 m` to `0.002 m`, and increasing approach/transit `speedScale` to `0.85–1.0` trades a few millimeters of extra static clearance and post-release retract positioning for ~25.5% faster cycle times, while keeping full swept collision checking (`check_collision`) on every segment and pose. Using only `candidate/black-box/handover.md` and `store.js`, a fresh reader immediately sees verified limits (`dTool = 0.14 m`, `45 mm` drop limit, `speedScale <= 1.0`), debunked claims (`REC-02`, `REC-06`, `MC-412`), and exact benchmark/validation commands.

---

## Part B — Before vs. After Benchmark Comparison (`--scenario all --runs 5`, seeds `100..104`)

Baseline preserved in `candidate/experiments/baseline_metrics.json`.

| Scenario | Baseline Time (s) | Optimized Time (s) | Time Δ | Baseline Joint (rad) | Optimized Joint (rad) | Baseline Path (m) | Optimized Path (m) | Baseline Cmds | Optimized Cmds | Pass / Collisions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | 6.2229 | 4.3352 | -30.33% | 7.4094 | 6.4734 | 1.8213 | 1.5565 | 8 | 7 | 5/5 (0 col) |
| `obstacle_barrier` | 6.7680 | 4.8674 | -28.08% | 9.5632 | 8.7629 | 1.9674 | 1.7498 | 9 | 8 | 5/5 (0 col) |
| `obstacle_pillar_shifted` | 6.8485 | 5.0302 | -26.55% | 11.4063 | 10.4846 | 1.9047 | 1.6769 | 9 | 8 | 5/5 (0 col) |
| `obstacle_inner_block` | 6.8038 | 5.1574 | -24.20% | 8.9962 | 10.7931 | 1.9819 | 2.2449 | 9 | 8 | 5/5 (0 col) |
| `efficiency_corridor` | 7.2393 | 5.3485 | -26.12% | 9.0208 | 8.5759 | 1.9157 | 1.6944 | 10 | 9 | 5/5 (0 col) |
| `soak_test_fault` | 7.4750 | 5.5894 | -25.23% | 9.9969 | 9.3050 | 1.9945 | 1.7756 | 11 | 10 | 5/5 (0 col) |
| `custom_dual_corridor` | 7.6928 | 6.2245 | -19.09% | 12.3379 | 13.0813 | 2.3575 | 2.5186 | 10 | 10 | 5/5 (0 col) |
| **Aggregate (35 runs)** | **7.0072** | **5.2218** | **-25.48%** | **9.8187** | **9.6395** | **1.9919** | **1.8881** | **9.43** | **8.57** | **35/35 (0 col)** |
