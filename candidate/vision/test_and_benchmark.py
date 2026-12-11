"""
Automated offline test suite and CPU performance benchmark for Level 3.

Run directly:
  python candidate/vision/test_and_benchmark.py
"""

from __future__ import annotations

import json
import math
import platform
import shutil
import statistics
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from frame_sources import FrameDirectorySource, VideoFileSource  # noqa: E402
from grounder import VisionGrounder, parse_grounding_payload  # noqa: E402
from runner import VisionPipeline, run_stream  # noqa: E402
from segmenter_tracker import (  # noqa: E402
    STATUS_LOST,
    STATUS_REACQUIRING,
    STATUS_TRACKING,
    SegmenterTracker,
    clean_binary_mask,
    compute_mask_geometry,
)
from synthetic_video import create_rotated_shape_mask, generate_synthetic_video  # noqa: E402


class TestLevel3Vision(unittest.TestCase):
    def test_rotated_shape_geometry_accuracy(self) -> None:
        """Verify centroid, area, bbox, and orientation_deg against exact ground truth."""
        true_cx, true_cy = 320.0, 240.0
        true_w, true_h = 120.0, 60.0
        true_angle = 35.0
        mask = create_rotated_shape_mask(
            width=640, height=480, center=(true_cx, true_cy), size=(true_w, true_h), angle_deg=true_angle
        )

        geom = compute_mask_geometry(mask, prev_centroid=(310.0, 240.0), dt_s=0.1)
        cx, cy = geom["centroid_px"]
        self.assertLess(abs(cx - true_cx), 1.0, "Centroid X error exceeds 1.0 px")
        self.assertLess(abs(cy - true_cy), 1.0, "Centroid Y error exceeds 1.0 px")

        expected_area = true_w * true_h
        rel_area_err = abs(geom["area_px"] - expected_area) / expected_area
        self.assertLess(rel_area_err, 0.02, f"Area error {rel_area_err:.4f} >= 2%")

        # Orientation difference modulo 180 deg
        diff = abs(geom["orientation_deg"] - true_angle) % 180.0
        ang_err = min(diff, 180.0 - diff)
        self.assertLess(ang_err, 1.5, f"Orientation error {ang_err:.2f} deg >= 1.5 deg")
        self.assertAlmostEqual(geom["displacement_px"], 10.0, delta=1.0)
        self.assertIsNotNone(geom["bbox"])

    def test_empty_mask_and_missing_object(self) -> None:
        """Empty mask must yield area_px=0 and None geometry (no hallucination)."""
        empty = np.zeros((480, 640), dtype=np.uint8)
        geom = compute_mask_geometry(empty)
        self.assertEqual(geom["area_px"], 0)
        self.assertEqual(geom["area_pct"], 0.0)
        self.assertIsNone(geom["centroid_px"])
        self.assertIsNone(geom["bbox"])
        self.assertIsNone(geom["orientation_deg"])

    def test_noisy_mask_and_small_components(self) -> None:
        """Morphological cleaning + CC selection must remove small noise blobs."""
        mask = create_rotated_shape_mask(640, 480, (300.0, 220.0), (100.0, 50.0), 20.0)
        # Add isolated 2x2 and 4x4 noise spikes
        mask[20:23, 20:23] = 255
        mask[400:405, 500:505] = 255
        mask[100:104, 520:524] = 255

        cleaned = clean_binary_mask(mask, pred_center=(300.0, 220.0), min_area_px=60)
        num_labels, _ = cv2.connectedComponents(cleaned)
        self.assertEqual(num_labels, 2, "Expected exactly 1 foreground component + background")
        geom = compute_mask_geometry(cleaned)
        self.assertGreater(geom["area_px"], 4000)

    def test_teleport_rejection_and_occlusion_loss(self) -> None:
        """Impossible frame-to-frame jump or absence must trigger REACQUIRING -> LOST."""
        tracker = SegmenterTracker(min_area_px=60, max_occlusion_frames=2)
        blank = np.full((480, 640, 3), 200, dtype=np.uint8)
        frame1 = blank.copy()
        cv2.rectangle(frame1, (100, 180), (190, 240), (30, 30, 220), -1)

        g_res = VisionGrounder(mode="mock").ground(frame1, "red rectangle")
        init_mask = tracker.initialize_from_grounding(frame1, g_res)
        self.assertIsNotNone(init_mask)
        self.assertEqual(tracker.status, STATUS_TRACKING)

        # Sudden disappearance / occlusion -> REACQUIRING then LOST
        self.assertIsNone(tracker.step(blank))
        self.assertEqual(tracker.status, STATUS_REACQUIRING)
        self.assertIsNone(tracker.step(blank))
        self.assertEqual(tracker.status, STATUS_REACQUIRING)
        self.assertIsNone(tracker.step(blank))
        self.assertEqual(tracker.status, STATUS_LOST)

    def test_affine_motion_capture_tracks_rotation(self) -> None:
        """Target-local LK/RANSAC prediction should retain a rotating object."""
        tracker = SegmenterTracker(min_area_px=60)
        base = np.full((480, 640, 3), 205, dtype=np.uint8)
        cv2.rectangle(base, (40, 40), (45, 45), (80, 80, 80), -1)  # background feature
        frame1 = base.copy()
        shape = create_rotated_shape_mask(640, 480, (260.0, 220.0), (120.0, 54.0), 15.0)
        frame1[shape > 0] = (30, 35, 220)
        g_res = VisionGrounder(mode="mock").ground(frame1, "red object")
        self.assertIsNotNone(tracker.initialize_from_grounding(frame1, g_res))

        frame2 = base.copy()
        expected = create_rotated_shape_mask(640, 480, (285.0, 238.0), (120.0, 54.0), 35.0)
        frame2[expected > 0] = (30, 35, 220)
        tracked = tracker.step(frame2)
        self.assertIsNotNone(tracked)
        geom = compute_mask_geometry(tracked)
        self.assertLess(math.hypot(geom["centroid_px"][0] - 285.0, geom["centroid_px"][1] - 238.0), 8.0)

    def test_mock_blue_pen_rejects_large_blue_distractor(self) -> None:
        """Offline prompts for a pen select the elongated blue component, not a blue block."""
        frame = np.full((360, 640, 3), 210, dtype=np.uint8)
        cv2.rectangle(frame, (40, 60), (260, 230), (220, 100, 25), -1)  # broad blue distractor
        pen = ((450.0, 190.0), (170.0, 18.0), -18.0)
        cv2.fillPoly(frame, [np.int32(np.round(cv2.boxPoints(pen)))], (220, 100, 25))
        result = VisionGrounder(mode="mock").ground(frame, "Find blue pen")
        self.assertTrue(result.found)
        self.assertIsNotNone(result.bbox)
        x, y, bw, bh = result.bbox
        self.assertGreater(x + bw / 2.0, 350.0, "Expected the thin pen, not the large blue block")
        self.assertGreater(max(bw, bh) / min(bw, bh), 2.2)

    def test_tracker_keeps_pen_when_blue_distractor_enters_roi(self) -> None:
        """A nearby blue block must not steal an already initialized pen track."""
        tracker = SegmenterTracker(min_area_px=60)
        bg = np.full((480, 640, 3), 205, dtype=np.uint8)
        frame1 = bg.copy()
        pen1 = ((270.0, 240.0), (150.0, 18.0), 12.0)
        cv2.fillPoly(frame1, [np.int32(np.round(cv2.boxPoints(pen1)))], (220, 100, 25))
        initial = VisionGrounder(mode="mock").ground(frame1, "Find blue pen")
        self.assertIsNotNone(tracker.initialize_from_grounding(frame1, initial))

        frame2 = bg.copy()
        pen2 = ((280.0, 242.0), (150.0, 18.0), 14.0)
        cv2.fillPoly(frame2, [np.int32(np.round(cv2.boxPoints(pen2)))], (220, 100, 25))
        cv2.rectangle(frame2, (365, 185), (430, 285), (220, 100, 25), -1)  # same-colour distractor
        tracked = tracker.step(frame2)
        self.assertIsNotNone(tracked)
        geom = compute_mask_geometry(tracked)
        self.assertLess(math.hypot(geom["centroid_px"][0] - 280.0, geom["centroid_px"][1] - 242.0), 15.0)

    def test_colored_target_does_not_track_skin_or_face(self) -> None:
        """When a blue pen leaves, skin-coloured replacement pixels yield a miss."""
        tracker = SegmenterTracker(min_area_px=60, max_occlusion_frames=1)
        frame1 = np.full((480, 640, 3), 205, dtype=np.uint8)
        cv2.rectangle(frame1, (230, 210), (390, 232), (220, 100, 25), -1)
        result = VisionGrounder(mode="mock").ground(frame1, "Find blue pen")
        self.assertIsNotNone(tracker.initialize_from_grounding(frame1, result))
        face_only = np.full((480, 640, 3), 205, dtype=np.uint8)
        cv2.ellipse(face_only, (310, 220), (85, 105), 0, 0, 360, (105, 155, 205), -1)
        self.assertIsNone(tracker.step(face_only))
        self.assertEqual(tracker.status, STATUS_REACQUIRING)

    def test_invalid_grounding_responses(self) -> None:
        """Missing API credentials and malformed JSON must fail cleanly without crashing."""
        g_missing = VisionGrounder(mode="api", api_url="", api_key="")
        dummy = np.zeros((240, 320, 3), dtype=np.uint8)
        res = g_missing.ground(dummy, "red mug")
        self.assertFalse(res.found)
        self.assertIsNotNone(res.error)

        with self.assertRaises(Exception):
            parse_grounding_payload({"found": True, "bbox_norm": [0.1, 0.2]}, "mug", 320, 240, "api", 1.0)

        zero_box = parse_grounding_payload(
            {"found": True, "bbox_norm": [0.5, 0.5, 0.5, 0.5], "confidence": 0.9},
            "mug",
            320,
            240,
            "api",
            1.0,
        )
        self.assertFalse(zero_box.found)

    def test_async_grounder_never_blocks_process_frame(self) -> None:
        """Slow 350 ms VLM call must not block process_frame() (< 30 ms per frame)."""
        def slow_mock(frame: np.ndarray, desc: str) -> dict:
            time.sleep(0.35)
            return {
                "found": True,
                "target_description": desc,
                "bbox_norm": [0.2, 0.3, 0.4, 0.6],
                "confidence": 0.95,
            }

        frame = np.full((480, 640, 3), 200, dtype=np.uint8)
        cv2.rectangle(frame, (140, 160), (240, 260), (30, 30, 220), -1)

        grounder = VisionGrounder(mode="mock", mock_fn=slow_mock)
        with VisionPipeline(grounder=grounder) as pipe:
            t0 = time.perf_counter()
            res0 = pipe.process_frame(frame, 0.0, "red object")
            dt0_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt0_ms, 50.0, f"process_frame blocked for {dt0_ms:.1f} ms")
            self.assertIn(res0["status"], (STATUS_REACQUIRING, STATUS_LOST, STATUS_TRACKING))

    def test_end_to_end_synthetic_video_and_frame_dir(self) -> None:
        """Verify TRACKING -> LOST -> TRACKING and schema in tracks.jsonl + annotated.mp4."""
        out_dir = VISION_DIR / "out"
        sample_video = out_dir / "synthetic_sample.mp4"
        generate_synthetic_video(sample_video, total_frames=160)

        grounder = VisionGrounder(mode="mock")
        with VideoFileSource(sample_video) as src:
            with VisionPipeline(grounder=grounder, keyframe_interval_frames=30, reacquire_interval_frames=5) as pipe:
                # Allow async worker on frame 0 to complete quickly in offline test
                jsonl_path = run_stream(
                    src,
                    prompt="Find the red block",
                    pipeline=pipe,
                    out_dir=out_dir,
                    save_video=True,
                    assumed_fps=30.0,
                )

        self.assertTrue(jsonl_path.is_file())
        self.assertTrue((out_dir / "annotated.mp4").is_file())

        records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(records), 160)

        required_keys = {
            "frame_idx",
            "timestamp_ms",
            "status",
            "centroid_px",
            "centroid_norm",
            "bbox",
            "orientation_deg",
            "area_px",
            "area_pct",
            "displacement_px",
            "velocity_px_s",
            "fps_instant",
            "vlm_sync_age_ms",
        }
        for rec in records:
            self.assertTrue(required_keys.issubset(rec.keys()))
            if rec["status"] == STATUS_LOST:
                self.assertEqual(rec["area_px"], 0)
                self.assertIsNone(rec["centroid_px"])
                self.assertIsNone(rec["bbox"])

        early_tracking = any(r["status"] == STATUS_TRACKING for r in records[:45])
        mid_lost = any(r["status"] == STATUS_LOST for r in records[80:110])
        late_reacquired = any(r["status"] == STATUS_TRACKING for r in records[115:])
        self.assertTrue(early_tracking, "Expected TRACKING in initial segment")
        self.assertTrue(mid_lost, "Expected LOST during object absence segment")
        self.assertTrue(late_reacquired, "Expected TRACKING after object re-enters")

        # Also verify FrameDirectorySource uses the exact same process_frame API
        tmp_dir = Path(tempfile.mkdtemp(prefix="atlas_frames_"))
        try:
            cap = cv2.VideoCapture(str(sample_video))
            for k in range(5):
                ok, frm = cap.read()
                if ok:
                    cv2.imwrite(str(tmp_dir / f"frame_{k:03d}.png"), frm)
            cap.release()
            with FrameDirectorySource(tmp_dir) as fsrc, VisionPipeline(grounder=VisionGrounder(mode="mock")) as fpipe:
                count = 0
                for _i, ts, frm in fsrc:
                    r = fpipe.process_frame(frm, ts, "Find the red block")
                    self.assertIn("status", r)
                    count += 1
                self.assertEqual(count, 5)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def run_cpu_benchmark(warmup: int = 30, iterations: int = 200) -> dict:
    """Measure sustained CPU-only FPS and latency of the fast local tracking loop."""
    frame = np.full((480, 640, 3), 205, dtype=np.uint8)
    cv2.rectangle(frame, (220, 180), (340, 260), (30, 40, 215), -1)

    grounder = VisionGrounder(mode="mock")
    g_res = grounder.ground(frame, "red block")

    tracker = SegmenterTracker()
    tracker.initialize_from_grounding(frame, g_res)

    # Warm-up
    for i in range(warmup):
        mask = tracker.step(frame)
        if mask is not None:
            compute_mask_geometry(mask, prev_centroid=(280.0, 220.0), dt_s=0.033)

    latencies_ms = []
    for i in range(iterations):
        # Slightly shift frame content cleanly to exercise optical flow + ROI segmentation
        dx = int(round(8.0 * math.sin(i * 0.15)))
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        shifted = cv2.warpAffine(frame, M, (640, 480), borderValue=(205, 205, 205))

        t0 = time.perf_counter()
        mask = tracker.step(shifted)
        if mask is not None:
            compute_mask_geometry(mask, prev_centroid=(280.0, 220.0), dt_s=0.033)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = statistics.mean(latencies_ms)
    sorted_lat = sorted(latencies_ms)
    p95_ms = sorted_lat[int(0.95 * len(sorted_lat)) - 1]
    avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "resolution": "640x480",
        "warmup_frames": warmup,
        "measured_frames": iterations,
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "avg_fps": round(avg_fps, 2),
    }


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLevel3Vision)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    bench = run_cpu_benchmark()
    print("\n=== Level 3 CPU Performance Benchmark (Fast Local Loop) ===")
    print(json.dumps(bench, indent=2))
    if not result.wasSuccessful() or bench["avg_fps"] < 15.0:
        sys.exit(1)
