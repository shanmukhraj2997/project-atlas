"""
Unified live & offline runner for Project Atlas Level 3.

Exposes the core API:
  process_frame(frame, timestamp, description) -> result

Used identically by:
  - Complete video files: python candidate/vision/runner.py --prompt "..." --video sample.mp4
  - Live webcam:          python candidate/vision/runner.py --prompt "..." --live 0
  - Frame directory:      python candidate/vision/runner.py --prompt "..." --live path/to/frames
  - Programmatic streams: VisionPipeline.process_frame(...) / run_stream(...)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from frame_sources import open_frame_source  # noqa: E402
from grounder import AsyncGrounderWorker, VisionGrounder  # noqa: E402
from segmenter_tracker import (  # noqa: E402
    STATUS_LOST,
    STATUS_REACQUIRING,
    STATUS_TRACKING,
    SegmenterTracker,
    compute_mask_geometry,
)

DEFAULT_OUT_DIR = VISION_DIR / "out"


def draw_overlay(
    frame: np.ndarray, result: Dict[str, Any], mask: Optional[np.ndarray]
) -> np.ndarray:
    """Render semi-transparent mask, contour, bbox, centroid, orientation arrow, badge & FPS."""
    vis = frame.copy()
    status = result["status"]

    badge_colors = {
        STATUS_TRACKING: (40, 190, 60),
        STATUS_REACQUIRING: (0, 180, 255),
        STATUS_LOST: (50, 50, 230),
    }
    color = badge_colors.get(status, (200, 200, 200))

    if mask is not None and result["area_px"] > 0:
        # Semi-transparent binary mask overlay
        overlay = vis.copy()
        overlay[mask > 0] = (0, 220, 120)
        cv2.addWeighted(overlay, 0.35, vis, 0.65, 0.0, vis)

        # Cleaned contour
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 160), 2)

        # Tight axis-aligned bounding box
        if result["bbox"] is not None:
            bx, by, bw, bh = result["bbox"]
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)

        # Centroid crosshair & principal-axis orientation arrow
        if result["centroid_px"] is not None:
            cx, cy = int(round(result["centroid_px"][0])), int(round(result["centroid_px"][1]))
            cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            if result["orientation_deg"] is not None:
                theta = math.radians(result["orientation_deg"])
                arrow_len = 42
                ex = int(round(cx + arrow_len * math.cos(theta)))
                ey = int(round(cy + arrow_len * math.sin(theta)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 80, 255), 2, tipLength=0.25)

    # Status badge & live FPS HUD
    cv2.rectangle(vis, (8, 8), (330, 66), (20, 20, 20), -1)
    cv2.rectangle(vis, (8, 8), (330, 66), color, 2)
    cv2.putText(vis, f"STATUS: {status}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    age = result.get("vlm_sync_age_ms")
    age_str = f"{age:.0f}ms" if age is not None else "none"
    cv2.putText(
        vis,
        f"FPS: {result['fps_instant']:.1f} | Area: {result['area_px']}px | VLM: {age_str}",
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
    )
    return vis


def _bbox_iou(a: Optional[list[int]], b: Optional[list[int]]) -> float:
    if not a or not b:
        return 0.0
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter) / float(union) if union > 0 else 0.0


class VisionPipeline:
    """
    Stateful non-blocking vision pipeline uniting asynchronous VLM grounding
    with high-FPS local binary segmentation & spatial localization.
    """

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        tracker: Optional[SegmenterTracker] = None,
        keyframe_interval_frames: int = 45,
        reacquire_interval_frames: int = 8,
    ) -> None:
        self.grounder = grounder or VisionGrounder(mode="auto")
        self.worker = AsyncGrounderWorker(self.grounder)
        self.tracker = tracker or SegmenterTracker()
        self.keyframe_interval_frames = keyframe_interval_frames
        self.reacquire_interval_frames = reacquire_interval_frames

        self.frame_idx: int = 0
        self.last_vlm_sync_ts_ms: Optional[float] = None
        self.last_valid_centroid: Optional[Tuple[float, float]] = None
        self.last_valid_ts_ms: Optional[float] = None
        self.last_mask: Optional[np.ndarray] = None

    def process_frame(
        self, frame: np.ndarray, timestamp: float, description: str
    ) -> Dict[str, Any]:
        """
        Core unified frame-processing API used by both video files and live streams.
        Never blocks on slow VLM calls.
        """
        t_start = time.perf_counter()
        idx = self.frame_idx
        self.frame_idx += 1

        # 1. Check if async VLM worker finished a grounding result
        polled = self.worker.poll()
        mask: Optional[np.ndarray] = None
        grounded_this_frame = False

        if polled is not None:
            g_res, _submitted_ts, submitted_idx = polled
            self.last_vlm_sync_ts_ms = float(timestamp)
            is_stale_keyframe = (idx - submitted_idx) > 15
            already_tracking = self.tracker.status == STATUS_TRACKING
            if g_res.found:
                # Guard against snapping a healthy live track backward to an old 1.5s VLM frame
                iou_with_cur = _bbox_iou(self.tracker.prev_bbox, g_res.bbox)
                if not (already_tracking and is_stale_keyframe and iou_with_cur < 0.12):
                    init_mask = self.tracker.initialize_from_grounding(frame, g_res)
                    if init_mask is not None:
                        mask = init_mask
                        grounded_this_frame = True
            elif not already_tracking:
                self.tracker.status = STATUS_LOST

        # 2. Fast local propagation if we didn't just re-initialize from VLM
        if not grounded_this_frame:
            if self.tracker.status == STATUS_LOST and idx == 0:
                self.tracker.status = STATUS_REACQUIRING
            else:
                mask = self.tracker.step(frame)

        # 3. Trigger non-blocking async VLM grounding on startup, keyframes, or loss
        should_request_vlm = False
        if idx == 0:
            should_request_vlm = True
        elif self.tracker.status in (STATUS_REACQUIRING, STATUS_LOST):
            if idx % max(1, self.reacquire_interval_frames) == 0:
                should_request_vlm = True
        elif self.keyframe_interval_frames > 0 and idx % self.keyframe_interval_frames == 0:
            should_request_vlm = True

        if should_request_vlm:
            self.worker.submit(frame, float(timestamp), description, idx)

        # 4. Compute exact spatial geometry directly from cleaned binary mask
        if mask is not None and self.tracker.status == STATUS_TRACKING:
            dt_s = (
                (float(timestamp) - self.last_valid_ts_ms) / 1000.0
                if self.last_valid_ts_ms is not None
                else 0.0
            )
            geom = compute_mask_geometry(mask, prev_centroid=self.last_valid_centroid, dt_s=dt_s)
            if geom["centroid_px"] is not None:
                self.last_valid_centroid = (geom["centroid_px"][0], geom["centroid_px"][1])
                self.last_valid_ts_ms = float(timestamp)
            self.last_mask = mask
        else:
            # Never emit a fake mask or stale bbox/centroid when LOST / REACQUIRING
            geom = {
                "area_px": 0,
                "area_pct": 0.0,
                "centroid_px": None,
                "centroid_norm": None,
                "bbox": None,
                "orientation_deg": None,
                "displacement_px": None,
                "velocity_px_s": None,
            }
            self.last_mask = None

        elapsed_s = max(1e-6, time.perf_counter() - t_start)
        fps_instant = round(1.0 / elapsed_s, 2)
        vlm_age_ms = (
            round(float(timestamp) - self.last_vlm_sync_ts_ms, 2)
            if self.last_vlm_sync_ts_ms is not None
            else None
        )

        return {
            "frame_idx": idx,
            "timestamp_ms": round(float(timestamp), 3),
            "status": self.tracker.status,
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "displacement_px": geom["displacement_px"],
            "velocity_px_s": geom["velocity_px_s"],
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_age_ms,
        }

    def close(self) -> None:
        self.worker.close()

    def __enter__(self) -> "VisionPipeline":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


_DEFAULT_PIPELINE: Optional[VisionPipeline] = None


def process_frame(frame: np.ndarray, timestamp: float, description: str) -> Dict[str, Any]:
    """Module-level convenience wrapper around VisionPipeline.process_frame."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = VisionPipeline()
    return _DEFAULT_PIPELINE.process_frame(frame, timestamp, description)


def run_stream(
    frames: Iterable[Tuple[int, float, np.ndarray]],
    prompt: str,
    pipeline: Optional[VisionPipeline] = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    save_video: bool = True,
    show_preview: bool = False,
    assumed_fps: float = 30.0,
    on_result: Optional[Callable[[Dict[str, Any], Optional[np.ndarray]], None]] = None,
) -> Path:
    """
    Process any frame stream (video file, webcam, frame directory, or iterable)
    through `pipeline.process_frame()`, writing `tracks.jsonl` and `annotated.mp4`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "tracks.jsonl"
    video_path = out_dir / "annotated.mp4"

    own_pipeline = pipeline is None
    active_pipeline = pipeline or VisionPipeline()
    writer: Optional[cv2.VideoWriter] = None

    try:
        with jsonl_path.open("w", encoding="utf-8") as f_out:
            for _idx, ts_ms, frame in frames:
                result = active_pipeline.process_frame(frame, ts_ms, prompt)
                f_out.write(json.dumps(result) + "\n")

                if on_result is not None:
                    on_result(result, active_pipeline.last_mask)

                if save_video or show_preview:
                    vis = draw_overlay(frame, result, active_pipeline.last_mask)
                    if save_video:
                        if writer is None:
                            h, w = vis.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_path), fourcc, assumed_fps, (w, h))
                        writer.write(vis)
                    if show_preview:
                        cv2.imshow("Project Atlas — Level 3 Live Vision", vis)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            break
    finally:
        if writer is not None:
            writer.release()
        if show_preview:
            cv2.destroyAllWindows()
        if own_pipeline:
            active_pipeline.close()

    return jsonl_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Atlas Level 3 Vision Runner")
    parser.add_argument("--prompt", required=True, help="Plain-English target description")
    parser.add_argument("--video", default=None, help="Path to input video file")
    parser.add_argument("--live", default=None, help="Webcam index (e.g. 0) or frame directory")
    parser.add_argument("--mode", default="auto", choices=["auto", "api", "mock"], help="Grounder mode")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames for live camera")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV preview window")
    parser.add_argument("--no-video", action="store_true", help="Skip writing annotated.mp4")
    args = parser.parse_args()

    grounder = VisionGrounder(mode=args.mode)
    with open_frame_source(video=args.video, live=args.live, max_frames=args.max_frames) as src:
        assumed_fps = getattr(src, "fps", 30.0) or 30.0
        with VisionPipeline(grounder=grounder) as pipe:
            jsonl_path = run_stream(
                src,
                prompt=args.prompt,
                pipeline=pipe,
                out_dir=Path(args.out_dir),
                save_video=not args.no_video,
                show_preview=args.show,
                assumed_fps=assumed_fps,
            )
    print(f"[runner] Completed. Outputs saved to {Path(args.out_dir)} (tracks: {jsonl_path})")


if __name__ == "__main__":
    main()
