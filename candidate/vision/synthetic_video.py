"""
Deterministic synthetic video and ground-truth shape generator for offline
Level 3 verification and benchmarking (no paid API key required).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def create_rotated_shape_mask(
    width: int = 640,
    height: int = 480,
    center: Tuple[float, float] = (320.0, 240.0),
    size: Tuple[float, float] = (120.0, 60.0),
    angle_deg: float = 35.0,
) -> np.ndarray:
    """Create a binary uint8 mask (0/255) of a rotated rectangle with exact geometry."""
    mask = np.zeros((height, width), dtype=np.uint8)
    rect = (center, size, angle_deg)
    box = cv2.boxPoints(rect)
    pts = np.int32(np.round(box))
    cv2.fillPoly(mask, [pts], 255)
    return mask


def _draw_background(width: int, height: int) -> np.ndarray:
    """Create a deterministic cluttered tabletop background with distractors."""
    bg = np.full((height, width, 3), (210, 212, 215), dtype=np.uint8)
    for x in range(0, width, 40):
        cv2.line(bg, (x, 0), (x, height), (195, 198, 202), 1)
    for y in range(0, height, 40):
        cv2.line(bg, (0, y), (width, y), (195, 198, 202), 1)
    # Non-target distractor shapes (gray & blue)
    cv2.rectangle(bg, (40, 340), (130, 420), (160, 110, 70), -1)
    cv2.circle(bg, (540, 110), 34, (130, 130, 135), -1)
    return bg


def generate_synthetic_video(
    out_path: str | Path,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
    total_frames: int = 160,
) -> Path:
    """
    Generate a synthetic 640x480 video with a moving, rotating red target:
      - Frames 0..39:   initial appearance & slow move
      - Frames 40..79:  faster motion + rotation
      - Frames 80..109: target absent (tests TRACKING -> REACQUIRING -> LOST)
      - Frames 110..159: target re-enters at new pose (tests reacquisition)
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out}")

    base_bg = _draw_background(width, height)

    try:
        for i in range(total_frames):
            frame = base_bg.copy()
            visible = True
            if i < 40:
                t = i / 39.0
                cx = 150.0 + 110.0 * t
                cy = 240.0
                angle = 15.0 + 20.0 * t
            elif i < 80:
                t = (i - 40) / 39.0
                cx = 260.0 + 210.0 * t
                cy = 240.0 + 60.0 * t
                angle = 35.0 + 40.0 * t
            elif i < 110:
                visible = False
                cx, cy, angle = 0.0, 0.0, 0.0
            else:
                t = (i - 110) / max(1.0, float(total_frames - 111))
                cx = 200.0 + 150.0 * t
                cy = 170.0 + 50.0 * t
                angle = 110.0 + 35.0 * t

            if visible:
                rect = ((cx, cy), (92.0, 54.0), angle)
                box = np.int32(np.round(cv2.boxPoints(rect)))
                cv2.fillPoly(frame, [box], (35, 40, 215))  # Rich red in BGR
                cv2.polylines(frame, [box], True, (20, 20, 150), 2)
                # Subtle surface detail on object for optical flow features
                cv2.circle(frame, (int(round(cx)), int(round(cy))), 7, (80, 90, 240), -1)

            writer.write(frame)
    finally:
        writer.release()

    return out


if __name__ == "__main__":
    dest = Path(__file__).resolve().parent / "out" / "synthetic_sample.mp4"
    generate_synthetic_video(dest)
    print(f"Generated synthetic video at {dest}")
