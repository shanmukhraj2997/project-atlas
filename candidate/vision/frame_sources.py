"""
Unified frame sources for Project Atlas Level 3.

Supports:
  - Complete video files (--video sample.mp4)
  - Live webcam indices (--live 0)
  - Live/sequential frame directories (--live path/to/frames)
  - Programmatic iterables / callbacks
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class BaseFrameSource:
    """Base interface yielding (frame_idx, timestamp_ms, bgr_frame)."""

    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "BaseFrameSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class VideoFileSource(BaseFrameSource):
    """Reads all frames from a video file using OpenCV VideoCapture."""

    def __init__(self, video_path: str | Path) -> None:
        self.path = Path(video_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            ts_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            if ts_ms <= 0 and idx > 0:
                ts_ms = (idx / self.fps) * 1000.0
            yield idx, float(ts_ms), frame
            idx += 1

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class WebcamSource(BaseFrameSource):
    """Streams live frames from a camera index (e.g. 0)."""

    def __init__(self, camera_index: int = 0, max_frames: Optional[int] = None) -> None:
        self.cap = cv2.VideoCapture(int(camera_index))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open webcam index {camera_index}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Flush initial dark/stale frames while camera auto-exposure settles
        for _ in range(4):
            self.cap.read()
        self.max_frames = max_frames
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        t0 = time.perf_counter()
        idx = 0
        while self.max_frames is None or idx < self.max_frames:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                break
            ts_ms = (time.perf_counter() - t0) * 1000.0
            yield idx, float(ts_ms), frame
            idx += 1

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class FrameDirectorySource(BaseFrameSource):
    """Streams sorted image files from a directory as sequential frames."""

    def __init__(self, dir_path: str | Path, assumed_fps: float = 30.0) -> None:
        self.dir_path = Path(dir_path)
        if not self.dir_path.is_dir():
            raise FileNotFoundError(f"Frame directory not found: {self.dir_path}")
        self.files = sorted(
            p for p in self.dir_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.files:
            raise RuntimeError(f"No image frames found in {self.dir_path}")
        self.fps = assumed_fps
        first = cv2.imread(str(self.files[0]))
        if first is None:
            raise RuntimeError(f"Failed to read first frame: {self.files[0]}")
        self.height, self.width = first.shape[:2]

    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        for idx, img_path in enumerate(self.files):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            ts_ms = (idx / self.fps) * 1000.0
            yield idx, float(ts_ms), frame


def open_frame_source(
    video: Optional[str] = None,
    live: Optional[str] = None,
    max_frames: Optional[int] = None,
) -> BaseFrameSource:
    """Factory creating the appropriate frame source from CLI arguments."""
    if video:
        return VideoFileSource(video)
    if live is not None:
        if live.isdigit():
            return WebcamSource(int(live), max_frames=max_frames)
        return FrameDirectorySource(live)
    raise ValueError("Provide either --video <path> or --live <camera_index|frame_dir>.")
