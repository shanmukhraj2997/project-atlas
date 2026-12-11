"""
Pluggable asynchronous plain-English VLM/LLM grounder for Project Atlas Level 3.

Supports:
  1. Real API mode via environment variables:
       VISION_API_URL   (OpenAI-compatible /chat/completions or Gemini :generateContent)
       VISION_API_KEY   (API key)
       VISION_MODEL     (model name, e.g. gpt-4o-mini or gemini-2.5-flash)
  2. Offline / mock mode (zero paid API keys required for testing & benchmarking).
  3. Non-blocking background worker thread so slow VLM calls never stall the
     high-FPS local segmentation & tracking loop.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


def load_dotenv_if_present(search_paths: Optional[List[Path]] = None) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    if search_paths is None:
        here = Path(__file__).resolve().parent
        search_paths = [here / ".env", here.parents[1] / ".env"]

    for env_path in search_paths:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


@dataclass
class GroundingResult:
    """Structured output returned by VisionGrounder."""

    found: bool
    target_description: str
    bbox: Optional[List[int]] = None  # [x, y, w, h] in pixels
    positive_points: List[List[int]] = field(default_factory=list)
    negative_points: List[List[int]] = field(default_factory=list)
    confidence: float = 0.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    source: str = "mock"
    latency_ms: float = 0.0
    error: Optional[str] = None


class GrounderError(RuntimeError):
    """Raised or recorded when grounding credentials or responses are invalid."""


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from raw model text, stripping optional markdown fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Grounding JSON payload is not an object.")
    return data


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def parse_grounding_payload(
    payload: Dict[str, Any],
    description: str,
    width: int,
    height: int,
    source: str,
    latency_ms: float,
) -> GroundingResult:
    """Validate and convert normalized VLM grounding JSON into pixel coordinates."""
    found = bool(payload.get("found", False))
    target_desc = str(payload.get("target_description") or description)
    confidence = float(_clamp(float(payload.get("confidence", 0.0)), 0.0, 1.0))
    attributes = payload.get("attributes") if isinstance(payload.get("attributes"), dict) else {}

    if not found:
        return GroundingResult(
            found=False,
            target_description=target_desc,
            confidence=confidence,
            attributes=attributes,
            source=source,
            latency_ms=latency_ms,
        )

    raw_box = payload.get("bbox_norm") or payload.get("bbox")
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise GrounderError(f"Malformed bbox in grounding response: {raw_box!r}")

    nums = [float(v) for v in raw_box]
    # Support normalized [x1, y1, x2, y2] in [0, 1]
    if max(nums) <= 1.05 and min(nums) >= -0.05:
        x1 = int(round(_clamp(nums[0], 0.0, 1.0) * width))
        y1 = int(round(_clamp(nums[1], 0.0, 1.0) * height))
        x2 = int(round(_clamp(nums[2], 0.0, 1.0) * width))
        y2 = int(round(_clamp(nums[3], 0.0, 1.0) * height))
        bw, bh = x2 - x1, y2 - y1
    else:
        # Fallback if model returned pixel [x, y, w, h]
        x1 = int(round(_clamp(nums[0], 0.0, float(width - 1))))
        y1 = int(round(_clamp(nums[1], 0.0, float(height - 1))))
        bw = int(round(_clamp(nums[2], 0.0, float(width - x1))))
        bh = int(round(_clamp(nums[3], 0.0, float(height - y1))))

    if bw <= 2 or bh <= 2:
        return GroundingResult(
            found=False,
            target_description=target_desc,
            confidence=0.0,
            attributes=attributes,
            source=source,
            latency_ms=latency_ms,
            error="Grounding bounding box has zero/negligible area.",
        )

    def _convert_points(key: str) -> List[List[int]]:
        pts_out: List[List[int]] = []
        raw_pts = payload.get(key, [])
        if not isinstance(raw_pts, list):
            return pts_out
        for pt in raw_pts:
            if isinstance(pt, (list, tuple)) and len(pt) == 2:
                px_f, py_f = float(pt[0]), float(pt[1])
                if px_f <= 1.05 and py_f <= 1.05:
                    px = int(round(_clamp(px_f, 0.0, 1.0) * (width - 1)))
                    py = int(round(_clamp(py_f, 0.0, 1.0) * (height - 1)))
                else:
                    px = int(round(_clamp(px_f, 0.0, float(width - 1))))
                    py = int(round(_clamp(py_f, 0.0, float(height - 1))))
                pts_out.append([px, py])
        return pts_out

    return GroundingResult(
        found=True,
        target_description=target_desc,
        bbox=[x1, y1, bw, bh],
        positive_points=_convert_points("positive_points_norm"),
        negative_points=_convert_points("negative_points_norm"),
        confidence=confidence,
        attributes=attributes,
        source=source,
        latency_ms=latency_ms,
    )


class VisionGrounder:
    """
    Plain-English semantic grounder supporting OpenAI-compatible & Gemini REST APIs
    plus deterministic offline/mock mode.
    """

    def __init__(
        self,
        mode: str = "auto",
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 12.0,
        mock_fn: Optional[Callable[[np.ndarray, str], Dict[str, Any]]] = None,
    ) -> None:
        load_dotenv_if_present()
        self.api_url = (
            api_url if api_url is not None else (os.environ.get("VISION_API_URL") or "")
        ).strip()
        self.api_key = (
            api_key if api_key is not None else (os.environ.get("VISION_API_KEY") or "")
        ).strip()
        self.model = (
            model if model is not None else (os.environ.get("VISION_MODEL") or "gpt-4o-mini")
        ).strip()
        self.timeout_s = timeout_s
        self.mock_fn = mock_fn

        if mode == "auto":
            self.mode = "api" if (self.api_key and self.api_url) else "mock"
        elif mode in ("api", "mock"):
            self.mode = mode
        else:
            raise ValueError(f"Unsupported grounder mode: {mode!r}")

    @staticmethod
    def build_prompt(description: str, width: int, height: int) -> str:
        return (
            f"Locate the object matching this description in the {width}x{height} image:\n"
            f'"{description}"\n\n'
            "Return ONLY a valid JSON object with these exact keys:\n"
            "{\n"
            '  "found": true or false,\n'
            '  "target_description": "concise description",\n'
            '  "bbox_norm": [x_min, y_min, x_max, y_max],\n'
            '  "positive_points_norm": [[x, y], ...],\n'
            '  "negative_points_norm": [[x, y], ...],\n'
            '  "confidence": 0.0 to 1.0,\n'
            '  "attributes": {"color": "...", "shape": "..."}\n'
            "}\n"
            "Guidelines:\n"
            "- bbox_norm must be as TIGHT as possible around only the target object (avoid hands/desk).\n"
            "- positive_points_norm: 1 to 3 points strictly ON the target object.\n"
            "- negative_points_norm: 1 to 2 points just outside the object on background/hand.\n"
            "- All coordinates must be normalized floats in [0.0, 1.0].\n"
            "- If the object is absent, set \"found\": false and \"bbox_norm\": [0, 0, 0, 0]."
        )

    def ground(self, frame: np.ndarray, description: str) -> GroundingResult:
        """Synchronously ground `description` in `frame` (call via AsyncGrounderWorker)."""
        t0 = time.perf_counter()
        height, width = frame.shape[:2]

        if self.mode == "mock":
            return self._ground_mock(frame, description, width, height, t0)

        if not self.api_key or not self.api_url:
            return GroundingResult(
                found=False,
                target_description=description,
                source="api",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error="Missing VISION_API_URL or VISION_API_KEY for real API mode.",
            )

        try:
            payload = self._call_vlm_api(frame, description, width, height)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return parse_grounding_payload(
                payload, description, width, height, source="api", latency_ms=latency_ms
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                target_description=description,
                source="api",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"Grounding API error: {exc}",
            )

    def _ground_mock(
        self,
        frame: np.ndarray,
        description: str,
        width: int,
        height: int,
        t0: float,
    ) -> GroundingResult:
        try:
            if self.mock_fn is not None:
                payload = self.mock_fn(frame, description)
            else:
                payload = self._heuristic_offline_ground(frame, description)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return parse_grounding_payload(
                payload, description, width, height, source="mock", latency_ms=latency_ms
            )
        except Exception as exc:
            return GroundingResult(
                found=False,
                target_description=description,
                source="mock",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"Mock grounding error: {exc}",
            )

    @staticmethod
    def _heuristic_offline_ground(frame: np.ndarray, description: str) -> Dict[str, Any]:
        """
        Lightweight color/salient-object offline detector used only when no
        mock_fn or API key is supplied.
        """
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        desc = description.lower()

        if "red" in desc:
            m1 = cv2.inRange(hsv, np.array([0, 90, 70]), np.array([12, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([168, 90, 70]), np.array([180, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        elif "blue" in desc:
            # Cover light sky blue through dark navy blue
            mask = cv2.inRange(hsv, np.array([88, 40, 30]), np.array([138, 255, 255]))
        elif "green" in desc:
            mask = cv2.inRange(hsv, np.array([38, 70, 60]), np.array([85, 255, 255]))
        elif "yellow" in desc or "orange" in desc:
            mask = cv2.inRange(hsv, np.array([12, 90, 70]), np.array([36, 255, 255]))
        else:
            # Saliency fallback via high saturation or contrast against median background
            sat = hsv[:, :, 1]
            mask = cv2.inRange(sat, 85, 255)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        best_idx = -1
        best_score = -1.0
        min_area = max(60, int(0.001 * h * w))
        pen_words = ("pen", "pencil", "marker", "stylus")
        wants_pen = any(word in desc for word in pen_words)
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue

            # The mock grounder has no semantic model, but it can make a useful
            # distinction for common tool prompts: pens/pencils are long, thin
            # components.  Selecting by area alone used to favour a blue book,
            # screen, or shirt over the actual blue pen.
            component = np.where(labels == i, 255, 0).astype(np.uint8)
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
            side_a, side_b = rect[1]
            short_side = max(1.0, min(side_a, side_b))
            aspect = max(side_a, side_b) / short_side
            extent = area / max(1.0, side_a * side_b)

            if wants_pen:
                # Reject broad/square blue objects instead of confidently
                # tracking everything blue.  Keep a modest area term so tiny
                # blue specks cannot win merely by being thin.
                if aspect < 2.2:
                    continue
                score = (aspect * aspect) * math.sqrt(float(area)) * (0.5 + 0.5 * extent)
            else:
                score = float(area)

            # Simple position phrases are deterministic and work without an API.
            cx = float(centroids[i][0])
            if "left" in desc:
                score *= 1.0 + 0.75 * (1.0 - cx / max(1.0, w))
            elif "right" in desc:
                score *= 1.0 + 0.75 * (cx / max(1.0, w))

            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx < 0:
            return {"found": False, "target_description": description, "confidence": 0.0}

        x = int(stats[best_idx, cv2.CC_STAT_LEFT])
        y = int(stats[best_idx, cv2.CC_STAT_TOP])
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[best_idx][0]), float(centroids[best_idx][1])

        return {
            "found": True,
            "target_description": description,
            "bbox_norm": [x / w, y / h, (x + bw) / w, (y + bh) / h],
            "positive_points_norm": [[cx / w, cy / h]],
            "negative_points_norm": [],
            "confidence": 0.82 if wants_pen else 0.9,
            "attributes": {
                "mode": "offline-heuristic",
                "shape_hint": "elongated" if wants_pen else "largest-color-component",
            },
        }

    def _call_vlm_api(
        self, frame: np.ndarray, description: str, width: int, height: int
    ) -> Dict[str, Any]:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise GrounderError("Failed to encode frame to JPEG.")
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt = self.build_prompt(description, width, height)

        is_gemini = "generativelanguage.googleapis.com" in self.api_url or ":generateContent" in self.api_url
        if is_gemini:
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={urllib.parse.quote(self.api_key)}"
            body = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inlineData": {"mimeType": "image/jpeg", "data": b64_img}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.1},
            }
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "ProjectAtlas-Vision/1.0",
            }
        else:
            url = self.api_url.rstrip("/")
            if not url.endswith("/chat/completions"):
                url = f"{url}/chat/completions"
            body = {
                "model": self.model,
                "temperature": 0.1,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    }
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "ProjectAtlas-Vision/1.0",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")[:300]
            raise GrounderError(f"HTTP {err.code}: {detail}") from err
        except urllib.error.URLError as err:
            raise GrounderError(f"Network error: {err.reason}") from err

        if is_gemini:
            text = raw_resp["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = raw_resp["choices"][0]["message"]["content"]
        return _extract_json_object(text)


class AsyncGrounderWorker:
    """
    Background worker thread for non-blocking VLM grounding.
    Keeps at most one pending request (latest-frame-wins) so the per-frame
    tracking loop is never stalled by slow VLM responses.
    """

    def __init__(self, grounder: VisionGrounder) -> None:
        self.grounder = grounder
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending: Optional[Tuple[np.ndarray, float, str, int]] = None
        self._in_flight = False
        self._latest_result: Optional[Tuple[GroundingResult, float, int]] = None
        self._thread = threading.Thread(target=self._run, name="AsyncGrounder", daemon=True)
        self._thread.start()

    def submit(self, frame: np.ndarray, timestamp_ms: float, description: str, frame_idx: int) -> bool:
        """Queue a grounding request without blocking. Returns False if worker is busy."""
        with self._lock:
            if self._in_flight:
                return False
            self._pending = (frame.copy(), float(timestamp_ms), description, int(frame_idx))
            self._in_flight = True
            self._event.set()
            return True

    def poll(self) -> Optional[Tuple[GroundingResult, float, int]]:
        """Non-blocking check for a newly completed grounding result."""
        with self._lock:
            res = self._latest_result
            self._latest_result = None
            return res

    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop:
            self._event.wait(timeout=0.1)
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                job = self._pending
                self._pending = None
            if job is None:
                continue
            frame, ts_ms, desc, f_idx = job
            result = self.grounder.ground(frame, desc)
            with self._lock:
                self._latest_result = (result, ts_ms, f_idx)
                self._in_flight = False
