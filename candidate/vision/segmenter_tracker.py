"""
High-FPS binary segmentation, local tracking, morphological mask cleaning,
and spatial geometry extraction for Project Atlas Level 3.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from grounder import GroundingResult

STATUS_TRACKING = "TRACKING"
STATUS_REACQUIRING = "REACQUIRING"
STATUS_LOST = "LOST"

_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

_COLOR_RANGES = {
    "blue": [(np.array([88, 40, 25]), np.array([140, 255, 255]))],
    "green": [(np.array([38, 55, 35]), np.array([88, 255, 255]))],
    "yellow": [(np.array([18, 65, 65]), np.array([38, 255, 255]))],
    "orange": [(np.array([8, 85, 65]), np.array([25, 255, 255]))],
    "red": [
        (np.array([0, 70, 55]), np.array([14, 255, 255])),
        (np.array([165, 70, 55]), np.array([180, 255, 255])),
    ],
}


def clean_binary_mask(
    raw_mask: np.ndarray,
    pred_center: Optional[Tuple[float, float]] = None,
    max_jump_px: Optional[float] = None,
    min_area_px: int = 60,
    prior_mask: Optional[np.ndarray] = None,
    expected_aspect: Optional[float] = None,
) -> np.ndarray:
    """
    Apply morphology and choose the component that best matches target location,
    prior overlap, and (when known) its initialized shape.
    """
    if raw_mask is None or raw_mask.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    binary = (raw_mask > 0).astype(np.uint8) * 255
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _KERNEL_OPEN)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _KERNEL_CLOSE)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(closed)

    best_idx = -1
    best_score = -1.0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        if pred_center is not None:
            dist = math.hypot(cx - pred_center[0], cy - pred_center[1])
            if max_jump_px is not None and dist > max_jump_px:
                continue
            score = area / (1.0 + 0.02 * dist)
        else:
            score = float(area)

        component = (labels == idx).astype(np.uint8)
        if prior_mask is not None and prior_mask.shape == closed.shape:
            overlap = int(np.count_nonzero((component > 0) & (prior_mask > 0)))
            union = area + int(cv2.countNonZero(prior_mask)) - overlap
            # Strongly prefer the object continuous with last frame.  A nearby
            # same-colour item has little/no overlap and cannot steal the track.
            score *= 1.0 + 5.0 * (overlap / max(1, union))
        if expected_aspect is not None and expected_aspect > 1.05:
            component_u8 = component * 255
            contours, _ = cv2.findContours(component_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                side_a, side_b = cv2.minAreaRect(max(contours, key=cv2.contourArea))[1]
                measured_aspect = max(side_a, side_b) / max(1.0, min(side_a, side_b))
                # Keep a pen-like target pen-like, but permit ordinary perspective
                # and segmentation variation rather than imposing a hard cutoff.
                shape_ratio = min(measured_aspect, expected_aspect) / max(measured_aspect, expected_aspect)
                score *= 0.20 + 0.80 * shape_ratio
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        return np.zeros_like(closed)

    out = np.zeros_like(closed)
    out[labels == best_idx] = 255
    return out


def compute_mask_geometry(
    mask: np.ndarray,
    prev_centroid: Optional[Tuple[float, float]] = None,
    dt_s: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute exact spatial geometry strictly from the cleaned binary mask.
    Principal-axis orientation uses a documented [0, 180) degree convention.
    """
    h, w = mask.shape[:2]
    area_px = int(cv2.countNonZero(mask))
    if area_px <= 0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "displacement_px": None,
            "velocity_px_s": None,
        }

    m = cv2.moments(mask, binaryImage=True)
    m00 = m["m00"]
    if m00 <= 1e-6:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "displacement_px": None,
            "velocity_px_s": None,
        }

    cx = float(m["m10"] / m00)
    cy = float(m["m01"] / m00)
    bx, by, bw, bh = cv2.boundingRect(mask)

    mu20 = float(m["mu20"])
    mu02 = float(m["mu02"])
    mu11 = float(m["mu11"])
    if abs(mu20 - mu02) < 1e-9 and abs(mu11) < 1e-9:
        angle_deg = 0.0
    else:
        angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        angle_deg = math.degrees(angle_rad) % 180.0

    displacement_px: Optional[float] = None
    velocity_px_s: Optional[List[float]] = None
    if prev_centroid is not None:
        dx = cx - prev_centroid[0]
        dy = cy - prev_centroid[1]
        displacement_px = round(math.hypot(dx, dy), 3)
        if dt_s > 1e-6:
            velocity_px_s = [round(dx / dt_s, 2), round(dy / dt_s, 2)]
        else:
            velocity_px_s = [0.0, 0.0]

    return {
        "area_px": area_px,
        "area_pct": round(100.0 * area_px / float(h * w), 4),
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / float(w), 6), round(cy / float(h), 6)],
        "bbox": [int(bx), int(by), int(bw), int(bh)],
        "orientation_deg": round(angle_deg, 2),
        "displacement_px": displacement_px,
        "velocity_px_s": velocity_px_s,
    }


class SegmenterTracker:
    """
    Fast local binary segmenter and tracker:
      - Initializes/re-acquires pixel mask via downscaled-ROI GrabCut from VLM bbox.
      - Propagates across frames via sparse LK optical flow + HSV backprojection +
        Lab foreground/background contrast + morphological CC cleaning.
      - Enforces temporal jump/area gates and explicit TRACKING / REACQUIRING / LOST states.
    """

    def __init__(
        self,
        min_area_px: int = 60,
        max_occlusion_frames: int = 4,
        grabcut_iters: int = 3,
    ) -> None:
        self.min_area_px = min_area_px
        self.max_occlusion_frames = max_occlusion_frames
        self.grabcut_iters = grabcut_iters

        self.status: str = STATUS_LOST
        self.loss_streak: int = 0
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_pts: Optional[np.ndarray] = None
        self.prev_mask: Optional[np.ndarray] = None
        self.prev_bbox: Optional[List[int]] = None
        self.prev_centroid: Optional[Tuple[float, float]] = None
        self.smoothed_area: Optional[float] = None

        # Learned target appearance
        self.target_hist: Optional[np.ndarray] = None
        self.fg_lab_mean: Optional[np.ndarray] = None
        self.bg_lab_mean: Optional[np.ndarray] = None
        self.target_aspect: Optional[float] = None
        self.target_color: Optional[str] = None

    @staticmethod
    def _color_from_grounding(grounding: GroundingResult) -> Optional[str]:
        """Infer an explicit color constraint from a prompt/VLM attributes."""
        declared = str(grounding.attributes.get("color", "")).lower()
        text = f"{grounding.target_description} {declared}".lower()
        return next((name for name in _COLOR_RANGES if name in text), None)

    def _matches_target_color(self, hsv: np.ndarray) -> np.ndarray:
        if self.target_color is None:
            return np.full(hsv.shape[:2], 255, dtype=np.uint8)
        masks = [cv2.inRange(hsv, low, high) for low, high in _COLOR_RANGES[self.target_color]]
        return masks[0] if len(masks) == 1 else cv2.bitwise_or(masks[0], masks[1])

    def initialize_from_grounding(
        self, frame: np.ndarray, grounding: GroundingResult
    ) -> Optional[np.ndarray]:
        """
        Convert a VLM bounding box proposal into a genuine pixel-level binary mask
        using GrabCut on a padded, bounded-resolution ROI.
        """
        if not grounding.found or grounding.bbox is None:
            return None

        self.target_color = self._color_from_grounding(grounding)

        h, w = frame.shape[:2]
        gx, gy, gw, gh = grounding.bbox
        pad_x = max(16, int(0.35 * gw))
        pad_y = max(16, int(0.35 * gh))
        rx1 = max(0, gx - pad_x)
        ry1 = max(0, gy - pad_y)
        rx2 = min(w, gx + gw + pad_x)
        ry2 = min(h, gy + gh + pad_y)

        roi = frame[ry1:ry2, rx1:rx2]
        rh, rw = roi.shape[:2]
        if rw < 12 or rh < 12:
            return None

        # Downscale ROI for fast CPU GrabCut (<= 260 px on longest side to preserve thin objects)
        scale = min(1.0, 260.0 / float(max(rw, rh)))
        if scale < 1.0:
            sw = max(12, int(round(rw * scale)))
            sh = max(12, int(round(rh * scale)))
            roi_small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = rw, rh
            roi_small = roi

        rect_x = max(1, int(round((gx - rx1) * scale)))
        rect_y = max(1, int(round((gy - ry1) * scale)))
        rect_w = max(4, min(sw - rect_x - 1, int(round(gw * scale))))
        rect_h = max(4, min(sh - rect_y - 1, int(round(gh * scale))))
        if rect_w < 4 or rect_h < 4:
            return None

        gc_mask = np.zeros((sh, sw), dtype=np.uint8)
        bg_model = np.zeros((1, 65), dtype=np.float64)
        fg_model = np.zeros((1, 65), dtype=np.float64)

        has_seed_pts = bool(grounding.positive_points or grounding.negative_points)
        try:
            if has_seed_pts:
                gc_mask[:, :] = cv2.GC_BGD
                gc_mask[rect_y : rect_y + rect_h, rect_x : rect_x + rect_w] = cv2.GC_PR_FGD
                rad = max(2, int(round(4 * scale)))
                for px, py in grounding.positive_points:
                    sx = max(0, min(sw - 1, int(round((px - rx1) * scale))))
                    sy = max(0, min(sh - 1, int(round((py - ry1) * scale))))
                    cv2.circle(gc_mask, (sx, sy), rad, int(cv2.GC_FGD), -1)
                for px, py in grounding.negative_points:
                    sx = max(0, min(sw - 1, int(round((px - rx1) * scale))))
                    sy = max(0, min(sh - 1, int(round((py - ry1) * scale))))
                    cv2.circle(gc_mask, (sx, sy), rad, int(cv2.GC_BGD), -1)
                cv2.grabCut(
                    roi_small, gc_mask, (0, 0, 1, 1), bg_model, fg_model, self.grabcut_iters, cv2.GC_INIT_WITH_MASK
                )
            else:
                cv2.grabCut(
                    roi_small,
                    gc_mask,
                    (rect_x, rect_y, rect_w, rect_h),
                    bg_model,
                    fg_model,
                    self.grabcut_iters,
                    cv2.GC_INIT_WITH_RECT,
                )
            fg_small = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
        except cv2.error:
            fg_small = np.zeros((sh, sw), dtype=np.uint8)
            fg_small[rect_y : rect_y + rect_h, rect_x : rect_x + rect_w] = 255

        if scale < 1.0:
            fg_roi = cv2.resize(fg_small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        else:
            fg_roi = fg_small

        full_raw = np.zeros((h, w), dtype=np.uint8)
        full_raw[ry1:ry2, rx1:rx2] = fg_roi

        pred_c = (gx + 0.5 * gw, gy + 0.5 * gh)
        cleaned = clean_binary_mask(
            full_raw,
            pred_center=pred_c,
            max_jump_px=0.45 * math.hypot(w, h),
            min_area_px=max(self.min_area_px, int(0.0005 * h * w)),
        )
        area = int(cv2.countNonZero(cleaned))
        if area < self.min_area_px:
            return None

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            side_a, side_b = cv2.minAreaRect(max(contours, key=cv2.contourArea))[1]
            self.target_aspect = max(side_a, side_b) / max(1.0, min(side_a, side_b))

        self._update_appearance_model(frame, cleaned, (rx1, ry1, rx2, ry2))
        self._commit_valid_mask(frame, cleaned)
        return cleaned

    def _update_appearance_model(
        self,
        frame: np.ndarray,
        mask: np.ndarray,
        roi_bounds: Tuple[int, int, int, int],
        ema_alpha: float = 1.0,
    ) -> None:
        rx1, ry1, rx2, ry2 = roi_bounds
        roi_bgr = frame[ry1:ry2, rx1:rx2]
        roi_mask = mask[ry1:ry2, rx1:rx2]

        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([roi_hsv], [0, 1], roi_mask, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        if self.target_hist is None or ema_alpha >= 0.99:
            self.target_hist = hist
        else:
            self.target_hist = cv2.addWeighted(self.target_hist, 1.0 - ema_alpha, hist, ema_alpha, 0.0)

        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        fg_pixels = roi_lab[roi_mask > 0]
        bg_pixels = roi_lab[roi_mask == 0]
        if len(fg_pixels) > 0:
            fg_new = np.mean(fg_pixels, axis=0)
            self.fg_lab_mean = (
                fg_new if self.fg_lab_mean is None or ema_alpha >= 0.99
                else (1.0 - ema_alpha) * self.fg_lab_mean + ema_alpha * fg_new
            )
        if len(bg_pixels) > 0:
            bg_new = np.mean(bg_pixels, axis=0)
            self.bg_lab_mean = (
                bg_new if self.bg_lab_mean is None or ema_alpha >= 0.99
                else (1.0 - ema_alpha) * self.bg_lab_mean + ema_alpha * bg_new
            )

    def _commit_valid_mask(self, frame: np.ndarray, mask: np.ndarray) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bx, by, bw, bh = cv2.boundingRect(mask)
        m = cv2.moments(mask, binaryImage=True)
        cx = float(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
        area = float(m["m00"])

        self.prev_gray = gray
        self.prev_mask = mask
        self.prev_bbox = [int(bx), int(by), int(bw), int(bh)]
        self.prev_centroid = (cx, cy)
        self.smoothed_area = area if self.smoothed_area is None else (0.7 * self.smoothed_area + 0.3 * area)
        self.prev_pts = cv2.goodFeaturesToTrack(
            gray, maxCorners=30, qualityLevel=0.05, minDistance=5, mask=mask
        )
        self.status = STATUS_TRACKING
        self.loss_streak = 0

    def _estimate_motion(
        self, gray: np.ndarray, width: int, height: int
    ) -> Tuple[np.ndarray, float, float]:
        """Return a conservative target-local affine transform and its translation.

        A median translation is sufficient for a fixed camera, but it causes the
        mask prior to lag when a hand rotates or changes the apparent scale of an
        object.  Estimate a partial affine transform from target-only LK points,
        rejecting implausible fits before they can pull the track to a distractor.
        """
        affine = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        if self.prev_gray is None or self.prev_pts is None or len(self.prev_pts) < 3:
            return affine, 0.0, 0.0

        next_pts, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_pts, None, winSize=(15, 15), maxLevel=2
        )
        if next_pts is None or st is None:
            return affine, 0.0, 0.0

        good_new = next_pts[st.flatten() == 1].reshape(-1, 2)
        good_old = self.prev_pts[st.flatten() == 1].reshape(-1, 2)
        if len(good_new) < 3:
            return affine, 0.0, 0.0

        deltas = good_new - good_old
        dx, dy = float(np.median(deltas[:, 0])), float(np.median(deltas[:, 1]))
        if len(good_new) >= 4:
            candidate, inliers = cv2.estimateAffinePartial2D(
                good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=3.0,
                maxIters=500, confidence=0.98, refineIters=5,
            )
            if candidate is not None and inliers is not None and int(inliers.sum()) >= 3:
                a, b = float(candidate[0, 0]), float(candidate[0, 1])
                scale = math.hypot(a, b)
                rotation_deg = abs(math.degrees(math.atan2(b, a)))
                trans = math.hypot(float(candidate[0, 2]), float(candidate[1, 2]))
                # Per-frame limits protect against LK points leaking to background.
                if 0.80 <= scale <= 1.25 and rotation_deg <= 25.0 and trans <= 0.30 * math.hypot(width, height):
                    affine = candidate.astype(np.float32)
                    dx, dy = float(affine[0, 2]), float(affine[1, 2])
                    return affine, dx, dy

        affine[0, 2], affine[1, 2] = dx, dy
        return affine, dx, dy

    def step(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Propagate and segment the target on the next frame without blocking.
        Returns a cleaned binary mask when TRACKING, or None when REACQUIRING / LOST.
        """
        h, w = frame.shape[:2]
        min_area = max(self.min_area_px, int(0.0005 * h * w))
        max_jump = 0.25 * math.hypot(w, h)

        if (
            self.prev_mask is None
            or self.prev_bbox is None
            or self.target_hist is None
            or self.prev_centroid is None
        ):
            self.status = STATUS_LOST
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 1. Sparse LK + RANSAC affine prediction.  The warped mask supplies a
        # strong shape/location prior while still allowing new boundary pixels.
        motion, dx, dy = self._estimate_motion(gray, w, h)
        warped_prev = cv2.warpAffine(self.prev_mask, motion, (w, h), flags=cv2.INTER_NEAREST)
        warped_geom = compute_mask_geometry(warped_prev)
        if warped_geom["bbox"] is None or warped_geom["centroid_px"] is None:
            self._handle_miss()
            return None
        pred_x, pred_y, bw, bh = warped_geom["bbox"]
        pred_cx, pred_cy = warped_geom["centroid_px"]

        pad = max(28, int(0.6 * max(bw, bh)))
        rx1 = max(0, pred_x - pad)
        ry1 = max(0, pred_y - pad)
        rx2 = min(w, pred_x + bw + pad)
        ry2 = min(h, pred_y + bh + pad)
        if rx2 - rx1 < 8 or ry2 - ry1 < 8:
            self._handle_miss()
            return None

        # 2. Fast local pixel-level segmentation inside search ROI
        roi_bgr = frame[ry1:ry2, rx1:rx2]
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([roi_hsv], [0, 1], self.target_hist, [0, 180, 0, 256], 1.0)
        score = backproj.astype(np.float32)

        if self.fg_lab_mean is not None and self.bg_lab_mean is not None:
            roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            # Emphasize chroma (a, b) over luminance (L) for webcam shadow/exposure invariance
            lab_weights = np.array([0.45, 1.35, 1.35], dtype=np.float32)
            d_fg = np.linalg.norm((roi_lab - self.fg_lab_mean) * lab_weights, axis=2)
            d_bg = np.linalg.norm((roi_lab - self.bg_lab_mean) * lab_weights, axis=2)
            lab_prob = np.clip((d_bg - d_fg) * 6.0 + 128.0, 0.0, 255.0)
            score = 0.50 * score + 0.50 * lab_prob

        # Soft spatial gate from the affine-warped mask.  The inner prior gets a
        # small boost; pixels just outside it are still considered for natural
        # expansion caused by perspective changes or imperfect VLM boxes.
        roi_prior = warped_prev[ry1:ry2, rx1:rx2]
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        roi_zone = cv2.dilate(roi_prior, dil_k)
        score = np.where(roi_prior > 0, score + 22.0, np.where(roi_zone > 0, score + 8.0, score * 0.58))

        # A prompt such as "blue pen" must never become a skin/face track just
        # because its Lab contrast or old spatial prior is favourable.  This is
        # intentionally a hard gate; if blue pixels disappear we report LOST.
        color_ok = self._matches_target_color(roi_hsv)
        roi_bin = ((score >= 120.0) & (color_ok > 0)).astype(np.uint8) * 255
        full_raw = np.zeros((h, w), dtype=np.uint8)
        full_raw[ry1:ry2, rx1:rx2] = roi_bin

        cleaned = clean_binary_mask(
            full_raw,
            pred_center=(pred_cx, pred_cy),
            max_jump_px=max_jump,
            min_area_px=min_area,
            prior_mask=warped_prev,
            expected_aspect=self.target_aspect,
        )
        area = int(cv2.countNonZero(cleaned))

        # 3. Temporal consistency gate (rejects empty, drifted, or implausible jumps)
        if area < min_area:
            self._handle_miss()
            return None

        if self.smoothed_area is not None:
            ratio = area / max(1.0, self.smoothed_area)
            if ratio < 0.25 or ratio > 3.5:
                self._handle_miss()
                return None

        # Gentle online appearance adaptation when mask agrees cleanly with prior
        if self.smoothed_area is not None and 0.65 <= (area / self.smoothed_area) <= 1.45:
            self._update_appearance_model(frame, cleaned, (rx1, ry1, rx2, ry2), ema_alpha=0.10)

        self._commit_valid_mask(frame, cleaned)
        return cleaned

    def _handle_miss(self) -> None:
        """Update loss state without hallucinating a fake mask."""
        self.loss_streak += 1
        if self.loss_streak <= self.max_occlusion_frames:
            self.status = STATUS_REACQUIRING
        else:
            self.status = STATUS_LOST
            self.prev_mask = None
            self.prev_pts = None
            self.prev_centroid = None
            self.smoothed_area = None
            self.target_aspect = None
            self.target_color = None
