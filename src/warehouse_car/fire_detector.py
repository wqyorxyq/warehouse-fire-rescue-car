from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading

from .config import settings


@dataclass
class FireResult:
    detected: bool
    candidate: bool
    score: int
    reason: str
    center: tuple[int, int] | None
    box: tuple[int, int, int, int] | None
    metrics: dict

    def as_dict(self) -> dict:
        return {
            "detected": self.detected,
            "candidate": self.candidate,
            "score": self.score,
            "reason": self.reason,
            "center": self.center,
            "box": self.box,
            "metrics": self.metrics,
        }


class DynamicFireDetector:
    """Detects flame-like colour plus genuine temporal deformation/flicker.

    The detector deliberately rejects a static printed flame, including a card that is
    translated slightly between frames. It estimates and compensates centroid motion
    before measuring mask deformation, and it rejects frames with excessive global
    camera motion.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._prev_gray = None
            self._prev_mask = None
            self._prev_center = None
            self._confirm = 0
            self._clear = 0
            self._latched = False
            self._brightness = deque(maxlen=8)
            self._area_history = deque(maxlen=8)

    @staticmethod
    def _empty(reason: str) -> FireResult:
        return FireResult(False, False, 0, reason, None, None, {
            "area_ratio": 0.0,
            "core_ratio": 0.0,
            "local_motion": 0.0,
            "global_motion": 0.0,
            "shape_change": 0.0,
            "flicker_std": 0.0,
            "area_cv": 0.0,
            "confirm": 0,
        })

    def update(self, frame) -> FireResult:
        try:
            import cv2
            import numpy as np
        except Exception:
            return self._empty("opencv_unavailable")
        if frame is None or getattr(frame, "size", 0) == 0:
            return self._empty("no_frame")

        image = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, s, v = cv2.split(hsv)
        _, cr, cb = cv2.split(ycrcb)
        total = float(max(1, frame.shape[0] * frame.shape[1]))

        red = (((h <= 12) | (h >= 169)) & (s >= 105) & (v >= 115))
        orange = ((h >= 7) & (h <= 42) & (s >= 90) & (v >= 135))
        colour = (red | orange).astype("uint8") * 255
        bright_core = (((h >= 6) & (h <= 50) & (s >= 45) & (v >= 205)) | ((v >= 238) & (s >= 18))).astype("uint8") * 255
        skin = (((cr >= 132) & (cr <= 181) & (cb >= 72) & (cb <= 139) & (h <= 30) & (s <= 195))).astype("uint8") * 255
        colour = cv2.bitwise_and(colour, cv2.bitwise_not(cv2.bitwise_and(skin, cv2.bitwise_not(bright_core))))
        kernel = np.ones((5, 5), np.uint8)
        colour = cv2.morphologyEx(colour, cv2.MORPH_OPEN, kernel)
        colour = cv2.morphologyEx(colour, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(colour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            with self._lock:
                self._confirm = max(0, self._confirm - 1)
                self._clear += 1
                if self._clear >= settings.fire_rearm_clear_frames:
                    self._latched = False
                self._prev_gray = gray
                self._prev_mask = None
                self._prev_center = None
                confirm = self._confirm
            result = self._empty("no_flame_colour")
            result.metrics["confirm"] = confirm
            return result

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        area_ratio = area / total
        x, y, w, hh = cv2.boundingRect(contour)
        mask = np.zeros(colour.shape, dtype="uint8")
        cv2.drawContours(mask, [contour], -1, 255, -1)
        core_pixels = float(cv2.countNonZero(cv2.bitwise_and(bright_core, mask)))
        core_ratio = core_pixels / total
        moments = cv2.moments(contour)
        center = None
        if moments.get("m00", 0):
            center = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))
        mean_v = float(cv2.mean(v, mask=mask)[0])

        with self._lock:
            prev_gray = self._prev_gray
            prev_mask = self._prev_mask
            prev_center = self._prev_center

        global_motion = 0.0
        local_motion = 0.0
        if prev_gray is not None and prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, prev_gray)
            _, moving = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
            moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            global_motion = cv2.countNonZero(moving) / total
            local_motion = cv2.countNonZero(cv2.bitwise_and(moving, mask)) / max(1.0, area)

        # Translation-compensated mask deformation: a moved printed card stays similar.
        shape_change = 0.0
        if prev_mask is not None and prev_mask.shape == mask.shape and prev_center and center:
            dx = int(center[0] - prev_center[0])
            dy = int(center[1] - prev_center[1])
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(prev_mask, matrix, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
            union = cv2.countNonZero(cv2.bitwise_or(shifted, mask))
            xor = cv2.countNonZero(cv2.bitwise_xor(shifted, mask))
            shape_change = xor / max(1, union)

        with self._lock:
            self._brightness.append(mean_v)
            self._area_history.append(area_ratio)
            brightness_values = list(self._brightness)
            area_values = list(self._area_history)
        flicker_std = float(np.std(brightness_values)) if len(brightness_values) >= 4 else 0.0
        mean_area = float(np.mean(area_values)) if area_values else 0.0
        area_cv = float(np.std(area_values) / max(1e-6, mean_area)) if len(area_values) >= 4 else 0.0

        colour_ok = area_ratio >= settings.fire_min_area_ratio
        core_ok = core_ratio >= settings.fire_min_core_ratio
        motion_ok = local_motion >= settings.fire_min_local_motion
        temporal_ok = shape_change >= settings.fire_min_shape_change or flicker_std >= settings.fire_min_flicker_std or area_cv >= 0.055
        camera_stable = global_motion <= settings.fire_global_motion_limit

        score = 0
        score += min(28, int(28 * area_ratio / max(settings.fire_min_area_ratio, 1e-6)))
        score += min(20, int(20 * core_ratio / max(settings.fire_min_core_ratio, 1e-6)))
        score += min(18, int(18 * local_motion / max(settings.fire_min_local_motion, 1e-6)))
        score += min(18, int(18 * shape_change / max(settings.fire_min_shape_change, 1e-6)))
        score += min(12, int(12 * flicker_std / max(settings.fire_min_flicker_std, 1e-6)))
        score += min(8, int(8 * area_cv / 0.055))
        if not camera_stable:
            score -= 45
        score = max(0, min(100, score))

        candidate = colour_ok and core_ok and motion_ok and temporal_ok and camera_stable
        with self._lock:
            if candidate:
                self._confirm = min(settings.fire_confirm_frames, self._confirm + 1)
                self._clear = 0
            else:
                self._confirm = max(0, self._confirm - 1)
                self._clear += 1
            if self._confirm >= settings.fire_confirm_frames:
                self._latched = True
            if self._clear >= settings.fire_rearm_clear_frames:
                self._latched = False
            detected = self._latched
            confirm = self._confirm
            self._prev_gray = gray
            self._prev_mask = mask
            self._prev_center = center

        failed = []
        if not colour_ok:
            failed.append("area_low")
        if not core_ok:
            failed.append("core_low")
        if not motion_ok:
            failed.append("local_motion_low")
        if not temporal_ok:
            failed.append("no_flicker_or_deformation")
        if not camera_stable:
            failed.append("camera_motion_high")
        reason = "dynamic_fire_confirmed" if detected else ("dynamic_candidate" if candidate else ",".join(failed) or "not_confirmed")
        return FireResult(
            detected=detected,
            candidate=candidate,
            score=score,
            reason=reason,
            center=center,
            box=(x, y, w, hh),
            metrics={
                "area_ratio": round(area_ratio, 5),
                "core_ratio": round(core_ratio, 5),
                "local_motion": round(local_motion, 4),
                "global_motion": round(global_motion, 4),
                "shape_change": round(shape_change, 4),
                "flicker_std": round(flicker_std, 3),
                "area_cv": round(area_cv, 4),
                "confirm": confirm,
                "confirm_needed": settings.fire_confirm_frames,
            },
        )


fire_detector = DynamicFireDetector()
