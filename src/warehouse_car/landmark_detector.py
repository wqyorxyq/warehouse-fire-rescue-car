from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time

from .config import settings


@dataclass
class TemplateInfo:
    label: str
    kind: str
    path: Path
    gray: object
    keypoints: object
    descriptors: object
    aspect: float


class LandmarkDetector:
    """绿色安全出口优先、ORB/单应性复核的路标检测器。

    正常巡检仍保留上一版的出口、灭火器和方向牌识别；火警/救援阶段可
    只运行快速绿色安全出口通道，避免小车移动时因为全图模板匹配过慢而
    错过标志。救援目标由控制器限定为 safety_exit，灭火器只作普通记录。
    """

    TEMPLATE_DEFS = (
        ("safety_exit_1", "safety_exit", "safety_exit_1.png"),
        ("safety_exit_2", "safety_exit", "safety_exit_2.png"),
        ("extinguisher_1", "extinguisher", "extinguisher_1.png"),
        ("straight", "direction", "straight.png"),
        ("left", "direction", "left.png"),
        ("right", "direction", "right.png"),
    )

    def __init__(self, templates_dir: Path | None = None) -> None:
        self.templates_dir = templates_dir or settings.templates_dir
        self._lock = threading.RLock()
        self._templates: list[TemplateInfo] | None = None
        self._last_label: str | None = None
        self._confirm = 0
        self._last_emitted: dict[str, float] = {}

    def reset(self) -> None:
        with self._lock:
            self._last_label = None
            self._confirm = 0
            self._last_emitted.clear()

    def _load(self, cv2) -> list[TemplateInfo]:
        if self._templates is not None:
            return self._templates
        orb = cv2.ORB_create(
            nfeatures=1500,
            scaleFactor=1.15,
            nlevels=10,
            edgeThreshold=10,
            fastThreshold=7,
        )
        loaded: list[TemplateInfo] = []
        for label, kind, filename in self.TEMPLATE_DEFS:
            path = self.templates_dir / filename
            image = cv2.imread(str(path))
            if image is None:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            max_w = 700
            if gray.shape[1] > max_w:
                scale = max_w / gray.shape[1]
                gray = cv2.resize(gray, (max_w, int(gray.shape[0] * scale)))
            kp, des = orb.detectAndCompute(gray, None)
            loaded.append(
                TemplateInfo(
                    label,
                    kind,
                    path,
                    gray,
                    kp,
                    des,
                    gray.shape[1] / max(1, gray.shape[0]),
                )
            )
        self._templates = loaded
        return loaded

    @staticmethod
    def _colour_ratios(cv2, frame) -> dict[str, float]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        total = float(max(1, frame.shape[0] * frame.shape[1]))
        green = (((h >= 35) & (h <= 95) & (s >= 55) & (v >= 42))).sum() / total
        red = ((((h <= 12) | (h >= 168)) & (s >= 80) & (v >= 70))).sum() / total
        blue = (((h >= 90) & (h <= 135) & (s >= 70) & (v >= 55))).sum() / total
        return {"green": float(green), "red": float(red), "blue": float(blue)}

    @staticmethod
    def _colour_gate(kind: str, ratios: dict[str, float]) -> bool:
        if kind == "safety_exit":
            return ratios["green"] >= 0.018
        if kind == "extinguisher":
            return ratios["red"] >= 0.008
        if kind == "direction":
            return ratios["blue"] >= 0.018
        return True

    @staticmethod
    def _orb_match(cv2, np, tpl: TemplateInfo, gray, kp_frame, des_frame) -> tuple[float, dict]:
        if tpl.descriptors is None or des_frame is None or len(kp_frame) < 6:
            return 0.0, {"good": 0, "inliers": 0, "area_ratio": 0.0}
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        try:
            pairs = matcher.knnMatch(tpl.descriptors, des_frame, k=2)
        except Exception:
            return 0.0, {"good": 0, "inliers": 0, "area_ratio": 0.0}
        good = [
            m
            for pair in pairs
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < 0.77 * n.distance
        ]
        if len(good) < 5:
            return 0.0, {"good": len(good), "inliers": 0, "area_ratio": 0.0}

        src = np.float32([tpl.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        inliers = 0
        projected_area_ratio = 0.0
        homography_ok = False
        if len(good) >= 7:
            matrix, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.5)
            if matrix is not None and inlier_mask is not None:
                inliers = int(inlier_mask.ravel().sum())
                h0, w0 = tpl.gray.shape[:2]
                corners = np.float32(
                    [[0, 0], [w0, 0], [w0, h0], [0, h0]]
                ).reshape(-1, 1, 2)
                projected = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
                projected_area = abs(float(cv2.contourArea(projected.astype("float32"))))
                projected_area_ratio = projected_area / max(1.0, gray.shape[0] * gray.shape[1])
                homography_ok = inliers >= 4 and 0.003 <= projected_area_ratio <= 1.35
        match_quality = sum(max(0.0, 1.0 - m.distance / 96.0) for m in good) / max(1, len(good))
        inlier_ratio = inliers / max(1, len(good))
        score = (
            26.0 * min(1.0, len(good) / 38.0)
            + 40.0 * min(1.0, inlier_ratio)
            + 24.0 * min(1.0, inliers / 45.0)
            + 10.0 * match_quality
        )
        if not homography_ok:
            score *= 0.52
        return min(100.0, score), {
            "good": len(good),
            "inliers": inliers,
            "area_ratio": round(projected_area_ratio, 4),
        }

    def _green_exit_candidates(self, cv2, np, work) -> tuple[dict[str, float], dict[str, dict]]:
        """先找绿色牌面，再只在候选区域核验安全出口模板。"""
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        lower = np.array([35, 50, 38], dtype=np.uint8)
        upper = np.array([96, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total = float(max(1, work.shape[0] * work.shape[1]))
        proposals = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            area = float(cv2.contourArea(contour))
            if area / total < 0.004:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 34 or h < 28:
                continue
            pad_x, pad_y = int(w * 0.10), int(h * 0.12)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(work.shape[1], x + w + pad_x), min(work.shape[0], y + h + pad_y)
            proposals.append((x1, y1, x2, y2, area))

        # 整张模板作为输入时，绿色区域有时会被白色图案切成多块；加一个全帧候选。
        if cv2.countNonZero(mask) / total >= 0.12:
            proposals.insert(0, (0, 0, work.shape[1], work.shape[0], float(cv2.countNonZero(mask))))

        templates = [tpl for tpl in self._load(cv2) if tpl.kind == "safety_exit"]
        scores: dict[str, float] = {}
        details: dict[str, dict] = {}
        orb = cv2.ORB_create(
            nfeatures=1100,
            scaleFactor=1.15,
            nlevels=9,
            edgeThreshold=9,
            fastThreshold=6,
        )
        for x1, y1, x2, y2, contour_area in proposals[:4]:
            roi = work[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            rh, rs, rv = cv2.split(roi_hsv)
            roi_total = float(max(1, roi.shape[0] * roi.shape[1]))
            green_ratio = float((((rh >= 35) & (rh <= 96) & (rs >= 50) & (rv >= 38))).sum() / roi_total)
            white_ratio = float(((rs <= 72) & (rv >= 145)).sum() / roi_total)
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 60, 150)
            edge_ratio = cv2.countNonZero(edges) / roi_total
            rectangularity = min(1.0, contour_area / max(1.0, (x2 - x1) * (y2 - y1)))
            if green_ratio < 0.18 or white_ratio < 0.018 or edge_ratio < 0.010:
                continue
            kp, des = orb.detectAndCompute(gray, None)
            for tpl in templates:
                feature_score, feature_detail = self._orb_match(cv2, np, tpl, gray, kp or [], des)
                resized = cv2.resize(gray, (tpl.gray.shape[1], tpl.gray.shape[0]))
                a = cv2.equalizeHist(resized).astype("float32")
                b = cv2.equalizeHist(tpl.gray).astype("float32")
                corr = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
                corr = max(-1.0, min(1.0, corr))
                structural = max(0.0, corr)
                # 绿色和白色结构只是候选门，最终仍需要模板特征或明显外观相似。
                score = (
                    18.0 * min(1.0, green_ratio / 0.55)
                    + 12.0 * min(1.0, white_ratio / 0.20)
                    + 8.0 * min(1.0, edge_ratio / 0.12)
                    + 7.0 * rectangularity
                    + 35.0 * (feature_score / 100.0)
                    + 20.0 * structural
                )
                if feature_detail["good"] < 5 and corr < 0.30:
                    score *= 0.55
                score = min(100.0, score)
                if score > scores.get(tpl.label, 0.0):
                    scores[tpl.label] = round(score, 2)
                    details[tpl.label] = {
                        **feature_detail,
                        "kind": "safety_exit",
                        "green_ratio": round(green_ratio, 4),
                        "white_ratio": round(white_ratio, 4),
                        "edge_ratio": round(edge_ratio, 4),
                        "appearance": round(corr, 4),
                        "proposal": [x1, y1, x2 - x1, y2 - y1],
                        "fast_green": True,
                    }
        return scores, details

    def _generic_candidates(self, cv2, np, work, ratios) -> tuple[dict[str, float], dict[str, dict]]:
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(
            nfeatures=1800,
            scaleFactor=1.15,
            nlevels=10,
            edgeThreshold=10,
            fastThreshold=7,
        )
        kp_frame, des_frame = orb.detectAndCompute(gray, None)
        candidates: dict[str, float] = {}
        details: dict[str, dict] = {}
        for tpl in self._load(cv2):
            if not self._colour_gate(tpl.kind, ratios):
                continue
            score, detail = self._orb_match(cv2, np, tpl, gray, kp_frame or [], des_frame)
            if score <= 0:
                continue
            candidates[tpl.label] = round(score, 2)
            details[tpl.label] = {**detail, "kind": tpl.kind, "fast_green": False}
        return candidates, details

    def detect(self, frame, fast_exit_only: bool = False) -> dict:
        try:
            import cv2
            import numpy as np
        except Exception:
            return {"label": None, "kind": None, "score": 0.0, "candidates": {}, "confirmed": False}
        if frame is None:
            return {"label": None, "kind": None, "score": 0.0, "candidates": {}, "confirmed": False}

        work = frame
        if work.shape[1] > 720:
            scale = 720 / work.shape[1]
            work = cv2.resize(work, (720, int(work.shape[0] * scale)))
        ratios = self._colour_ratios(cv2, work)

        candidates, details = self._green_exit_candidates(cv2, np, work)
        if not fast_exit_only:
            generic, generic_details = self._generic_candidates(cv2, np, work, ratios)
            for label, score in generic.items():
                if score > candidates.get(label, 0.0):
                    candidates[label] = score
                    details[label] = generic_details[label]

        best_label = max(candidates, key=candidates.get) if candidates else None
        best_score = candidates.get(best_label, 0.0) if best_label else 0.0
        kind_map = {tpl.label: tpl.kind for tpl in self._load(cv2)}
        kind = kind_map.get(best_label)
        ranked = sorted(candidates.values(), reverse=True)
        margin = best_score - ranked[1] if len(ranked) > 1 else best_score
        threshold = 31.0 if kind == "safety_exit" else (30.0 if kind == "extinguisher" else 34.0)
        raw_valid = bool(best_label and best_score >= threshold and margin >= 3.5)

        with self._lock:
            if raw_valid and best_label == self._last_label:
                self._confirm += 1
            elif raw_valid:
                self._last_label = best_label
                self._confirm = 1
            else:
                self._last_label = None
                self._confirm = 0
            confirmed = raw_valid and self._confirm >= settings.landmark_confirm_frames
            emitted = False
            if confirmed:
                now = time.monotonic()
                last = self._last_emitted.get(best_label, 0.0)
                if now - last >= settings.landmark_cooldown_s:
                    self._last_emitted[best_label] = now
                    emitted = True
            confirm = self._confirm

        return {
            "label": best_label if raw_valid else None,
            "kind": kind if raw_valid else None,
            "score": round(best_score, 2),
            "candidates": candidates,
            "details": details,
            "colour_ratios": {k: round(v, 4) for k, v in ratios.items()},
            "fast_exit_only": bool(fast_exit_only),
            "confirm": confirm,
            "confirmed": confirmed,
            "emitted": emitted,
        }


landmark_detector = LandmarkDetector()
