from __future__ import annotations

from collections import deque
import threading

from .config import settings


class FaceDetector:
    """普通正面人脸检测。

    只加载 OpenCV 正脸和眼睛分类器，不加载 fullbody/upperbody/lowerbody、
    HOG 行人或任何手脚检测器。单个分类器的一次误报不会直接触发；默认
    需要两个正脸分类器在相近位置达成一致，或者一个正脸框同时通过眼睛
    校验，并在最近若干次扫描中达到投票数。
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._face_cascades = None
        self._eye_cascade = None
        self._votes: deque[bool] = deque(maxlen=max(1, settings.face_vote_window))
        self._lost = 0
        self._detected = False
        self._boxes: list[list[int]] = []

    def _load(self, cv2) -> bool:
        if self._face_cascades is not None:
            return bool(self._face_cascades)

        face_paths = [
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml",
            cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml",
        ]
        cascades = []
        for path in face_paths:
            cascade = cv2.CascadeClassifier(path)
            if not cascade.empty():
                cascades.append(cascade)
        self._face_cascades = cascades or False

        eye = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
        )
        self._eye_cascade = None if eye.empty() else eye
        return bool(self._face_cascades)

    def reset(self) -> None:
        with self._lock:
            self._votes.clear()
            self._lost = 0
            self._detected = False
            self._boxes = []

    @staticmethod
    def _iou(a, b) -> float:
        ax1, ay1, aw, ah = [float(v) for v in a]
        bx1, by1, bw, bh = [float(v) for v in b]
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = aw * ah + bw * bh - inter
        return inter / max(1.0, union)

    def _has_eyes(self, gray, box) -> bool:
        if self._eye_cascade is None:
            return False
        x, y, w, h = [int(v) for v in box]
        # 眼睛主要位于人脸上半部分；裁掉下方可减少嘴巴/衣服纹理误报。
        top = gray[max(0, y):max(0, y) + max(1, int(h * 0.62)), max(0, x):max(0, x) + w]
        if top.size == 0:
            return False
        min_eye = max(8, int(min(w, h) * 0.12))
        eyes = self._eye_cascade.detectMultiScale(
            top,
            scaleFactor=1.08,
            minNeighbors=3,
            minSize=(min_eye, min_eye),
            flags=0,
        )
        return len(eyes) >= 1

    def update(self, frame) -> dict:
        try:
            import cv2
        except Exception:
            return {"detected": False, "boxes": [], "reason": "opencv_unavailable"}
        if frame is None or not self._load(cv2):
            return {"detected": False, "boxes": [], "reason": "no_frame_or_cascade"}

        target_width = max(320, int(settings.face_detect_width))
        scale = min(1.0, target_width / max(1, frame.shape[1]))
        resized = cv2.resize(
            frame,
            (
                max(1, int(frame.shape[1] * scale)),
                max(1, int(frame.shape[0] * scale)),
            ),
        )
        gray_raw = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray_raw)
        min_size = max(24, int(settings.face_min_size * scale))

        per_classifier: list[list[tuple[int, int, int, int]]] = []
        for cascade in self._face_cascades:
            boxes = cascade.detectMultiScale(
                gray,
                scaleFactor=max(1.03, float(settings.face_scale_factor)),
                minNeighbors=max(3, int(settings.face_min_neighbors)),
                minSize=(min_size, min_size),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            per_classifier.append([tuple(int(v) for v in box) for box in boxes])

        raw_boxes = [box for group in per_classifier for box in group]
        accepted: list[tuple[int, int, int, int]] = []
        for box in sorted(raw_boxes, key=lambda b: b[2] * b[3], reverse=True):
            x, y, w, h = box
            aspect = w / max(1.0, float(h))
            if not 0.72 <= aspect <= 1.38:
                continue

            consensus = 0
            for group in per_classifier:
                if any(self._iou(box, other) >= 0.32 for other in group):
                    consensus += 1
            eyes_ok = self._has_eyes(gray, box)
            if consensus < max(1, settings.face_classifier_consensus) and not eyes_ok:
                continue
            if any(self._iou(box, old) >= 0.45 for old in accepted):
                continue
            accepted.append(box)

        inv = 1.0 / max(scale, 1e-6)
        merged = [
            [int(x * inv), int(y * inv), int(w * inv), int(h * inv)]
            for x, y, w, h in accepted
        ]
        raw_hit = bool(merged)

        with self._lock:
            self._votes.append(raw_hit)
            hits = sum(1 for item in self._votes if item)
            enough_history = len(self._votes) >= min(
                settings.face_vote_hits,
                settings.face_vote_window,
            )
            if raw_hit:
                self._lost = 0
                self._boxes = merged
            else:
                self._lost += 1

            if enough_history and hits >= settings.face_vote_hits:
                self._detected = True
            elif self._lost >= settings.face_lost_frames:
                self._detected = False
                self._boxes = []
                self._votes.clear()

            reason = "face_confirmed" if self._detected else (
                "face_candidate" if raw_hit else "no_face"
            )
            return {
                "detected": self._detected,
                "boxes": list(self._boxes),
                "raw_hit": raw_hit,
                "vote_hits": hits,
                "vote_window": len(self._votes),
                "lost": self._lost,
                "reason": reason,
            }


face_detector = FaceDetector()
