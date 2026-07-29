from __future__ import annotations

import glob
import threading
import time
from pathlib import Path
from typing import Callable, Generator

from .config import settings
from .face_detector import face_detector
from .fire_detector import fire_detector
from .landmark_detector import landmark_detector
from .state import state


PLACEHOLDER_JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010101006000600000ffdb00430003020203020203"
    "030303040304050805050404050a070706080c0a0c0c0b0a0b0b0d0e12100d0e"
    "110e0b0b1016101113141515150c0f171816141812141514ffdb004301030404"
    "05040509050509140d0b1414141414141414141414141414141414141414141414"
    "1414141414141414141414141414141414141414141414ffc00011080001000103"
    "012200021101031101ffc400140001000000000000000000000000000000000009"
    "ffc400141001000000000000000000000000000000000000ffc400140101000000"
    "000000000000000000000000000000ffc400141101000000000000000000000000"
    "0000000000ffda000c03010002110311003f00b2c007ffd9"
)


class CameraManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._frame = None
        self._jpeg: bytes | None = None
        self._capture = None
        self._picamera = None
        self._backend = "none"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._landmark_callback: Callable[[dict], None] | None = None
        self._landmark_scan_callback: Callable[[dict], None] | None = None
        self._frame_index = 0
        self._landmark_scan_index = 0

    def set_landmark_callback(self, callback: Callable[[dict], None]) -> None:
        self._landmark_callback = callback

    def set_landmark_scan_callback(self, callback: Callable[[dict], None]) -> None:
        self._landmark_scan_callback = callback

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="camera")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._release()

    def get_frame(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    # OpenCV VideoCapture-compatible proxy for untouched legacy recognition code.
    def read(self):
        frame = self.get_frame()
        return (frame is not None, frame)

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV compatibility
        return self.get_frame() is not None

    def mjpeg_frames(self) -> Generator[bytes, None, None]:
        self.start()
        while not self._stop.is_set():
            with self._lock:
                jpeg = self._jpeg or PLACEHOLDER_JPEG
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(0.07)

    def _source_candidates(self) -> list[int | str]:
        raw = settings.camera_source.strip()
        if raw:
            return [int(raw)] if raw.isdigit() else [raw]
        candidates: list[int | str] = []
        for path in sorted(glob.glob("/dev/video*")):
            suffix = Path(path).name.replace("video", "")
            if suffix.isdigit() and int(suffix) <= 10:
                candidates.append(int(suffix))
        for value in (0, 1, 2, 3):
            if value not in candidates:
                candidates.append(value)
        return candidates

    def _open_opencv(self, cv2) -> bool:
        for source in self._source_candidates():
            options = [lambda: cv2.VideoCapture(source, cv2.CAP_V4L2), lambda: cv2.VideoCapture(source)] if isinstance(source, int) else [lambda: cv2.VideoCapture(source)]
            for opener in options:
                capture = opener()
                if not capture.isOpened():
                    capture.release()
                    continue
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, settings.camera_width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.camera_height)
                capture.set(cv2.CAP_PROP_FPS, settings.camera_fps)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                frame = None
                for _ in range(8):
                    ok, candidate = capture.read()
                    if ok and candidate is not None:
                        frame = candidate
                        break
                    time.sleep(0.06)
                if frame is None:
                    capture.release()
                    continue
                self._capture = capture
                self._backend = f"opencv:{source}"
                with self._lock:
                    self._frame = frame
                return True
        return False

    def _open_picamera(self) -> bool:
        try:
            from picamera2 import Picamera2
        except Exception:
            return False
        try:
            camera = Picamera2()
            config = camera.create_video_configuration(main={"size": (settings.camera_width, settings.camera_height), "format": "RGB888"})
            camera.configure(config)
            camera.start()
            time.sleep(0.5)
            if camera.capture_array() is None:
                camera.stop()
                return False
            self._picamera = camera
            self._backend = "picamera2"
            return True
        except Exception:
            return False

    def _read_hardware(self, cv2):
        if self._capture is not None:
            ok, frame = self._capture.read()
            return frame if ok else None
        if self._picamera is not None:
            try:
                rgb = self._picamera.capture_array()
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            except Exception:
                return None
        return None

    def _release(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
        camera, self._picamera = self._picamera, None
        if camera is not None:
            try:
                camera.stop()
            except Exception:
                pass

    @staticmethod
    def _annotate(cv2, frame, fire: dict, face: dict, landmark: dict):
        output = frame.copy()
        if fire.get("box"):
            x, y, w, h = fire["box"]
            colour = (0, 0, 255) if fire.get("detected") else (0, 175, 255)
            cv2.rectangle(output, (x, y), (x + w, y + h), colour, 2)
        for x, y, w, h in face.get("boxes", []):
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 220, 0), 2)
        label = landmark.get("label")
        text = f"FIRE {fire.get('score', 0):3d} {fire.get('reason', '')[:24]}"
        cv2.putText(output, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 255) if fire.get("detected") else (40, 190, 40), 2)
        cv2.putText(output, f"FACE {int(bool(face.get('detected')))}  LANDMARK {label or '-'}", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 220, 220), 2)
        snapshot = state.snapshot()
        safe = snapshot.get("latest_safe_target") or {}
        safe_label = safe.get("label", "-") if isinstance(safe, dict) else "-"
        cv2.putText(output, f"MODE {snapshot.get('mode')}  LAST SAFE {safe_label}", (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        return output

    def _loop(self) -> None:
        try:
            import cv2
        except Exception:
            state.update(camera_available=False)
            state.log("OpenCV 不可用，摄像头无法启动", level="error")
            return
        retry_logged = False
        while not self._stop.is_set():
            if self._capture is None and self._picamera is None:
                if not self._open_opencv(cv2) and not self._open_picamera():
                    state.update(camera_available=False, camera_backend="none")
                    if not retry_logged:
                        state.log("摄像头未打开，程序会自动重试", level="warning")
                        retry_logged = True
                    self._stop.wait(2.0)
                    continue
                retry_logged = False
                state.update(camera_available=True, camera_backend=self._backend)
                state.log(f"摄像头已启动：{self._backend}")

            frame = self._read_hardware(cv2)
            if frame is None:
                state.update(camera_available=False)
                self._release()
                self._stop.wait(0.4)
                continue

            self._frame_index += 1
            fire = fire_detector.update(frame).as_dict()
            snapshot = state.snapshot()
            # 待机和等待黑线时也检测打印人脸。每两帧扫描一次，
            # 在树莓派上兼顾识别响应和 CPU 占用。
            face = face_detector.update(frame) if self._frame_index % 2 == 0 else {
                "detected": snapshot.get("face_detected", False),
                "boxes": snapshot.get("face_boxes", []),
                "reason": snapshot.get("face_reason", "not_scanned"),
            }
            landmark = {"label": None, "kind": None, "score": 0.0, "candidates": {}, "confirmed": False, "emitted": False}
            if self._frame_index % max(1, settings.landmark_detect_every) == 0:
                landmark = landmark_detector.detect(frame)
                self._landmark_scan_index += 1
                landmark = {
                    **landmark,
                    "scan_index": self._landmark_scan_index,
                    "scan_time": time.monotonic(),
                }
                if self._landmark_scan_callback:
                    try:
                        self._landmark_scan_callback(landmark)
                    except Exception as exc:
                        state.log(f"处理路标扫描状态失败：{exc}", level="warning")
                if landmark.get("emitted") and self._landmark_callback:
                    try:
                        self._landmark_callback(landmark)
                    except Exception as exc:
                        state.log(f"处理路标识别结果失败：{exc}", level="warning")

            annotated = self._annotate(cv2, frame, fire, face, landmark)
            ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
            with self._lock:
                self._frame = frame
                self._jpeg = encoded.tobytes() if ok else None
            state.update(
                camera_available=True,
                camera_backend=self._backend,
                frame_count=int(snapshot.get("frame_count", 0)) + 1,
                fire_detected=bool(fire.get("detected")),
                fire_latched=bool(fire.get("detected")),
                fire_score=int(fire.get("score", 0)),
                fire_reason=str(fire.get("reason", "")),
                fire_metrics=fire.get("metrics", {}),
                face_detected=bool(face.get("detected")),
                face_boxes=face.get("boxes", []),
                face_reason=str(face.get("reason", "")),
                landmark=landmark.get("label"),
                landmark_score=float(landmark.get("score", 0.0)),
                landmark_candidates=landmark.get("candidates", {}),
                landmark_scan_index=int(landmark.get("scan_index", snapshot.get("landmark_scan_index", 0))),
            )
            self._stop.wait(max(0.01, 1.0 / max(1, settings.camera_fps)))
        self._release()


camera = CameraManager()
