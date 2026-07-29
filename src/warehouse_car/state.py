from __future__ import annotations

import copy
import threading
import time
from typing import Any


_DEFAULT = {
    "mode": "idle",
    "running": False,
    "hardware_backend": "not_loaded",
    "camera_available": False,
    "camera_backend": "none",
    "frame_count": 0,
    "distance_mm": -1,
    "line_state": {},
    "patrol_speed": 10,
    "patrol_speed_min": 8,
    "patrol_speed_max": 12,
    "fire_detected": False,
    "fire_latched": False,
    "fire_score": 0,
    "fire_reason": "waiting",
    "fire_metrics": {},
    "fire_patrol_active": False,
    "face_detected": False,
    "face_boxes": [],
    "face_reason": "waiting",
    "landmark": None,
    "landmark_score": 0.0,
    "landmark_candidates": {},
    "landmark_scan_index": 0,
    "drive_direction": 1,
    "latest_safe_target": None,
    "latest_record": None,
    "recent_records": [],
    "record_count": 0,
    "record_pause_active": False,
    "obstacle_avoidance_enabled": True,
    "rescue_target": None,
    "rescue_direction": None,
    "rescue_phase": "idle",
    "rescue_failure_reason": "",
    "rescue_turn_requested": False,
    "rescue_turn_completed": False,
    "rescue_arrival_armed": False,
    "rescue_absent_scans": 0,
    "waiting_person_arrival": False,
    "alarm_kind": "off",
    "alarm_active": False,
    "voice_available": False,
    "voice_device": "/dev/myspeech",
    "voice_error": "",
    "voice_last_id": None,
    "voice_last_action": "",
    "message": "系统待机",
    "last_update": time.time(),
}


class StateStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data = copy.deepcopy(_DEFAULT)
        self._events: list[dict[str, Any]] = []

    def update(self, **values: Any) -> dict[str, Any]:
        with self._lock:
            self._data.update(values)
            self._data["last_update"] = time.time()
            return self.snapshot()

    def log(self, message: str, level: str = "info", **extra: Any) -> None:
        with self._lock:
            event = {
                "time": time.strftime("%H:%M:%S"),
                "message": str(message),
                "level": level,
                **extra,
            }
            self._events.append(event)
            self._events = self._events[-160:]
            self._data["message"] = str(message)
            self._data["last_update"] = time.time()
        print(f"[{event['time']}] {message}", flush=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            data = copy.deepcopy(self._data)
            data["events"] = copy.deepcopy(self._events[-60:])
            return data


state = StateStore()
