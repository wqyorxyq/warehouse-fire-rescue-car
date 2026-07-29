from __future__ import annotations

import copy
import threading
import time
from typing import Any

from .state import state


SAFE_KINDS = {"safety_exit", "extinguisher"}


class RecentTracker:
    """Tracks only recent visual events; it is deliberately not a route map.

    The latest safety exit or extinguisher passed by the car is treated as the
    nearest known safe target. Nothing is accumulated into route distances or
    a timed loop map.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.reset()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._latest_safe: dict[str, Any] | None = None
            self._latest_record: dict[str, Any] | None = None
            self._recent_records: list[dict[str, Any]] = []
            self._count = 0
            snapshot = self.snapshot()
        state.update(
            latest_safe_target=None,
            latest_record=None,
            recent_records=[],
            record_count=0,
        )
        return snapshot

    def record(
        self,
        label: str,
        kind: str,
        *,
        source: str,
        score: float | int | None = None,
    ) -> dict[str, Any]:
        event = {
            "label": str(label),
            "kind": str(kind),
            "source": str(source),
            "score": round(float(score or 0.0), 2),
            "time": time.strftime("%H:%M:%S"),
            "monotonic": round(time.monotonic(), 3),
        }
        with self._lock:
            self._count += 1
            event["index"] = self._count
            self._latest_record = event
            if event["kind"] in SAFE_KINDS:
                self._latest_safe = event
            self._recent_records.append(event)
            self._recent_records = self._recent_records[-30:]
            snapshot = self.snapshot()
        state.update(
            latest_safe_target=copy.deepcopy(snapshot["latest_safe_target"]),
            latest_record=copy.deepcopy(snapshot["latest_record"]),
            recent_records=copy.deepcopy(snapshot["recent_records"]),
            record_count=snapshot["record_count"],
        )
        return copy.deepcopy(event)

    def latest_safe(self) -> dict[str, Any] | None:
        with self._lock:
            return copy.deepcopy(self._latest_safe)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "latest_safe_target": copy.deepcopy(self._latest_safe),
                "latest_record": copy.deepcopy(self._latest_record),
                "recent_records": copy.deepcopy(self._recent_records),
                "record_count": self._count,
                "rule": "latest_passed_safe_landmark",
            }


recent_tracker = RecentTracker()
