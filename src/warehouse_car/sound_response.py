from __future__ import annotations

import shutil
import subprocess
import threading
import time
from typing import Callable

from .config import settings
from .state import state


class LoudSoundListener:
    """Optional USB-microphone sound-event listener.

    It is disabled by default because the car's own buzzer/speaker can cause a
    false response. Enable only with a separated microphone and calibrated RMS.
    """

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._armed = threading.Event()
        self._callback: Callable[[], None] | None = None

    def set_callback(self, callback: Callable[[], None]) -> None:
        self._callback = callback

    def arm(self, enabled: bool) -> None:
        if enabled:
            self._armed.set()
        else:
            self._armed.clear()

    def start(self) -> None:
        if not settings.mic_sound_enabled or (self._thread and self._thread.is_alive()):
            return
        if not shutil.which("arecord"):
            state.log("未找到 arecord，麦克风声响检测未启动", level="warning")
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="sound-response")
        self._thread.start()
        state.log("麦克风声响检测已启动（请防止车载蜂鸣器自触发）")

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def _loop(self) -> None:
        command = ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"]
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except Exception as exc:
            state.log(f"麦克风启动失败：{exc}", level="warning")
            return
        consecutive = 0
        cooldown_until = 0.0
        try:
            while not self._stop.is_set():
                chunk = process.stdout.read(3200) if process.stdout else b""
                if not chunk:
                    time.sleep(0.05)
                    continue
                if not self._armed.is_set() or time.monotonic() < cooldown_until:
                    consecutive = 0
                    continue
                import numpy as np
                samples = np.frombuffer(chunk, dtype="<i2").astype("float32")
                rms = float(np.sqrt(np.mean(samples * samples)) / 32768.0) if samples.size else 0.0
                consecutive = consecutive + 1 if rms >= settings.mic_rms_threshold else 0
                if consecutive >= 3:
                    consecutive = 0
                    cooldown_until = time.monotonic() + 5.0
                    state.log(f"麦克风检测到明显声响：RMS={rms:.3f}")
                    if self._callback:
                        self._callback()
        finally:
            try:
                process.terminate()
            except Exception:
                pass


sound_listener = LoudSoundListener()
