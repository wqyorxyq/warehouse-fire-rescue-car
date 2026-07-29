from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path

from .config import settings
from .legacy_adapter import legacy
from .state import state


class AudioPlayer:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None

    def stop(self) -> None:
        with self._lock:
            process, self._process = self._process, None
        if process and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=0.4)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass

    def play(self, filename: str) -> bool:
        path = settings.audio_dir / filename
        if not path.exists():
            state.log(f"音频文件不存在：{path.name}", level="warning")
            return False
        player = shutil.which("aplay") or shutil.which("ffplay") or shutil.which("play")
        if not player:
            state.log("未找到 aplay/ffplay/play，无法播放语音", level="warning")
            return False
        self.stop()
        name = Path(player).name
        command = [player, str(path)]
        if name == "ffplay":
            command = [player, "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)]
        try:
            with self._lock:
                self._process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception as exc:
            state.log(f"播放音频失败：{exc}", level="warning")
            return False


audio = AudioPlayer()


class AlarmController:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._kind = "fire"

    def active(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self, kind: str) -> None:
        kind = "rescue" if kind == "rescue" else "fire"
        with self._lock:
            self._kind = kind
            if not self.active():
                self._stop = threading.Event()
                self._thread = threading.Thread(target=self._loop, args=(self._stop,), daemon=True, name="alarm")
                self._thread.start()
        audio.play("rescue_call.wav" if kind == "rescue" else "fire_call.wav")
        state.update(alarm_kind=kind, alarm_active=True)
        state.log("蓝绿救援报警已启动" if kind == "rescue" else "红黄火灾报警已启动")

    def switch(self, kind: str) -> None:
        self.start(kind)

    def stop(self) -> None:
        with self._lock:
            stop_event = self._stop
            thread, self._thread = self._thread, None
        stop_event.set()
        audio.stop()
        legacy.beep(False)
        legacy.set_alarm_lights("fire", 0, enabled=False)
        if thread and thread is not threading.current_thread():
            thread.join(timeout=0.8)
        state.update(alarm_kind="off", alarm_active=False)

    def _loop(self, stop_event: threading.Event) -> None:
        phase = 0
        last_voice = time.monotonic()
        while not stop_event.is_set():
            with self._lock:
                kind = self._kind
            legacy.set_alarm_lights(kind, phase, enabled=True)
            legacy.beep(True)
            if stop_event.wait(0.16):
                break
            legacy.beep(False)
            if time.monotonic() - last_voice > 4.0:
                audio.play("rescue_call.wav" if kind == "rescue" else "fire_call.wav")
                last_voice = time.monotonic()
            if stop_event.wait(0.34):
                break
            phase = 1 - phase
        legacy.beep(False)
        legacy.set_alarm_lights("fire", 0, enabled=False)


alarm = AlarmController()
