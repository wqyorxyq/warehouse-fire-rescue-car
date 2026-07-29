from __future__ import annotations

import importlib
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from .config import settings
from .state import state


_RESERVED_IDS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 999}


class VoiceInput:
    """Optional Yahboom Speech_Lib listener with isolated reconnect handling.

    Confirmed official board mapping:
      0 wake; 1/2/3 emergency stop; 4 start; 5-9 log only; 999 idle.
    A project-specific person-response ID is not present in the confirmed table,
    so it is accepted only through CAR_VOICE_PERSON_IDS when measured on the real
    board. Voice failures never terminate the patrol controller.
    """

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._speech = None
        self._callback: Callable[[str, int], None] | None = None
        self._last_connect_error = ""

    def set_callback(self, callback: Callable[[str, int], None]) -> None:
        self._callback = callback

    @staticmethod
    def map_command(value: int) -> str:
        if value == 0:
            return "wake"
        if value in (1, 2, 3):
            return "stop"
        if value == 4:
            return "start"
        if value in settings.voice_person_ids and value not in _RESERVED_IDS:
            return "person_response"
        if value in (5, 6, 7, 8, 9):
            return "log_only"
        return "unknown"

    @staticmethod
    def _candidate_paths() -> list[Path]:
        candidates: list[Path] = []
        if settings.speech_lib_dir.strip():
            candidates.append(Path(settings.speech_lib_dir.strip()))
        candidates.extend(
            Path(path)
            for path in (
                "/home/pi/speech_py_install_v0.0.3/Speech_Lib",
                "/home/pi/speech_py_install_v0.0.3",
                "/home/pi/speech_py_install/Speech_Lib",
                "/home/pi/speech_py_install",
                "/home/pi/py_install/build/lib",
                "/home/pi/project_demo/lib",
            )
        )
        # Some official packages are unpacked one level deeper under /home/pi.
        for pattern in (
            "/home/pi/speech*/Speech_Lib.py",
            "/home/pi/speech*/*/Speech_Lib.py",
            "/home/pi/*speech*/Speech_Lib/Speech_Lib.py",
        ):
            for path in Path("/").glob(pattern.lstrip("/")):
                candidates.append(path)
        unique: list[Path] = []
        seen: set[str] = set()
        for candidate in candidates:
            key = str(candidate)
            if key not in seen:
                seen.add(key)
                unique.append(candidate)
        return unique

    @classmethod
    def _load_class(cls):
        checked: list[str] = []
        for candidate in cls._candidate_paths():
            checked.append(str(candidate))
            if candidate.is_file() and candidate.name == "Speech_Lib.py":
                import_path = candidate.parent
            elif candidate.is_dir() and (candidate / "Speech_Lib.py").exists():
                import_path = candidate
            elif candidate.is_dir() and (candidate / "Speech_Lib" / "Speech_Lib.py").exists():
                import_path = candidate / "Speech_Lib"
            else:
                continue
            text = str(import_path)
            if text not in sys.path:
                sys.path.insert(0, text)
        try:
            module = importlib.import_module("Speech_Lib")
        except Exception as exc:
            short = ", ".join(checked[:8]) or "未配置搜索路径"
            raise ImportError(f"无法加载 Speech_Lib；已检查：{short}") from exc
        speech_class = getattr(module, "Speech", None)
        if speech_class is None:
            raise ImportError("Speech_Lib 中不存在 Speech 类")
        return speech_class

    def _close_speech(self) -> None:
        speech, self._speech = self._speech, None
        if speech is not None:
            try:
                speech.__del__()
            except Exception:
                pass
        state.update(voice_available=False)

    def _connect(self) -> bool:
        port = settings.voice_serial_port
        if port.startswith("/") and not Path(port).exists():
            raise FileNotFoundError(f"语音串口不存在：{port}")
        if port.startswith("/") and not os.access(port, os.R_OK | os.W_OK):
            raise PermissionError(f"语音串口无读写权限：{port}")
        speech_class = self._load_class()
        try:
            speech = speech_class(com=port)
        except TypeError:
            speech = speech_class()
        self._speech = speech
        self._last_connect_error = ""
        state.update(voice_available=True, voice_device=port, voice_error="")
        state.log(f"离线语音板已连接：{port}")
        return True

    def start(self) -> None:
        if not settings.voice_enabled or (self._thread and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="voice-input")
        self._thread.start()
        state.update(voice_device=settings.voice_serial_port)
        state.log("离线语音监听线程已启动；设备缺失时自动降级并重试")

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._close_speech()

    def _log_connect_error(self, exc: Exception) -> None:
        text = str(exc)
        state.update(voice_available=False, voice_error=text)
        if text != self._last_connect_error:
            self._last_connect_error = text
            state.log(f"离线语音板暂不可用：{text}；其他功能继续运行", level="warning")

    def _reply(self, value: int) -> None:
        # The current official demo replies only to IDs 0-4. This call stays in
        # the voice thread, so a slow board response cannot block line following.
        if value not in (0, 1, 2, 3, 4) or self._speech is None:
            return
        writer = getattr(self._speech, "void_write", None)
        if not callable(writer):
            return
        try:
            writer(value)
        except Exception as exc:
            state.log(f"语音板应答失败：{exc}", level="warning")

    def _loop(self) -> None:
        last_id = None
        last_time = 0.0
        while not self._stop.is_set():
            if self._speech is None:
                try:
                    self._connect()
                except Exception as exc:
                    self._log_connect_error(exc)
                    self._stop.wait(max(1.0, settings.voice_retry_s))
                    continue
            try:
                value = int(self._speech.speech_read())
            except (TypeError, ValueError):
                self._stop.wait(0.05)
                continue
            except Exception as exc:
                state.log(f"语音板读取失败，将自动重连：{exc}", level="warning")
                state.update(voice_error=str(exc))
                self._close_speech()
                self._stop.wait(max(1.0, settings.voice_retry_s))
                continue
            if value == 999:
                self._stop.wait(0.05)
                continue
            now = time.monotonic()
            if value == last_id and now - last_time < 0.45:
                self._stop.wait(0.03)
                continue
            last_id, last_time = value, now
            action = self.map_command(value)
            state.update(voice_last_id=value, voice_last_action=action)
            self._reply(value)
            if action == "log_only":
                state.log(f"收到语音命令 id={value}：按安全规则仅记录，不争抢电机")
                continue
            if action in {"wake", "unknown"}:
                state.log(f"收到语音命令 id={value}：{action}")
                continue
            state.log(f"收到离线语音命令：id={value} -> {action}")
            if self._callback:
                try:
                    self._callback(action, value)
                except Exception as exc:
                    state.log(f"处理语音命令失败：{exc}", level="warning")


voice_input = VoiceInput()
