# -*- coding: utf-8 -*-
"""
Yahboom 官方语音 Demo 适配层。

本文件不自行解析串口协议，也不学习 HEX。它直接使用小车官方 Demo 的：

    from Speech_Lib import Speech
    speech_read()
    void_write()

官方基础运动 Demo 中的命令号：
    0      唤醒/唤醒反馈
    1~3    停止
    4      前进
    5      后退
    6      左平移
    7      右平移
    8      左旋
    9      右旋
    999    当前没有新命令

在完整自动驾驶主程序中：
    4（“小车前进”/“Go ahead”）被映射为“启动自动驾驶”；
    1~3（“小车停止”/“Robot stop”）被映射为“立即安全停车”；
    5~9 为避免与巡线、避障抢夺电机控制，只记录并忽略。

安全原则：后台线程只调用 Speech_Lib 读写语音模块，不直接控制电机。
STOP 通过回调通知主线程，由主线程执行 safe_stop()。
"""

from __future__ import annotations

import importlib
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple


NO_COMMAND = 999

COMMAND_NAMES: Dict[int, str] = {
    0: "WAKE",
    1: "STOP",
    2: "STOP",
    3: "STOP",
    4: "START",
    5: "BACKWARD",
    6: "STRAFE_LEFT",
    7: "STRAFE_RIGHT",
    8: "ROTATE_LEFT",
    9: "ROTATE_RIGHT",
}

COMMAND_DESCRIPTIONS: Dict[int, str] = {
    0: "小雅小雅 / wake",
    1: "小车停止 / Robot stop",
    2: "停止类命令 2",
    3: "停止类命令 3",
    4: "小车前进 / Go ahead（启动自动驾驶）",
    5: "小车后退 / Back",
    6: "小车左转 / Turn left（官方 Demo 为左平移）",
    7: "小车右转 / Turn right（官方 Demo 为右平移）",
    8: "小车左旋 / Enter A mode",
    9: "小车右旋 / Enter B mode",
}

STOP_COMMAND_IDS = frozenset((1, 2, 3))
START_COMMAND_ID = 4


class SpeechLibraryError(RuntimeError):
    """找不到或无法加载 Yahboom 官方 Speech_Lib。"""


def _candidate_library_dirs() -> Iterable[Path]:
    env_dir = os.environ.get("YAHBOOM_SPEECH_LIB_DIR", "").strip()
    if env_dir:
        yield Path(env_dir).expanduser()

    for text in (
        "/home/pi/speech_py_install_v0.0.3/Speech_Lib",
        "/home/pi/project_demo/lib",
        "/home/pi/project_demo",
        "/home/pi/car",
        "/home/pi/software",
    ):
        yield Path(text)


def _load_speech_class():
    """优先加载系统官方库；找不到时在几个 Yahboom 常用目录中定位。"""
    checked = []

    for directory in _candidate_library_dirs():
        checked.append(str(directory))
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))

    try:
        module = importlib.import_module("Speech_Lib")
    except ModuleNotFoundError:
        # 某些镜像把 Speech_Lib.py 放在 project_demo 的子目录中。
        for root in (Path("/home/pi/project_demo"), Path("/home/pi/car")):
            if not root.is_dir():
                continue
            try:
                matches = list(root.rglob("Speech_Lib.py"))
            except Exception:
                matches = []
            for match in matches:
                parent = str(match.parent)
                checked.append(parent)
                if parent not in sys.path:
                    sys.path.insert(0, parent)
                try:
                    module = importlib.import_module("Speech_Lib")
                    break
                except ModuleNotFoundError:
                    continue
            else:
                continue
            break
        else:
            raise SpeechLibraryError(
                "找不到官方 Speech_Lib.py。已检查：\n  - "
                + "\n  - ".join(dict.fromkeys(checked))
                + "\n请先执行：find /home/pi -name 'Speech_Lib.py' 2>/dev/null\n"
                "若文件在其他目录，运行前设置：\n"
                "export YAHBOOM_SPEECH_LIB_DIR=/实际目录"
            )
    except Exception as exc:
        raise SpeechLibraryError(f"加载 Speech_Lib 失败：{exc}") from exc

    speech_class = getattr(module, "Speech", None)
    if speech_class is None:
        raise SpeechLibraryError("Speech_Lib 中没有找到 Speech 类。")
    return speech_class


class OfficialSpeechController:
    """使用官方 Speech_Lib 的后台命令接收器。"""

    def __init__(
        self,
        emergency_callback: Optional[Callable[[], None]] = None,
        poll_sec: float = 0.20,
        reconnect_sec: float = 1.0,
        dedup_sec: float = 0.35,
        debug: bool = True,
        reply_command_ids: Iterable[int] = (0, 1, 2, 3, 4),
    ) -> None:
        self._speech_class = _load_speech_class()
        self.emergency_callback = emergency_callback
        self.poll_sec = max(0.02, float(poll_sec))
        self.reconnect_sec = max(0.20, float(reconnect_sec))
        self.dedup_sec = max(0.0, float(dedup_sec))
        self.debug = bool(debug)
        self.reply_command_ids = frozenset(int(value) for value in reply_command_ids)

        self._queue: queue.Queue[Tuple[str, int, float]] = queue.Queue()
        self._shutdown = threading.Event()
        self._ready = threading.Event()
        self._emergency_latched = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._speech = None
        self._speech_lock = threading.Lock()
        self._last_emit: Dict[int, float] = {}
        self._ever_ready = False

        self.last_command_id = NO_COMMAND
        self.last_emergency_reason = "NONE"

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    @property
    def emergency_requested(self) -> bool:
        return self._emergency_latched.is_set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._shutdown.clear()
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="yahboom-official-speech-reader",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._shutdown.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._dispose_speech()
        self._ready.clear()

    def wait_until_ready(self, timeout_sec: float = 8.0) -> bool:
        return self._ready.wait(timeout=max(0.0, float(timeout_sec)))

    def next_command(
        self,
        timeout_sec: Optional[float] = None,
    ) -> Optional[Tuple[str, int]]:
        try:
            name, command_id, _timestamp = self._queue.get(timeout=timeout_sec)
            return name, command_id
        except queue.Empty:
            return None

    def clear_commands(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def clear_emergency_latch(self) -> None:
        self._emergency_latched.clear()
        self.last_emergency_reason = "NONE"

    def wait_for_start(self) -> bool:
        """
        等待官方“前进”命令号 4。

        模块自己的固件负责“小雅小雅”唤醒和唤醒超时，树莓派不再自行
        猜测唤醒字节或设置第二套 5 秒窗口。
        """
        print("语音待机：请说“小雅小雅”，模块回应后说“小车前进”。")
        print("英文固件可说：Go ahead。停止命令：小车停止 / Robot stop。")

        while not self._shutdown.is_set():
            item = self.next_command(timeout_sec=0.25)
            if item is None:
                continue

            name, command_id = item

            if command_id == 0:
                print("收到官方唤醒命令 0：模块已唤醒，请继续说“小车前进”。")
                continue

            if command_id in STOP_COMMAND_IDS:
                print(f"收到官方停止命令 {command_id}：小车保持停车。")
                continue

            if command_id == START_COMMAND_ID:
                self.clear_emergency_latch()
                self.clear_commands()
                print("收到官方前进命令 4：启动自动驾驶。")
                return True

            description = COMMAND_DESCRIPTIONS.get(command_id, "未知命令")
            print(
                f"收到官方命令 {command_id}（{description}），"
                "完整自动驾驶模式下为避免电机控制冲突，已忽略。"
            )

        return False

    def _safe_reply(self, command_id: int) -> None:
        if command_id not in self.reply_command_ids:
            return
        with self._speech_lock:
            speech = self._speech
        if speech is None:
            return
        try:
            speech.void_write(int(command_id))
        except Exception as exc:
            print(f"官方语音应答失败（命令 {command_id}）：{exc}")

    def _trigger_emergency(self, reason: str) -> None:
        if self._emergency_latched.is_set():
            return
        self.last_emergency_reason = str(reason)
        self._emergency_latched.set()
        if self.emergency_callback is not None:
            try:
                self.emergency_callback()
            except Exception as exc:
                print(f"语音 STOP 通知主线程失败：{exc}")

    def _emit(self, command_id: int) -> None:
        now = time.monotonic()
        last_time = self._last_emit.get(command_id, 0.0)
        if now - last_time < self.dedup_sec:
            return
        self._last_emit[command_id] = now

        name = COMMAND_NAMES.get(command_id, "UNKNOWN")
        self.last_command_id = command_id
        self._queue.put((name, command_id, now))

        if self.debug:
            description = COMMAND_DESCRIPTIONS.get(command_id, "未知命令")
            print(f"\n[OFFICIAL VOICE] id={command_id} name={name} | {description}")

        if command_id in STOP_COMMAND_IDS:
            self._trigger_emergency(f"OFFICIAL_STOP_{command_id}")

    def _dispose_speech(self) -> None:
        with self._speech_lock:
            speech = self._speech
            self._speech = None
        if speech is None:
            return
        destructor = getattr(speech, "__del__", None)
        if callable(destructor):
            try:
                destructor()
            except Exception:
                pass

    def _reader_loop(self) -> None:
        while not self._shutdown.is_set():
            try:
                speech = self._speech_class()
                with self._speech_lock:
                    self._speech = speech
                self._ready.set()
                self._ever_ready = True
                print("Yahboom 官方 Speech_Lib 已连接，开始监听语音命令。")

                while not self._shutdown.is_set():
                    command = speech.speech_read()
                    if command is None:
                        time.sleep(self.poll_sec)
                        continue

                    try:
                        command_id = int(command)
                    except (TypeError, ValueError):
                        if self.debug:
                            print(f"Speech_Lib 返回无法识别的值：{command!r}")
                        time.sleep(self.poll_sec)
                        continue

                    if command_id == NO_COMMAND:
                        time.sleep(self.poll_sec)
                        continue

                    # 与官方 Demo 一样，由 Speech_Lib 负责向模块写回答编号。
                    self._safe_reply(command_id)
                    self._emit(command_id)
                    time.sleep(self.poll_sec)

            except Exception as exc:
                was_ready = self._ready.is_set()
                self._ready.clear()
                self._dispose_speech()

                if self._shutdown.is_set():
                    break

                print(
                    f"Yahboom 官方语音库运行异常：{exc}；"
                    f"{self.reconnect_sec:.1f} 秒后重试。"
                )

                if self._ever_ready and was_ready:
                    self._trigger_emergency("OFFICIAL_VOICE_DISCONNECTED")

                time.sleep(self.reconnect_sec)

        self._ready.clear()
