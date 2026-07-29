from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path

from .config import settings
from .state import state


class LegacyAdapter:
    """Thin adapter around the hardware-control legacy source tree.

    All line tracking and obstacle manoeuvres are executed by functions imported
    from the original project. This module does not replace their algorithms.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._legacy = None
        self._backend = "not_loaded"
        self._mock_line = {"raw": 0, "L1": 1, "L2": 0, "R1": 0, "R2": 1}
        self._bypass_locked = False
        minimum = min(settings.patrol_speed_min, settings.patrol_speed_max)
        maximum = max(settings.patrol_speed_min, settings.patrol_speed_max)
        self._patrol_speed = max(minimum, min(maximum, settings.patrol_speed_default))
        state.update(
            patrol_speed=self._patrol_speed,
            patrol_speed_min=minimum,
            patrol_speed_max=maximum,
        )

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def real(self) -> bool:
        return self._backend == "legacy_car_core"

    def load(self) -> str:
        with self._lock:
            if self._backend != "not_loaded":
                return self._backend
            if settings.backend == "mock":
                self._backend = "mock"
                state.update(hardware_backend=self._backend)
                return self._backend
            try:
                root = settings.legacy_root
                paths = [
                    root,
                    root / "raspbot_stage1_line_ultrasonic_buzzer",
                    root / "traffic_light",
                    root / "traffic_sign",
                    root / "pedestrian",
                ]
                for path in reversed(paths):
                    text = str(path)
                    if text not in sys.path:
                        sys.path.insert(0, text)
                spec = importlib.util.spec_from_file_location("warehouse_legacy_car_core_main", root / "main.py")
                if spec is None or spec.loader is None:
                    raise RuntimeError("cannot load legacy main.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self._legacy = module
                self._backend = "legacy_car_core"
                module.DEBUG_PRINT = False
                module.reset_obstacle_bypass_lock()
                self._bypass_locked = False
                state.log("已加载 legacy 小车巡线与避障代码")
            except Exception as exc:
                if settings.backend == "legacy":
                    raise
                self._backend = "mock"
                state.log(f"原小车硬件库暂不可用，进入模拟模式：{exc}", level="warning")
            state.update(hardware_backend=self._backend)
            return self._backend

    def initialise(self) -> None:
        self.load()
        if not self.real:
            return
        module = self._legacy
        module.safe_stop()
        module.safe_buzzer_off()
        module.safe_ultrasonic_on()
        module.reset_line_tracker_state()
        module.reset_obstacle_bypass_lock()
        self._bypass_locked = False
        if module.CAMERA_SERVO_ENABLE and module.init_camera_servo is not None:
            try:
                module.init_camera_servo(
                    pan_id=module.CAMERA_SERVO_PAN_ID,
                    pan_angle=settings.camera_pan,
                    tilt_id=module.CAMERA_SERVO_TILT_ID,
                    tilt_angle=settings.camera_tilt,
                )
            except Exception as exc:
                state.log(f"摄像头云台初始化失败，继续运行：{exc}", level="warning")

    def read_line_state(self) -> dict:
        self.load()
        if self.real:
            return self._legacy.read_line_state()
        return dict(self._mock_line)

    def line_detected(self, line_state: dict | None = None) -> bool:
        self.load()
        if self.real:
            return bool(self._legacy.line_detected(line_state))
        return True

    def patrol_speed(self) -> int:
        with self._lock:
            return int(self._patrol_speed)

    def set_patrol_speed(self, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("巡线速度必须是整数")
        minimum = min(settings.patrol_speed_min, settings.patrol_speed_max)
        maximum = max(settings.patrol_speed_min, settings.patrol_speed_max)
        if value < minimum or value > maximum:
            raise ValueError(f"巡线速度范围必须为 {minimum}～{maximum}")
        with self._lock:
            self._patrol_speed = int(value)
        state.update(patrol_speed=int(value), patrol_speed_min=minimum, patrol_speed_max=maximum)
        return int(value)

    def line_step(self) -> None:
        self.load()
        if self.real:
            # Only normal line following uses the web-adjustable value. Turn,
            # obstacle and lost-line recovery speeds remain in their own paths.
            self._legacy.line_follow_step(speed=self.patrol_speed(), debug=False)
        else:
            time.sleep(0.015)

    def distance_mm(self) -> int:
        self.load()
        if self.real:
            return int(self._legacy.safe_read_distance())
        return 9999

    def stop(self) -> None:
        self.load()
        if self.real:
            try:
                self._legacy.safe_stop()
            except Exception:
                pass

    def obstacle_bypass_locked(self) -> bool:
        # V4 turn-bypass mode handles every ordinary obstacle the same way.
        return False

    def _run_timed_motion(self, move_func, speed: int, duration_s: float) -> None:
        """Refresh a legacy motor primitive for a fixed duration, then stop."""
        module = self._legacy
        deadline = time.monotonic() + max(0.0, float(duration_s))
        while time.monotonic() < deadline:
            move_func(int(speed))
            time.sleep(0.02)
        module.safe_stop()
        time.sleep(0.10)

    def _turn_rectangular_bypass(self) -> bool:
        """Simplified turn bypass with no second left turn.

        Path:
            right turn -> straight away from the obstacle -> left turn to
            restore the original heading -> straight past the obstacle ->
            immediately hand control back to the original line follower.

        The former extra sequence (second left turn, forward line search and
        final right turn) is intentionally removed because the real car has
        already returned to the black line after the first left correction.
        """
        module = self._legacy
        module.safe_buzzer_off()
        module.safe_stop()
        time.sleep(0.20)

        try:
            state.log("转向避障 1/4：右转离开原路线")
            self._run_timed_motion(
                module.turn_right,
                settings.obstacle_turn_speed,
                settings.obstacle_right_turn_s,
            )

            state.log("转向避障 2/4：直行向右侧让开障碍")
            self._run_timed_motion(
                module.forward,
                settings.obstacle_shift_speed,
                settings.obstacle_shift_s,
            )

            state.log("转向避障 3/4：左转一次恢复原前进方向")
            self._run_timed_motion(
                module.turn_left,
                settings.obstacle_turn_speed,
                settings.obstacle_left_turn_s,
            )

            state.log("转向避障 4/4：直行越过障碍，随后直接恢复原巡线")
            self._run_timed_motion(
                module.forward,
                settings.obstacle_pass_speed,
                settings.obstacle_pass_s,
            )

            # Do not execute another left turn, line-search drive or final
            # right turn. Reset only the software state and let the legacy
            # original line-following loop take over on the next cycle.
            try:
                module.reset_line_tracker_state()
            except Exception:
                pass
            module.safe_stop()
            state.log("转向避障完成：已删除第二次左转，立即交还 legacy 原巡线")
            return True
        except Exception as exc:
            module.safe_stop()
            state.log(f"转向避障异常，小车已停车：{exc}", level="error")
            return False

    def handle_obstacle(self, camera_proxy=None) -> tuple[bool, str]:
        """Use turn/straight/turn rectangular bypass for every obstacle."""
        self.load()
        if not self.real:
            time.sleep(0.2)
            return True, "mock_turn_rectangular_bypass"
        ok = self._turn_rectangular_bypass()
        return ok, "turn_rectangular_bypass" if ok else "turn_rectangular_bypass_failed"

    def recover_line(self) -> bool:
        self.load()
        if not self.real:
            time.sleep(0.2)
            return True
        return bool(self._legacy.search_line_by_head_swing(timeout_sec=self._legacy.POST_BYPASS_SWEEP_TIMEOUT_SEC))

    def _uturn_line_found(self) -> bool:
        module = self._legacy
        try:
            if not module.line_detected():
                return False
            module.safe_stop()
            center = getattr(module, "center_on_line", None)
            if callable(center):
                center()
            return True
        except Exception:
            return False

    def _recover_after_uturn(self) -> bool:
        """Small U-turn-only bidirectional recovery, starting against overshoot."""
        module = self._legacy
        if self._uturn_line_found():
            return True

        forward_deadline = time.monotonic() + max(0.0, settings.uturn_forward_search_s)
        while time.monotonic() < forward_deadline:
            if self._uturn_line_found():
                return True
            module.forward(settings.uturn_speed)
            time.sleep(0.02)
        module.safe_stop()
        time.sleep(0.05)

        start = time.monotonic()
        pulse = max(0.04, settings.uturn_recovery_pulse_s)
        # The timed U-turn rotates left. Search right first to cancel residual
        # over-rotation, then scan left/right in short bounded pulses.
        moves = (module.turn_right, module.turn_left)
        sweep = 0
        while time.monotonic() - start < max(0.2, settings.uturn_recovery_timeout_s):
            move = moves[sweep % 2]
            duration = pulse * min(1.8, 1.0 + 0.12 * (sweep // 2))
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                if self._uturn_line_found():
                    return True
                move(settings.uturn_speed)
                time.sleep(0.02)
            module.safe_stop()
            time.sleep(0.04)
            sweep += 1
        module.safe_stop()
        return False

    def uturn(self) -> bool:
        self.load()
        if not self.real:
            time.sleep(0.15)
            return True
        module = self._legacy
        try:
            pause = getattr(module, "obstacle_pause", None)
            if callable(pause):
                pause()
            module.safe_buzzer_off()
            module.safe_stop()
            time.sleep(0.15)
            state.log(
                f"掉头开始：专用速度 {settings.uturn_speed}，"
                f"定时 {settings.uturn_turn_s:.2f}s"
            )
            self._run_timed_motion(module.turn_left, settings.uturn_speed, settings.uturn_turn_s)
            module.safe_stop()
            time.sleep(max(0.0, settings.uturn_settle_s))
            ok = self._recover_after_uturn()
            if ok:
                resume = getattr(module, "obstacle_resume", None)
                if callable(resume):
                    resume()
                module.rgb_green()
                state.log("掉头完成：已通过专用双向小幅找线恢复黑线")
            else:
                module.safe_stop()
                state.log("掉头专用找线超时，小车已停车", level="error")
            return bool(ok)
        except Exception as exc:
            try:
                module.safe_stop()
            except Exception:
                pass
            state.log(f"掉头动作异常，小车已停车：{exc}", level="error")
            return False

    def beep(self, enabled: bool) -> None:
        self.load()
        if not self.real:
            return
        try:
            (self._legacy.buzzer_on if enabled else self._legacy.buzzer_off)()
        except Exception:
            pass

    def _set_one_led(self, number: int, colour: str) -> None:
        if not self.real:
            return
        bot = self._legacy.bot
        codes = {"red": 0, "green": 1, "blue": 2, "yellow": 3}
        rgb = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0), "off": (0, 0, 0)}
        try:
            if colour == "off":
                bot.Ctrl_WQ2812_Alone(number, 0, 0)
            else:
                bot.Ctrl_WQ2812_Alone(number, 1, codes[colour])
            return
        except Exception:
            pass
        fallback = getattr(bot, "Ctrl_WQ2812_brightness_Alone", None)
        if fallback:
            try:
                fallback(number, *rgb[colour])
            except Exception:
                pass

    def set_alarm_lights(self, kind: str, phase: int, enabled: bool = True) -> None:
        self.load()
        if not self.real:
            return
        left, right = (("red", "yellow") if kind == "fire" else ("blue", "green"))
        if phase % 2:
            left, right = right, left
        if not enabled:
            left = right = "off"
        for number in range(1, 6):
            self._set_one_led(number, left)
        for number in range(6, 11):
            self._set_one_led(number, right)

    def set_patrol_light(self) -> None:
        self.load()
        if self.real:
            try:
                self._legacy.rgb_green()
            except Exception:
                pass

    def lights_off(self) -> None:
        self.load()
        if self.real:
            try:
                self._legacy.rgb_off()
            except Exception:
                self.set_alarm_lights("fire", 0, enabled=False)

    def cleanup(self) -> None:
        self.stop()
        self.beep(False)
        self.lights_off()
        if self.real:
            try:
                self._legacy.cleanup()
            except Exception:
                pass


legacy = LegacyAdapter()
