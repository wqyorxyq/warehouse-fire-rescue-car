from __future__ import annotations

from collections import deque
import threading
import time

from .audio_alarm import alarm, audio
from .camera import camera
from .config import settings
from .face_detector import face_detector
from .fire_detector import fire_detector
from .landmark_detector import landmark_detector
from .legacy_adapter import legacy
from .recent_tracker import recent_tracker
from .sound_response import sound_listener
from .state import state
from .voice_input import voice_input


class RescueController:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._manual_fire = threading.Event()
        self._manual_person = threading.Event()
        self._person_arrived = threading.Event()
        self._pending_landmark_pauses: deque[dict] = deque()
        self._last_landmark_event: dict | None = None
        self._last_landmark_scan: dict | None = None
        self._rescue_transition_active = False
        self._fire_active = False
        self._fire_event_armed = True
        self._fire_clear_count = 0
        self._face_event_armed = True
        self._face_clear_count = 0
        self._direction = 1
        self._object_armed = True
        self._object_trigger = 0
        self._object_clear = 0
        self._ignore_object_until = 0.0
        self._ignore_line_recovery_until = 0.0
        self._last_drive_step_time: float | None = None
        camera.set_landmark_callback(self.on_landmark)
        camera.set_landmark_scan_callback(self.on_landmark_scan)
        voice_input.set_callback(self.on_voice)
        sound_listener.set_callback(self.on_sound_response)

    def active(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def obstacle_avoidance_enabled(self) -> bool:
        return bool(state.snapshot().get("obstacle_avoidance_enabled", True))

    def patrol_speed(self) -> int:
        return legacy.patrol_speed()

    def set_patrol_speed(self, value: int) -> dict:
        speed = legacy.set_patrol_speed(value)
        state.log(f"正常巡线速度已设置为 {speed}；掉头、避障和找线速度保持不变")
        return state.snapshot()

    def set_obstacle_avoidance(self, enabled: bool) -> dict:
        enabled = bool(enabled)
        with self._lock:
            previous = self.obstacle_avoidance_enabled()
            state.update(obstacle_avoidance_enabled=enabled)
            if not enabled:
                # 清除已经累计的三帧触发，重新开启时不会执行旧障碍事件。
                self._reset_obstacle_gate()
        if enabled != previous:
            if enabled:
                state.log("网页已开启超声波避障：巡线遇到近距离障碍物时执行绕行")
            else:
                state.log(
                    "网页已关闭超声波避障：保留距离显示，只巡线，不执行绕行",
                    level="warning",
                )
        else:
            state.log(f"超声波避障已经是{'开启' if enabled else '关闭'}状态")
        return state.snapshot()

    def start_services(self) -> None:
        camera.start()
        voice_input.start()
        sound_listener.start()

    def start_patrol(self) -> dict:
        with self._lock:
            if self.active():
                return state.snapshot()
            self.start_services()
            legacy.initialise()
            self._stop.clear()
            self._manual_fire.clear()
            self._manual_person.clear()
            self._person_arrived.clear()
            self._pending_landmark_pauses.clear()
            self._last_landmark_event = None
            self._last_landmark_scan = None
            self._rescue_transition_active = False
            self._fire_active = False
            self._fire_event_armed = True
            self._fire_clear_count = 0
            self._face_event_armed = True
            self._face_clear_count = 0
            self._direction = 1
            self._reset_obstacle_gate()
            self._ignore_line_recovery_until = 0.0
            self._last_drive_step_time = None
            fire_detector.reset()
            face_detector.reset()
            landmark_detector.reset()
            recent_tracker.reset()
            self._thread = threading.Thread(target=self._run, daemon=True, name="rescue-controller")
            self._thread.start()
        legacy.set_patrol_light()
        state.update(
            mode="waiting_for_line",
            running=True,
            fire_patrol_active=False,
            drive_direction=1,
            rescue_target=None,
            rescue_direction=None,
            rescue_phase="idle",
            rescue_failure_reason="",
            rescue_turn_requested=False,
            rescue_turn_completed=False,
            rescue_arrival_armed=False,
            rescue_absent_scans=0,
            waiting_person_arrival=False,
            patrol_speed=legacy.patrol_speed(),
        )
        state.log("自动巡检已启动：不使用累计地图，按最近经过的安全标识工作")
        return state.snapshot()

    def emergency_stop(self, reason: str = "web") -> dict:
        self._stop.set()
        self._person_arrived.set()
        legacy.stop()
        alarm.stop()
        sound_listener.arm(False)
        state.update(mode="emergency_stop", running=False, waiting_person_arrival=False)
        state.log(f"紧急停止：{reason}", level="warning")
        return state.snapshot()

    def stop(self) -> dict:
        self._stop.set()
        self._person_arrived.set()
        thread, self._thread = self._thread, None
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        legacy.stop()
        alarm.stop()
        sound_listener.arm(False)
        state.update(mode="idle", running=False, fire_patrol_active=False, waiting_person_arrival=False)
        state.log("自动巡检已停止")
        return state.snapshot()

    def reset(self) -> dict:
        self.stop()
        fire_detector.reset()
        face_detector.reset()
        landmark_detector.reset()
        recent_tracker.reset()
        self._manual_fire.clear()
        self._manual_person.clear()
        self._person_arrived.clear()
        self._fire_active = False
        self._rescue_transition_active = False
        self._last_landmark_event = None
        self._last_landmark_scan = None
        self._direction = 1
        state.update(
            fire_detected=False,
            fire_latched=False,
            fire_patrol_active=False,
            face_detected=False,
            drive_direction=1,
            rescue_target=None,
            rescue_direction=None,
            rescue_phase="idle",
            rescue_failure_reason="",
            rescue_turn_requested=False,
            rescue_turn_completed=False,
            rescue_arrival_armed=False,
            rescue_absent_scans=0,
            waiting_person_arrival=False,
        )
        state.log("系统状态已复位")
        return state.snapshot()

    def trigger_fire(self) -> dict:
        self._manual_fire.set()
        state.log("已触发网页火灾测试")
        return state.snapshot()

    def trigger_person(self) -> dict:
        self._manual_person.set()
        state.log("已触发网页模拟有人")
        return state.snapshot()

    def confirm_person_arrived(self) -> dict:
        snapshot = state.snapshot()
        if snapshot.get("mode") != "rescue_arrived_wait":
            state.log("当前未处于等待人员到达状态，恢复按钮未执行", level="warning")
            return {**state.snapshot(), "action_accepted": False}
        self._person_arrived.set()
        state.log("网页已确认人员到达，准备恢复巡检")
        return {**state.snapshot(), "action_accepted": True}

    def _queue_person_response(self, source: str) -> bool:
        snapshot = state.snapshot()
        with self._lock:
            allowed = (
                self._fire_active
                and not self._rescue_transition_active
                and snapshot.get("mode") not in {
                    "rescue_guiding",
                    "rescue_arrived_wait",
                    "resuming_patrol",
                    "emergency_stop",
                }
            )
            if allowed:
                self._manual_person.set()
        if allowed:
            state.log(f"已接收人员响应（{source}），等待控制主循环进入救援引导")
        else:
            state.log(f"人员响应（{source}）未进入救援：当前无有效火警或正在转换状态", level="warning")
        return allowed

    def on_voice(self, action: str, command_id: int) -> None:
        if action == "start":
            self.start_patrol()
        elif action == "stop":
            self.emergency_stop(f"voice_id_{command_id}")
        elif action == "person_response":
            self._queue_person_response(f"voice_id_{command_id}")

    def on_sound_response(self) -> None:
        self._queue_person_response("microphone")

    def on_landmark_scan(self, result: dict) -> None:
        scan = dict(result)
        scan.setdefault("scan_time", time.monotonic())
        with self._lock:
            self._last_landmark_scan = scan

    def on_landmark(self, result: dict) -> None:
        label = result.get("label")
        kind = result.get("kind")
        if not label or not kind:
            return
        mode = state.snapshot().get("mode")
        active_modes = {"patrol", "fire_patrol", "recording_event", "legacy_obstacle", "rescue_guiding"}
        if mode not in active_modes:
            return
        event = recent_tracker.record(
            label,
            kind,
            source="camera",
            score=result.get("score", 0.0),
        )
        event["event_time"] = time.monotonic()
        with self._lock:
            self._last_landmark_event = event
            self._pending_landmark_pauses.append(event)
        if kind in {"safety_exit", "extinguisher"}:
            state.log(f"经过安全标识：{label}；它现在是最近目标")
        else:
            state.log(f"经过路标：{label}，已记录")

    def _wait_for_line(self) -> bool:
        stable = 0
        state.update(mode="waiting_for_line")
        while not self._stop.is_set():
            legacy.stop()
            try:
                line = legacy.read_line_state()
                stable = stable + 1 if legacy.line_detected(line) else 0
                state.update(line_state=line)
            except Exception as exc:
                stable = 0
                state.log(f"巡线传感器读取异常：{exc}", level="warning")
            if stable >= 3:
                legacy.set_patrol_light()
                state.log("已稳定检测到黑线，开始巡检")
                return True
            self._stop.wait(0.05)
        return False

    def _reset_obstacle_gate(self) -> None:
        self._object_armed = True
        self._object_trigger = 0
        self._object_clear = 0
        self._ignore_object_until = 0.0

    def _check_obstacle(self, distance: int) -> bool:
        now = time.monotonic()
        if not self._object_armed:
            if now >= self._ignore_object_until and distance >= 260:
                self._object_clear += 1
            else:
                self._object_clear = 0
            if self._object_clear >= 3:
                self._object_armed = True
                self._object_clear = 0
        valid = self._object_armed and now >= self._ignore_object_until and 0 < distance <= 200
        self._object_trigger = self._object_trigger + 1 if valid else 0
        return self._object_trigger >= 3

    def _handle_obstacle(self) -> bool:
        self._object_trigger = 0
        self._object_armed = False
        self._object_clear = 0
        legacy.stop()
        state.update(mode="legacy_obstacle")
        state.log("检测到前方物体：右转→直行→左转回正→直行越障；不再执行第二次左转")
        ok, reason = legacy.handle_obstacle(camera)
        if not ok:
            state.log(f"转向避障失败：{reason}", level="error")
            return False
        now = time.monotonic()
        self._ignore_object_until = now + 2.0
        self._ignore_line_recovery_until = now + 2.5
        state.log(f"转向避障完成：{reason}；2.5 秒内禁止外层摆头找线")
        return True

    def _line_drive_step(self, mode: str) -> bool:
        self._last_drive_step_time = time.monotonic()
        try:
            line = legacy.read_line_state()
            distance = legacy.distance_mm()
            state.update(
                line_state=line,
                distance_mm=distance,
                mode=mode,
                running=True,
                drive_direction=self._direction,
            )
        except Exception as exc:
            state.log(f"读取原巡线/超声波数据失败：{exc}", level="error")
            return False
        if self.obstacle_avoidance_enabled():
            if self._check_obstacle(distance):
                ok = self._handle_obstacle()
                self._last_drive_step_time = time.monotonic()
                return ok
        else:
            # 关闭避障时仍读取距离供网页显示，但绝不进入绕行动作。
            self._object_trigger = 0
            self._object_clear = 0
        legacy.line_step()
        return True

    def _pause_for_record(self, event: dict, resume_mode: str) -> bool:
        # 火焰、人脸或路标识别优先于当前控制周期中的新避障触发。
        # 清除旧的三帧计数，避免识别停车结束后立刻执行陈旧避障。
        self._object_trigger = 0
        self._object_clear = 0
        self._ignore_object_until = max(
            self._ignore_object_until,
            time.monotonic() + max(0.0, settings.record_pause_s) + 0.35,
        )
        legacy.stop()
        self._last_drive_step_time = None
        state.update(
            mode="recording_event",
            running=False,
            record_pause_active=True,
            latest_record=event,
        )
        state.log(f"短暂停车记录：{event.get('kind')} / {event.get('label')}")
        if self._stop.wait(max(0.0, settings.record_pause_s)):
            return False
        state.update(mode=resume_mode, running=True, record_pause_active=False)
        return True

    def _process_landmark_pause(self, resume_mode: str) -> bool:
        with self._lock:
            event = self._pending_landmark_pauses.popleft() if self._pending_landmark_pauses else None
        if event is None:
            return True
        return self._pause_for_record(event, resume_mode)

    def _record_fire(self, source: str) -> bool:
        event = recent_tracker.record("dynamic_fire", "fire", source=source, score=state.snapshot().get("fire_score", 0))
        return self._pause_for_record(event, "fire_patrol")

    def _start_fire_patrol(self, source: str) -> None:
        self._fire_active = True
        alarm.start("fire")
        sound_listener.arm(True)
        self._manual_person.clear()
        state.update(
            mode="fire_patrol",
            running=True,
            fire_patrol_active=True,
            rescue_target=None,
            rescue_direction=None,
        )
        state.log(f"确认动态火焰（{source}）：继续巡检，并持续报警询问有没有人")

    def _record_person(self, source_name: str) -> bool:
        event = recent_tracker.record("person_detected", "person", source=source_name)
        resume_mode = "fire_patrol" if self._fire_active else "patrol"
        return self._pause_for_record(event, resume_mode)

    def _prepare_target(self) -> dict:
        latest = recent_tracker.latest_safe()
        if latest:
            return {
                **latest,
                "direction": -self._direction,
                "direction_name": "back_to_latest_passed",
                "selection_rule": "latest_passed_safe_landmark",
            }
        return {
            "label": "first_safe_target_ahead",
            "kind": "fallback",
            "direction": self._direction,
            "direction_name": "forward_until_first_safe_target",
            "selection_rule": "no_previous_safe_landmark",
        }

    @staticmethod
    def _target_event_matches(target: dict, event: dict | None) -> bool:
        if not event:
            return False
        if target.get("label") == "first_safe_target_ahead":
            return event.get("kind") in {"safety_exit", "extinguisher"}
        return event.get("label") == target.get("label")

    def _target_reached(self, target: dict, armed_at: float | None) -> bool:
        if armed_at is None:
            return False
        with self._lock:
            event = self._last_landmark_event
        if not event or event.get("event_time", 0) < armed_at:
            return False
        return self._target_event_matches(target, event)

    def _advance_arrival_gate(
        self,
        target: dict,
        started: float,
        scan: dict | None,
        last_scan_index: int,
        absent_scans: int,
        armed_at: float | None,
        *,
        now: float | None = None,
    ) -> tuple[int, int, float | None, bool]:
        """Advance the lightweight "leave then reappear" arrival gate."""
        current = time.monotonic() if now is None else float(now)
        newly_armed = False
        scan_index = int((scan or {}).get("scan_index", 0) or 0)
        if scan_index and scan_index != last_scan_index:
            last_scan_index = scan_index
            if float((scan or {}).get("scan_time", 0.0) or 0.0) >= started:
                if target.get("label") != "first_safe_target_ahead" and armed_at is None:
                    if (scan or {}).get("label") == target.get("label"):
                        absent_scans = 0
                    else:
                        absent_scans += 1
        elapsed = current - started
        if armed_at is None and elapsed >= max(0.0, settings.rescue_min_travel_s):
            if target.get("label") == "first_safe_target_ahead":
                armed_at = current
                newly_armed = True
            elif absent_scans >= max(1, settings.rescue_target_absent_scans):
                armed_at = current
                newly_armed = True
        return last_scan_index, absent_scans, armed_at, newly_armed

    def _set_direction(self, direction: int) -> None:
        self._direction = 1 if direction >= 0 else -1
        state.update(drive_direction=self._direction)

    def _guide_person(self, source_name: str) -> bool:
        legacy.stop()
        sound_listener.arm(False)
        alarm.switch("rescue")
        target = self._prepare_target()
        resume_direction = self._direction
        desired_direction = int(target.get("direction", self._direction))
        state.update(
            mode="rescue_guiding",
            running=True,
            rescue_target=target,
            rescue_direction=target.get("direction_name"),
            rescue_phase="preparing",
            rescue_failure_reason="",
            rescue_turn_requested=False,
            rescue_turn_completed=False,
            rescue_arrival_armed=False,
            rescue_absent_scans=0,
        )
        state.log(
            f"已检测到人员（{source_name}）：读取引导目标 {target.get('label')}，"
            f"规则={target.get('selection_rule')}"
        )
        if target.get("label") == "first_safe_target_ahead":
            state.update(rescue_phase="forward_search")
            state.log("无最近安全目标，保持当前方向继续向前寻找安全出口或灭火器")
        elif desired_direction != self._direction:
            state.update(rescue_phase="turning", rescue_turn_requested=True)
            state.log("已读取最近安全目标，准备执行一次 180° 掉头")
            if not legacy.uturn():
                with self._lock:
                    self._rescue_transition_active = False
                state.update(
                    rescue_phase="failed",
                    rescue_failure_reason="uturn_line_recovery_failed",
                    running=False,
                )
                state.log("掉头后未找回黑线，无法继续引导", level="error")
                return False
            self._set_direction(desired_direction)
            self._last_drive_step_time = None
            state.update(rescue_turn_completed=True, rescue_phase="leaving_previous_target")
            state.log("掉头完成，开始反向巡线；等待原目标先离开画面")
        else:
            state.update(rescue_phase="searching_target")
            state.log("引导方向无需掉头，继续沿当前方向寻找目标")

        # Preserve the existing cooldown so a sign still visible immediately
        # after the turn cannot be emitted again as a false arrival.
        landmark_detector.reset(keep_cooldown=True)
        started = time.monotonic()
        with self._lock:
            self._last_landmark_event = None
            self._last_landmark_scan = None
            self._pending_landmark_pauses.clear()
        last_scan_index = 0
        absent_scans = 0
        armed_at: float | None = None
        while not self._stop.is_set():
            with self._lock:
                scan = None if self._last_landmark_scan is None else dict(self._last_landmark_scan)
            last_scan_index, absent_scans, armed_at, newly_armed = self._advance_arrival_gate(
                target,
                started,
                scan,
                last_scan_index,
                absent_scans,
                armed_at,
            )
            state.update(
                rescue_absent_scans=absent_scans,
                rescue_arrival_armed=armed_at is not None,
            )
            if newly_armed:
                state.update(rescue_phase="searching_target")
                if target.get("label") == "first_safe_target_ahead":
                    state.log("已达到最短引导行驶时间，开始接受前方首个安全目标")
                else:
                    state.log("原安全目标已连续离开画面，开始等待同一目标重新出现")
            if self._target_reached(target, armed_at):
                with self._lock:
                    event = None if self._last_landmark_event is None else dict(self._last_landmark_event)
                    self._pending_landmark_pauses.clear()
                arrival_target = target
                if target.get("label") == "first_safe_target_ahead" and event:
                    arrival_target = {
                        **target,
                        "label": event.get("label"),
                        "kind": event.get("kind"),
                        "resolved_from_fallback": True,
                    }
                    state.update(rescue_target=arrival_target)
                state.update(rescue_phase="target_reidentified")
                state.log(f"已重新识别引导目标：{arrival_target.get('label')}")
                return self._arrive_and_wait(arrival_target, resume_direction)
            if not self._process_landmark_pause("rescue_guiding"):
                with self._lock:
                    self._rescue_transition_active = False
                return False
            timeout = settings.target_arrival_timeout_s
            if timeout > 0 and time.monotonic() - started >= timeout:
                legacy.stop()
                alarm.stop()
                with self._lock:
                    self._rescue_transition_active = False
                state.update(
                    mode="rescue_timeout",
                    running=False,
                    rescue_phase="failed",
                    rescue_failure_reason="target_reidentification_timeout",
                )
                state.log("引导超时仍未重新识别到目标标识，小车已安全停车", level="error")
                return False
            if not self._line_drive_step("rescue_guiding"):
                with self._lock:
                    self._rescue_transition_active = False
                state.update(
                    rescue_phase="failed",
                    rescue_failure_reason="line_drive_failed",
                    running=False,
                )
                return False
            self._stop.wait(0.01)
        with self._lock:
            self._rescue_transition_active = False
        return False

    def _arrive_and_wait(self, target: dict, resume_direction: int) -> bool:
        legacy.stop()
        alarm.stop()
        legacy.set_alarm_lights("rescue", 0, enabled=True)
        audio.play("arrival_safe.wav")
        self._person_arrived.clear()
        state.update(
            mode="rescue_arrived_wait",
            running=False,
            waiting_person_arrival=True,
            rescue_target=target,
            rescue_phase="arrived_wait",
            rescue_failure_reason="",
        )
        state.log(
            f"已到达 {target.get('label')}：等待人员到达后，点击网页“人员已到达，恢复巡检”"
        )
        while not self._stop.is_set() and not self._person_arrived.wait(0.1):
            pass
        if self._stop.is_set():
            with self._lock:
                self._rescue_transition_active = False
            return False

        state.update(mode="resuming_patrol", waiting_person_arrival=False, rescue_phase="resuming_patrol")
        if self._direction != resume_direction:
            state.log("人员到达，调用掉头专用动作恢复原巡检方向")
            if not legacy.uturn():
                with self._lock:
                    self._rescue_transition_active = False
                state.log("恢复巡检方向时掉头失败，小车保持停车", level="error")
                state.update(
                    mode="resume_failed",
                    running=False,
                    rescue_phase="failed",
                    rescue_failure_reason="resume_uturn_failed",
                )
                return False
            self._set_direction(resume_direction)
        else:
            state.log("人员到达，当前方向就是原巡检方向，直接恢复巡检")

        legacy.set_patrol_light()
        self._fire_active = False
        self._fire_event_armed = False
        self._fire_clear_count = 0
        self._manual_person.clear()
        self._person_arrived.clear()
        self._last_drive_step_time = None
        with self._lock:
            self._rescue_transition_active = False
        state.update(
            mode="patrol",
            running=True,
            fire_patrol_active=False,
            rescue_target=None,
            rescue_direction=None,
            rescue_phase="completed",
            rescue_failure_reason="",
            rescue_turn_requested=False,
            rescue_turn_completed=False,
            rescue_arrival_armed=False,
            rescue_absent_scans=0,
            waiting_person_arrival=False,
        )
        state.log("人员已安全到达，恢复正常巡检")
        return True

    def _update_fire_rearm(self, fire_now: bool) -> None:
        if fire_now:
            self._fire_clear_count = 0
            return
        self._fire_clear_count += 1
        if self._fire_clear_count >= max(3, settings.fire_rearm_clear_frames):
            self._fire_event_armed = True
            self._fire_clear_count = 0

    def _update_face_rearm(self, face_now: bool) -> None:
        if face_now:
            self._face_clear_count = 0
            return
        self._face_clear_count += 1
        if self._face_clear_count >= max(3, settings.face_lost_frames):
            self._face_event_armed = True
            self._face_clear_count = 0

    def _run(self) -> None:
        last_line_seen = time.monotonic()
        try:
            if not self._wait_for_line():
                return
            state.update(mode="patrol")
            while not self._stop.is_set():
                mode = "fire_patrol" if self._fire_active else "patrol"
                if not self._process_landmark_pause(mode):
                    break

                snapshot = state.snapshot()
                fire_now = bool(snapshot.get("fire_detected"))
                manual_fire = self._manual_fire.is_set()
                if manual_fire:
                    self._manual_fire.clear()
                if manual_fire or (fire_now and self._fire_event_armed):
                    self._fire_event_armed = False
                    if not self._record_fire("web" if manual_fire else "camera"):
                        break
                    if not self._fire_active:
                        self._start_fire_patrol("web" if manual_fire else "camera")
                    else:
                        state.log("巡检中又经过一个火焰点：已停车记录，继续报警询问")
                    continue
                self._update_fire_rearm(fire_now)

                snapshot = state.snapshot()
                face_now = bool(snapshot.get("face_detected"))
                manual_person = self._manual_person.is_set()
                if manual_person:
                    self._manual_person.clear()
                new_person_event = manual_person or (face_now and self._face_event_armed)
                if new_person_event:
                    self._face_event_armed = False
                    source_name = "web_or_voice" if manual_person else "face"
                    if self._fire_active:
                        with self._lock:
                            if self._rescue_transition_active:
                                continue
                            self._rescue_transition_active = True
                    if not self._record_person(source_name):
                        with self._lock:
                            self._rescue_transition_active = False
                        break
                    if self._fire_active:
                        state.log("人员事件已进入救援转换；本次只允许执行一次引导掉头")
                        if not self._guide_person(source_name):
                            break
                        continue
                    state.log("巡检中经过人员标识：已停车记录；当前没有火警，继续巡检")
                    continue
                self._update_face_rearm(face_now)

                try:
                    line = legacy.read_line_state()
                    has_line = legacy.line_detected(line)
                except Exception:
                    line, has_line = {}, False
                now = time.monotonic()
                if has_line:
                    last_line_seen = now
                elif now < self._ignore_line_recovery_until:
                    # After the bypass, the next control cycle must go straight
                    # back to line following. Do not trigger another turn/search.
                    last_line_seen = now
                elif now - last_line_seen >= 4.0:
                    legacy.stop()
                    state.log("连续 4 秒未检测到黑线，调用 legacy 车头摆动找线")
                    if not legacy.recover_line():
                        state.log("8 秒仍未找回黑线，小车停车", level="error")
                        break
                    last_line_seen = time.monotonic()

                if not self._line_drive_step(mode):
                    break
                self._stop.wait(0.01)
        except Exception as exc:
            state.log(f"自动巡检主循环异常：{exc}", level="error")
        finally:
            legacy.stop()
            alarm.stop()
            sound_listener.arm(False)
            state.update(running=False, waiting_person_arrival=False)
            if state.snapshot().get("mode") not in {"emergency_stop", "rescue_timeout", "resume_failed"}:
                state.update(mode="idle", fire_patrol_active=False)


controller = RescueController()
