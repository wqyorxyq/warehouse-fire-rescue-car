# -*- coding: utf-8 -*-
"""
Raspbot V2 完整整合程序

核心流程：
    等待黑线
    → 正常巡线
    → 超声波连续检测到前方 20 cm 内有物体
    → 立即停车
    → 摄像头判断前方物体是否为交通标识/红绿灯/注意行人标识
        ├─ 是：执行对应动作
        └─ 否：右平移 → 向前越障 → 左平移寻找黑线 → 巡线回正
    → 动作后黑线不稳定或连续 4 秒无黑线时，左右摆动车头 8 秒寻找，失败再停车

红灯逻辑：
    识别到红灯后持续停车；
    只有连续多帧明确识别为 green，才会等待 1 秒并恢复运行。
    red、none 或其他结果都会清空绿灯确认计数。

运行：
    cd /home/pi/warehouse-fire-rescue-car
    python3 -m py_compile main.py
    python3 -u main.py
"""

import os
import signal
import sys
import time
import traceback

try:
    import cv2
except Exception as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None


# ============================================================
# 0. 路径与模块导入
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAR_CODE_DIR = os.path.join(
    BASE_DIR,
    "raspbot_stage1_line_ultrasonic_buzzer",
)
TRAFFIC_LIGHT_DIR = os.path.join(BASE_DIR, "traffic_light")
TRAFFIC_SIGN_DIR = os.path.join(BASE_DIR, "traffic_sign")
PEDESTRIAN_DIR = os.path.join(BASE_DIR, "pedestrian")

for _path in (
    BASE_DIR,
    CAR_CODE_DIR,
    TRAFFIC_LIGHT_DIR,
    TRAFFIC_SIGN_DIR,
    PEDESTRIAN_DIR,
):
    if _path not in sys.path:
        sys.path.insert(0, _path)


from config import SPEED, BLACK  # noqa: E402
from hardware import (  # noqa: E402
    bot,
    safe_stop,
    cleanup,
    forward,
    turn_left,
    turn_right,
)
from line_tracker import (  # noqa: E402
    line_follow_step,
    read_line_state,
    reset_line_tracker_state,
)
from ultrasonic_sensor import (  # noqa: E402
    ultrasonic_on,
    ultrasonic_off,
    read_distance_mm,
)
from buzzer import buzzer_on, buzzer_off  # noqa: E402
from traffic_light_detector import (  # noqa: E402
    detect_traffic_light,
    MIN_COLOR_AREA as TRAFFIC_LIGHT_MIN_COLOR_AREA,
)
from traffic_sign_detector import (  # noqa: E402
    detect_traffic_sign,
    MIN_BLUE_AREA as TRAFFIC_SIGN_MIN_BLUE_AREA,
)
from pedestrian_sign_detector import (  # noqa: E402
    detect_pedestrian_warning_sign,
)
from pedestrian_crossing_detector import (  # noqa: E402
    PedestrianCrossingDetector,
)

from official_voice_control import (  # noqa: E402
    OfficialSpeechController,
    SpeechLibraryError,
)

try:  # noqa: E402
    from camera_servo import init_camera_servo
except Exception:
    init_camera_servo = None

try:  # noqa: E402
    from hardware import rgb_green, rgb_red, rgb_yellow, rgb_off
except Exception:
    def rgb_green():
        pass

    def rgb_red():
        pass

    def rgb_yellow():
        pass

    def rgb_off():
        pass


# ============================================================
# 1. 主要参数
# ============================================================

DEBUG_PRINT = True
MAIN_LOOP_DELAY_SEC = 0.02

CAMERA_CANDIDATES = (
    "/dev/video0",
    0,
    "/dev/video1",
    1,
    "/dev/video2",
    2,
)
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 240
CAMERA_FPS = 30
CAMERA_WARMUP_FRAMES = 6

CAMERA_SERVO_ENABLE = True
CAMERA_SERVO_PAN_ID = 1
CAMERA_SERVO_TILT_ID = 2
CAMERA_SERVO_PAN_ANGLE = 105
CAMERA_SERVO_TILT_ANGLE = 30

LINE_SPEED = SPEED
START_LINE_STABLE_COUNT = 3
START_LINE_POLL_SEC = 0.05
END_LINE_LOST_SEC = 4.0

OBJECT_TRIGGER_MM = 200
OBJECT_TRIGGER_COUNT = 3

OBJECT_RELEASE_MM = 260
OBJECT_RELEASE_COUNT = 3
OBJECT_COOLDOWN_SEC = 1.5

SIGN_CHECK_TIMEOUT_SEC = 4.0
SIGN_CHECK_SETTLE_SEC = 0.45
SIGN_CHECK_CONFIRM_VOTES = 2
SIGN_CHECK_MIN_VALID_FRAMES = 6
SIGN_CHECK_FRAME_INTERVAL_SEC = 0.08
TRAFFIC_UNCERTAIN = "traffic_uncertain"
RECOGNITION_DEBUG_DIR = os.path.join(BASE_DIR, "recognition_debug")

SIGN_PRIORITY = (
    "red",
    "pedestrian_warning",
    "uturn",
    "left",
    "right",
    "straight",
    "green",
)

ACTION_SPEED = 22
SEARCH_SPEED = 20
APPROACH_BEFORE_TURN_SEC = 0.24
TURN_90_SEC = 0.46
UTURN_SEC = 1.25
STRAIGHT_STOP_SEC = 1.0
STRAIGHT_DRIVE_SEC = 0.70

FIND_LINE_TIMEOUT_SEC = 5.0
RECOVERY_FORWARD_SEC = 0.50
RECOVERY_STEP_SEC = 0.05
CENTER_STABILIZE_SEC = 0.55

# 红绿灯参数。
# 连续 5 帧明确识别为 green 才放行，避免反光或单帧误判。
GREEN_CONFIRM_COUNT = 5
RED_LIGHT_MAX_WAIT_SEC = 0
GREEN_RESUME_DELAY_SEC = 1.0
GREEN_PASS_SEC = 0.35

WAIT_PEDESTRIAN_APPEAR_TIMEOUT = 6.0
PEDESTRIAN_CLEAR_FRAMES = 15


# ============================================================
# 2. 麦克纳姆轮绕障参数
# ============================================================

RIGHT_STRAFE_OFFSET = [0, 0, 0, 0]
LEFT_STRAFE_OFFSET = [0, 0, 0, 0]

BYPASS_STRAFE_SPEED = 45
BYPASS_SPEED = BYPASS_STRAFE_SPEED

BYPASS_FORWARD_SPEED = 22
BYPASS_RIGHT_SEC = 1.35
BYPASS_FORWARD_SEC = 2.20
BYPASS_RETURN_MIN_SEC = 0.40
BYPASS_RETURN_TIMEOUT_SEC = 6.00
BYPASS_LINE_CONFIRM_COUNT = 3
BYPASS_PHASE_PAUSE_SEC = 0.15

# 左平移返回阶段仍未找到黑线时，以后轮为支点左右摆动车头。
# 后轮保持停止，只驱动两个前轮，避免“转屁股”。
POST_BYPASS_SWEEP_TIMEOUT_SEC = 8.0
POST_BYPASS_SWEEP_STEP_SEC = 0.35
POST_BYPASS_SWEEP_PAUSE_SEC = 0.06
POST_BYPASS_SWEEP_SPEED = SEARCH_SPEED

# 找到黑线后不能只凭一次瞬时读数就认为成功。
LINE_REACQUIRE_VERIFY_SEC = 0.80
LINE_REACQUIRE_CONFIRM_COUNT = 4
LINE_REACQUIRE_POLL_SEC = 0.03

# 单次避障锁：
# 每次启动程序，只允许成功完成一次普通平移绕障。
# 成功重新找到黑线后锁住；程序结束时在 finally 中开锁。
_BYPASS_LOCKED = False


def reset_obstacle_bypass_lock():
    global _BYPASS_LOCKED
    _BYPASS_LOCKED = False


def lock_obstacle_bypass():
    global _BYPASS_LOCKED
    _BYPASS_LOCKED = True


def obstacle_bypass_is_locked():
    return bool(_BYPASS_LOCKED)


# ============================================================
# 3. 通用工具
# ============================================================

class ConfirmCounter:
    """连续相同有效值确认器。"""

    def __init__(self, required_count):
        self.required_count = max(1, int(required_count))
        self.last_value = None
        self.count = 0

    def reset(self):
        self.last_value = None
        self.count = 0

    def update(self, value):
        if value == "none":
            self.reset()
            return False

        if value == self.last_value:
            self.count += 1
        else:
            self.last_value = value
            self.count = 1

        return self.count >= self.required_count


def log(message):
    if DEBUG_PRINT:
        print(message)


def safe_buzzer_off():
    try:
        buzzer_off()
    except Exception:
        pass


def safe_ultrasonic_off():
    try:
        ultrasonic_off()
    except Exception:
        pass


def safe_ultrasonic_on():
    try:
        ultrasonic_on()
    except Exception as exc:
        log(f"超声波开启失败：{exc}")


def obstacle_pause():
    safe_buzzer_off()
    safe_ultrasonic_off()


def obstacle_resume():
    safe_buzzer_off()
    safe_ultrasonic_on()


def safe_read_distance():
    try:
        return int(read_distance_mm())
    except Exception as exc:
        if DEBUG_PRINT:
            print(f"\r超声波读取异常：{exc}", end="")
        return 0


def read_camera_frame(cap):
    if cap is None:
        return None

    ret, frame = cap.read()
    if not ret or frame is None:
        return None

    return frame


def open_camera():
    if cv2 is None:
        raise RuntimeError(f"无法导入 cv2：{_CV2_IMPORT_ERROR}")

    tried = []

    for source in CAMERA_CANDIDATES:
        tried.append(str(source))

        try:
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        except Exception:
            cap = cv2.VideoCapture(source)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            cap.release()
            continue

        valid_frame = None

        for _ in range(CAMERA_WARMUP_FRAMES):
            ret, frame = cap.read()
            if ret and frame is not None:
                valid_frame = frame
            time.sleep(0.03)

        if valid_frame is not None:
            log(f"摄像头已打开：{source}")
            return cap

        cap.release()

    raise RuntimeError("摄像头打开失败，已尝试：" + ", ".join(tried))


def line_detected(state=None):
    if state is None:
        state = read_line_state()

    return any(
        state[name] == BLACK
        for name in ("L1", "L2", "R1", "R2")
    )


def center_line_detected(state=None):
    if state is None:
        state = read_line_state()

    return state["L2"] == BLACK or state["R1"] == BLACK


def wait_for_start_line():
    stable_count = 0
    log("正在等待黑线，小车保持停车。")

    while True:
        safe_stop()

        try:
            state = read_line_state()
            if line_detected(state):
                stable_count += 1
            else:
                stable_count = 0
        except Exception:
            stable_count = 0

        if stable_count >= START_LINE_STABLE_COUNT:
            rgb_green()
            log("已稳定检测到黑线，开始运行。")
            time.sleep(0.20)
            return

        time.sleep(START_LINE_POLL_SEC)


def run_for(move_func, speed, duration_sec):
    duration_sec = max(0.0, float(duration_sec))
    deadline = time.monotonic() + duration_sec

    while time.monotonic() < deadline:
        move_func(int(speed))
        time.sleep(0.01)

    safe_stop()
    time.sleep(0.08)


def follow_line_for(duration_sec, speed=None):
    if speed is None:
        speed = LINE_SPEED

    deadline = time.monotonic() + max(0.0, float(duration_sec))

    while time.monotonic() < deadline:
        line_follow_step(speed=int(speed), debug=False)


def center_on_line(duration_sec=CENTER_STABILIZE_SEC):
    follow_line_for(duration_sec=duration_sec, speed=LINE_SPEED)


# ============================================================
# 4. 四轮独立补偿平移
# ============================================================

def _limit_motor_speed(value):
    return max(0, min(100, int(value)))


def _set_four_motors(directions, base_speed, offsets):
    if len(directions) != 4 or len(offsets) != 4:
        raise ValueError("directions 和 offsets 必须各有 4 个元素")

    for motor_id in range(4):
        real_speed = _limit_motor_speed(
            int(base_speed) + int(offsets[motor_id])
        )
        bot.Ctrl_Car(
            motor_id,
            int(directions[motor_id]),
            real_speed,
        )


def move_right_calibrated(speed=BYPASS_STRAFE_SPEED):
    _set_four_motors(
        directions=(0, 1, 1, 0),
        base_speed=speed,
        offsets=RIGHT_STRAFE_OFFSET,
    )


def move_left_calibrated(speed=BYPASS_STRAFE_SPEED):
    _set_four_motors(
        directions=(1, 0, 0, 1),
        base_speed=speed,
        offsets=LEFT_STRAFE_OFFSET,
    )


def run_motor_phase(move_func, speed, duration_sec, title):
    log(title)

    deadline = time.monotonic() + max(0.0, float(duration_sec))

    while time.monotonic() < deadline:
        move_func(speed)
        time.sleep(0.02)

    safe_stop()
    time.sleep(BYPASS_PHASE_PAUSE_SEC)


def swing_front_left(speed=POST_BYPASS_SWEEP_SPEED):
    """
    以后轮中点为近似支点，把车头摆向左侧。

    电机编号：
        0 左前轮
        1 左后轮
        2 右前轮
        3 右后轮

    后轮速度固定为 0，只让左前轮后退、右前轮前进。
    """
    real_speed = _limit_motor_speed(speed)

    bot.Ctrl_Car(0, 1, real_speed)  # 左前轮后退
    bot.Ctrl_Car(1, 0, 0)           # 左后轮停止
    bot.Ctrl_Car(2, 0, real_speed)  # 右前轮前进
    bot.Ctrl_Car(3, 0, 0)           # 右后轮停止


def swing_front_right(speed=POST_BYPASS_SWEEP_SPEED):
    """
    以后轮中点为近似支点，把车头摆向右侧。

    后轮速度固定为 0，只让左前轮前进、右前轮后退。
    """
    real_speed = _limit_motor_speed(speed)

    bot.Ctrl_Car(0, 0, real_speed)  # 左前轮前进
    bot.Ctrl_Car(1, 0, 0)           # 左后轮停止
    bot.Ctrl_Car(2, 1, real_speed)  # 右前轮后退
    bot.Ctrl_Car(3, 0, 0)           # 右后轮停止


# ============================================================
# 5. 动作后找回黑线
# ============================================================

def recover_to_line(prefer="forward", timeout_sec=FIND_LINE_TIMEOUT_SEC):
    log(f"开始寻找黑线：prefer={prefer}")
    start = time.monotonic()

    while (
        time.monotonic() - start
        < min(RECOVERY_FORWARD_SEC, timeout_sec)
    ):
        if line_detected():
            safe_stop()
            center_on_line()
            log("向前寻找黑线成功。")
            return True

        forward(SEARCH_SPEED)
        time.sleep(0.02)

    safe_stop()
    time.sleep(0.05)

    if prefer == "right":
        primary = turn_right
        secondary = turn_left
    else:
        primary = turn_left
        secondary = turn_right

    while time.monotonic() - start < timeout_sec * 0.65:
        if line_detected():
            safe_stop()
            center_on_line()
            log("优先方向寻找黑线成功。")
            return True

        primary(SEARCH_SPEED)
        time.sleep(RECOVERY_STEP_SEC)
        safe_stop()
        time.sleep(0.02)

    sweep = 1

    while time.monotonic() - start < timeout_sec:
        for move_func in (secondary, primary):
            step_duration = RECOVERY_STEP_SEC * (1.0 + 0.35 * sweep)
            step_deadline = time.monotonic() + step_duration

            while (
                time.monotonic() < step_deadline
                and time.monotonic() - start < timeout_sec
            ):
                if line_detected():
                    safe_stop()
                    center_on_line()
                    log("左右扫描寻找黑线成功。")
                    return True

                move_func(SEARCH_SPEED)
                time.sleep(0.02)

            safe_stop()
            time.sleep(0.04)

        sweep += 1

    safe_stop()
    rgb_red()
    log("找线超时，小车已停车。")
    return False


# ============================================================
# 6. 交通标识与红绿灯识别
# ============================================================

def detect_front_candidate(frame):
    light = "none"
    light_info = {}
    sign = "none"
    sign_info = {}
    pedestrian = "none"
    pedestrian_info = {}

    try:
        light, light_info = detect_traffic_light(frame)
    except Exception as exc:
        light = "none"
        light_info = {
            "error": repr(exc),
            "red_area": 0,
            "green_area": 0,
        }

    try:
        sign, sign_info = detect_traffic_sign(frame)
    except Exception as exc:
        sign = "none"
        sign_info = {
            "error": repr(exc),
            "blue_area": 0,
            "best_score": 0.0,
            "scores": {},
        }

    try:
        pedestrian, pedestrian_info = detect_pedestrian_warning_sign(frame)
    except Exception as exc:
        pedestrian = "none"
        pedestrian_info = {"error": repr(exc)}

    available = set()
    if light in ("red", "green"):
        available.add(light)
    if sign in ("left", "right", "uturn", "straight"):
        available.add(sign)
    if pedestrian == "pedestrian_warning":
        available.add(pedestrian)

    candidate = "none"
    for name in SIGN_PRIORITY:
        if name in available:
            candidate = name
            break

    red_area = float(light_info.get("red_area", 0) or 0)
    green_area = float(light_info.get("green_area", 0) or 0)
    blue_area = float(sign_info.get("blue_area", 0) or 0)

    traffic_clue = (
        red_area >= TRAFFIC_LIGHT_MIN_COLOR_AREA
        or green_area >= TRAFFIC_LIGHT_MIN_COLOR_AREA
        or blue_area >= TRAFFIC_SIGN_MIN_BLUE_AREA
    )

    debug_info = {
        "light": light,
        "light_info": light_info,
        "sign": sign,
        "sign_info": sign_info,
        "pedestrian": pedestrian,
        "pedestrian_info": pedestrian_info,
        "traffic_clue": traffic_clue,
    }
    return candidate, debug_info


def _save_recognition_debug_frame(frame, reason):
    if frame is None or cv2 is None:
        return None

    try:
        os.makedirs(RECOGNITION_DEBUG_DIR, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(
            RECOGNITION_DEBUG_DIR,
            f"{timestamp}_{reason}.jpg",
        )
        if cv2.imwrite(path, frame):
            return path
    except Exception as exc:
        log(f"保存识别调试图失败：{exc}")

    return None


def identify_front_traffic_sign(cap):
    obstacle_pause()
    safe_stop()
    rgb_yellow()
    log("前方检测到物体：先识别红绿灯和交通标识，再决定是否避障。")

    settle_deadline = time.monotonic() + SIGN_CHECK_SETTLE_SEC
    while time.monotonic() < settle_deadline:
        safe_stop()
        try:
            cap.grab()
        except Exception:
            pass
        time.sleep(0.03)

    votes = {name: 0 for name in SIGN_PRIORITY}
    deadline = time.monotonic() + SIGN_CHECK_TIMEOUT_SEC
    valid_frame_count = 0
    saw_traffic_clue = False
    best_debug_frame = None
    best_clue_strength = -1.0

    while time.monotonic() < deadline:
        safe_stop()
        frame = read_camera_frame(cap)
        if frame is None:
            time.sleep(SIGN_CHECK_FRAME_INTERVAL_SEC)
            continue

        valid_frame_count += 1
        candidate, info = detect_front_candidate(frame)

        light_info = info.get("light_info", {})
        sign_info = info.get("sign_info", {})
        red_area = float(light_info.get("red_area", 0) or 0)
        green_area = float(light_info.get("green_area", 0) or 0)
        blue_area = float(sign_info.get("blue_area", 0) or 0)
        best_score = float(sign_info.get("best_score", 0.0) or 0.0)
        clue_now = bool(info.get("traffic_clue", False))
        saw_traffic_clue = saw_traffic_clue or clue_now

        clue_strength = max(
            red_area / max(1.0, float(TRAFFIC_LIGHT_MIN_COLOR_AREA)),
            green_area / max(1.0, float(TRAFFIC_LIGHT_MIN_COLOR_AREA)),
            blue_area / max(1.0, float(TRAFFIC_SIGN_MIN_BLUE_AREA)),
            max(0.0, best_score),
        )
        if clue_strength > best_clue_strength:
            best_clue_strength = clue_strength
            best_debug_frame = frame.copy()

        if candidate in votes:
            votes[candidate] += 1

        winner = max(votes, key=votes.get)
        winner_votes = votes[winner]

        if DEBUG_PRINT:
            compact_votes = ",".join(
                f"{name}:{votes[name]}"
                for name in SIGN_PRIORITY
                if votes[name] > 0
            ) or "none"
            print(
                "\r"
                f"灯={info.get('light', 'none'):<5} "
                f"牌={info.get('sign', 'none'):<8} "
                f"候选={candidate:<20} "
                f"| votes={compact_votes:<30} "
                f"| red={int(red_area):<5} green={int(green_area):<5} "
                f"blue={int(blue_area):<5} score={best_score:.2f}",
                end="",
            )

        if winner_votes >= SIGN_CHECK_CONFIRM_VOTES:
            print("")
            log(f"多帧投票确认前方交通目标：{winner}（{winner_votes} 票）。")
            return winner

        time.sleep(SIGN_CHECK_FRAME_INTERVAL_SEC)

    print("")
    if valid_frame_count == 0:
        log("识别期间没有读取到摄像头画面。")
        return "camera_error"

    debug_path = _save_recognition_debug_frame(
        best_debug_frame,
        "uncertain" if saw_traffic_clue else "ordinary_object",
    )
    if debug_path:
        log(f"识别调试图已保存：{debug_path}")

    if saw_traffic_clue:
        log(
            "检测到达到识别器阈值的红/绿/蓝交通设施线索，"
            "但类别未稳定确认；小车保持停车，不执行普通避障。"
        )
        return TRAFFIC_UNCERTAIN

    if valid_frame_count < SIGN_CHECK_MIN_VALID_FRAMES:
        log("有效画面过少，为安全起见不执行绕障。")
        return TRAFFIC_UNCERTAIN

    log("未发现红绿灯或交通标识线索，按普通障碍物处理。")
    return "none"


# ============================================================
# 7. 交通标识动作
# ============================================================

def execute_turn_action(sign):
    obstacle_pause()
    safe_buzzer_off()
    safe_stop()
    time.sleep(0.15)

    if sign == "left":
        log("执行左转。")
        follow_line_for(APPROACH_BEFORE_TURN_SEC)
        run_for(turn_left, ACTION_SPEED, TURN_90_SEC)
        ok = recover_to_line(prefer="left")

    elif sign == "right":
        log("执行右转。")
        follow_line_for(APPROACH_BEFORE_TURN_SEC)
        run_for(turn_right, ACTION_SPEED, TURN_90_SEC)
        ok = recover_to_line(prefer="right")

    elif sign == "uturn":
        log("执行掉头。")
        run_for(turn_left, ACTION_SPEED, UTURN_SEC)
        ok = recover_to_line(prefer="uturn")

    else:
        return False

    if not ok:
        return False

    rgb_green()
    obstacle_resume()
    return True


def execute_straight_action():
    obstacle_pause()
    safe_buzzer_off()
    safe_stop()

    log(f"执行直行：停车 {STRAIGHT_STOP_SEC:.1f} 秒后通过。")
    time.sleep(STRAIGHT_STOP_SEC)

    run_for(forward, ACTION_SPEED, STRAIGHT_DRIVE_SEC)

    ok = recover_to_line(prefer="straight")

    if not ok:
        return False

    rgb_green()
    obstacle_resume()
    return True


def execute_green_action():
    obstacle_pause()
    safe_buzzer_off()
    rgb_green()

    log("确认绿灯，继续通过。")
    follow_line_for(GREEN_PASS_SEC, speed=LINE_SPEED)

    obstacle_resume()
    return True


def handle_red_light(cap):
    """
    红灯处理逻辑：
      1. 一直停车并持续识别；
      2. 只有 signal == "green" 时才累计绿灯确认帧数；
      3. red、none 或任何其他值都会清空绿灯计数；
      4. 连续 GREEN_CONFIRM_COUNT 帧为 green 后才恢复。
    """
    obstacle_pause()
    safe_buzzer_off()
    safe_stop()
    rgb_red()

    log("确认红灯，停车等待绿灯。")

    green_counter = ConfirmCounter(GREEN_CONFIRM_COUNT)
    wait_start = time.monotonic()

    while True:
        safe_stop()

        frame = read_camera_frame(cap)
        signal_value = "none"
        info = {}

        if frame is not None:
            try:
                signal_value, info = detect_traffic_light(frame)
            except Exception:
                signal_value = "none"
                info = {}

        # 关键修复：
        # ConfirmCounter 只能判断“相同值是否连续出现”，它不知道目标必须是 green。
        # 因此必须只把明确的 green 送入计数器；其他结果统一当作 none 清零。
        green_confirmed = green_counter.update(
            "green" if signal_value == "green" else "none"
        )

        if green_confirmed:
            rgb_green()
            log(
                "连续确认绿灯，等待 "
                f"{GREEN_RESUME_DELAY_SEC:.1f} 秒后继续。"
            )
            time.sleep(GREEN_RESUME_DELAY_SEC)
            obstacle_resume()
            return True

        if (
            RED_LIGHT_MAX_WAIT_SEC > 0
            and time.monotonic() - wait_start >= RED_LIGHT_MAX_WAIT_SEC
        ):
            log("等待绿灯超时，小车保持停车。")
            rgb_red()
            return False

        if DEBUG_PRINT:
            print(
                "\r"
                f"等待绿灯：signal={signal_value:<6} "
                f"| green_confirm={green_counter.count}/"
                f"{GREEN_CONFIRM_COUNT} "
                f"| red={int(info.get('red_area', 0)):<6} "
                f"| green={int(info.get('green_area', 0)):<6}",
                end="",
            )

        time.sleep(0.05)


def handle_pedestrian_yield(cap):
    """
    注意行人：停车礼让，RGB 保持黄灯；结束后恢复绿灯。

    正常流程：
      - 检测到注意行人后停车且不报警；
      - 等待行人进入；
      - 行人离开并连续确认后恢复巡线；
      - 6 秒没有行人时也恢复巡线，避免演示卡死。

    正常超时退出必须返回 True，不能被主程序当作动作失败。
    """
    obstacle_pause()
    safe_buzzer_off()
    safe_stop()
    rgb_yellow()

    log("识别到注意行人标识 -> 停车礼让，RGB 亮黄灯，不报警。")

    detector = PedestrianCrossingDetector()
    detector.reset()

    pedestrian_seen = False
    clear_count = 0
    wait_start = time.monotonic()

    while True:
        safe_stop()
        elapsed = time.monotonic() - wait_start

        frame = read_camera_frame(cap)

        if frame is None:
            if (
                not pedestrian_seen
                and elapsed >= WAIT_PEDESTRIAN_APPEAR_TIMEOUT
            ):
                print("")
                log("等待行人出现超时 -> 恢复巡线。")
                rgb_green()
                time.sleep(0.4)
                obstacle_resume()
                return True

            time.sleep(0.05)
            continue

        try:
            has_pedestrian, info = detector.detect(frame)
        except Exception as exc:
            has_pedestrian = False
            info = {"error": repr(exc), "motion_area": 0}

        if has_pedestrian:
            pedestrian_seen = True
            clear_count = 0

            if DEBUG_PRINT:
                print(
                    "\r行人正在过马路，停车礼让 "
                    f"| motion_area={int(info.get('motion_area', 0))}",
                    end="",
                )

        elif pedestrian_seen:
            clear_count += 1

            if DEBUG_PRINT:
                print(
                    "\r行人疑似离开，确认中 "
                    f"{clear_count}/{PEDESTRIAN_CLEAR_FRAMES}",
                    end="",
                )

            if clear_count >= PEDESTRIAN_CLEAR_FRAMES:
                print("")
                log("行人已通过 -> 恢复巡线。")
                rgb_green()
                time.sleep(0.4)
                obstacle_resume()
                return True

        else:
            if DEBUG_PRINT:
                print("\r等待行人进入道路区域...", end="")

            if elapsed >= WAIT_PEDESTRIAN_APPEAR_TIMEOUT:
                print("")
                log("等待行人出现超时 -> 恢复巡线，避免演示卡死。")
                rgb_green()
                time.sleep(0.4)
                obstacle_resume()
                return True

        time.sleep(0.05)


def execute_confirmed_sign(sign, cap):
    if sign in ("left", "right", "uturn"):
        return execute_turn_action(sign)

    if sign == "straight":
        return execute_straight_action()

    if sign == "red":
        return handle_red_light(cap)

    if sign == "green":
        return execute_green_action()

    if sign == "pedestrian_warning":
        return handle_pedestrian_yield(cap)

    return False



# ============================================================
# 8. 普通障碍物绕行
# ============================================================

def confirm_reacquired_line(
    timeout_sec=LINE_REACQUIRE_VERIFY_SEC,
    required_count=LINE_REACQUIRE_CONFIRM_COUNT,
):
    """停车状态下连续确认黑线，过滤瞬时误触发。"""
    safe_stop()

    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    confirm_count = 0

    while time.monotonic() < deadline:
        try:
            state = read_line_state()
        except Exception:
            state = None

        if state is not None and line_detected(state):
            confirm_count += 1
        else:
            confirm_count = 0

        if confirm_count >= max(1, int(required_count)):
            return True

        time.sleep(LINE_REACQUIRE_POLL_SEC)

    return False


def recover_line_after_action(reason):
    """动作后黑线不稳定时，自动摆动车头 8 秒寻找。"""
    if confirm_reacquired_line():
        return True

    log(
        f"{reason}后黑线读数不稳定，"
        "立即左右摆动车头 8 秒重新寻找。"
    )
    return search_line_by_head_swing(
        timeout_sec=POST_BYPASS_SWEEP_TIMEOUT_SEC,
    )


def search_line_by_head_swing(
    timeout_sec=POST_BYPASS_SWEEP_TIMEOUT_SEC,
):
    """
    找不到黑线时，左右摆动车头搜索。

    关键点：
        后轮始终停止；
        只驱动两个前轮反向运动；
        以后轮中点为近似支点摆动车头，不再“转屁股”。

    搜索总时长默认 8 秒：
        先向左摆半个步长；
        再向右摆两个步长，扫过中间到右侧；
        再向左摆两个步长；
        持续左右往返。

    每个运动周期持续读取四路巡线传感器。
    找到黑线后立即停车并巡线回正；超时则安全停车。
    """
    safe_stop()
    safe_buzzer_off()
    rgb_yellow()

    log(
        f"未找到黑线，开始以后轮为支点左右摆动车头 "
        f"{float(timeout_sec):.1f} 秒寻找黑线。"
    )

    start = time.monotonic()

    # 第一次只摆一个基本步长；之后每次用双倍时间越过中心，
    # 才能真正扫描车头左侧和右侧，而不是只在左侧与中心之间往返。
    phases = [
        ("左", swing_front_left, POST_BYPASS_SWEEP_STEP_SEC),
        ("右", swing_front_right, POST_BYPASS_SWEEP_STEP_SEC * 2.0),
        ("左", swing_front_left, POST_BYPASS_SWEEP_STEP_SEC * 2.0),
    ]
    phase_index = 0

    while time.monotonic() - start < float(timeout_sec):
        direction_name, move_func, phase_duration = phases[phase_index]

        phase_deadline = min(
            start + float(timeout_sec),
            time.monotonic() + float(phase_duration),
        )

        while time.monotonic() < phase_deadline:
            try:
                state = read_line_state()
            except Exception:
                state = None

            if state is not None and line_detected(state):
                safe_stop()
                print("")
                log(
                    f"车头向{direction_name}摆动时检测到黑线，"
                    "开始巡线回正并做稳定确认。"
                )
                center_on_line(
                    duration_sec=CENTER_STABILIZE_SEC
                )
                safe_stop()

                if confirm_reacquired_line():
                    rgb_green()
                    obstacle_resume()
                    log("车头摆动找线成功，黑线已稳定确认。")
                    return True

                log(
                    "刚才只是瞬时检测到黑线，回正后不稳定；"
                    "继续左右摆动车头寻找。"
                )

            if DEBUG_PRINT and state is not None:
                elapsed = time.monotonic() - start
                print(
                    "\r"
                    f"车头摆动找线 {elapsed:4.1f}/"
                    f"{float(timeout_sec):.1f}s "
                    f"| 车头方向={direction_name} "
                    f"| L1={state['L1']} "
                    f"L2={state['L2']} "
                    f"R1={state['R1']} "
                    f"R2={state['R2']}",
                    end="",
                )

            move_func(POST_BYPASS_SWEEP_SPEED)
            time.sleep(0.02)

        safe_stop()
        time.sleep(POST_BYPASS_SWEEP_PAUSE_SEC)

        # 第一阶段结束后，在“右全幅”和“左全幅”之间循环。
        if phase_index == 0:
            phase_index = 1
        elif phase_index == 1:
            phase_index = 2
        else:
            phase_index = 1

    print("")
    safe_stop()
    buzzer_on()
    rgb_red()
    log(
        f"左右摆动车头 {float(timeout_sec):.1f} 秒仍未找到黑线，"
        "小车已安全停车。"
    )
    return False


def execute_obstacle_bypass(side="right"):
    if side != "right":
        raise ValueError("当前版本仅支持 side='right'")

    obstacle_pause()
    safe_buzzer_off()
    safe_stop()
    rgb_yellow()

    log("确认是普通障碍物，开始向右绕行。")

    run_motor_phase(
        move_func=move_right_calibrated,
        speed=BYPASS_STRAFE_SPEED,
        duration_sec=BYPASS_RIGHT_SEC,
        title="阶段 1/3：向右平移。",
    )

    run_motor_phase(
        move_func=forward,
        speed=BYPASS_FORWARD_SPEED,
        duration_sec=BYPASS_FORWARD_SEC,
        title="阶段 2/3：向前越过障碍物。",
    )

    log("阶段 3/3：向左平移寻找黑线。")

    return_start = time.monotonic()
    line_confirm_count = 0

    while time.monotonic() - return_start < BYPASS_RETURN_TIMEOUT_SEC:
        elapsed = time.monotonic() - return_start

        try:
            state = read_line_state()
        except Exception:
            state = None

        if (
            state is not None
            and elapsed >= BYPASS_RETURN_MIN_SEC
            and center_line_detected(state)
        ):
            line_confirm_count += 1
        else:
            line_confirm_count = 0

        if DEBUG_PRINT and state is not None:
            print(
                "\r"
                f"返回找线："
                f"L1={state['L1']} "
                f"L2={state['L2']} "
                f"R1={state['R1']} "
                f"R2={state['R2']} "
                f"| 确认={line_confirm_count}/"
                f"{BYPASS_LINE_CONFIRM_COUNT}",
                end="",
            )

        if line_confirm_count >= BYPASS_LINE_CONFIRM_COUNT:
            print("")
            safe_stop()
            log("已检测到黑线，开始巡线回正并做稳定确认。")
            center_on_line(duration_sec=CENTER_STABILIZE_SEC)
            safe_stop()

            if confirm_reacquired_line():
                rgb_green()
                obstacle_resume()
                log("绕障完成，黑线已稳定确认，恢复正常巡线。")
                return True

            log(
                "平移返回阶段只短暂检测到黑线，回正后不稳定；"
                "转入车头左右摆动搜索。"
            )
            return search_line_by_head_swing(
                timeout_sec=POST_BYPASS_SWEEP_TIMEOUT_SEC
            )

        move_left_calibrated(BYPASS_STRAFE_SPEED)
        time.sleep(0.02)

    print("")
    safe_stop()
    log(
        "向左平移返回阶段超时，尚未找到黑线；"
        "转入以后轮为支点的车头左右摆动搜索。"
    )
    return search_line_by_head_swing(
        timeout_sec=POST_BYPASS_SWEEP_TIMEOUT_SEC
    )


# ============================================================
# 9. 语音安全控制与主程序
# ============================================================

class VoiceStopRequested(Exception):
    """由主线程信号处理器抛出，用于立即中断当前动作。"""


def _voice_stop_signal_handler(_signum, _frame):
    raise VoiceStopRequested("voice emergency stop")


def _notify_main_thread_emergency():
    os.kill(os.getpid(), signal.SIGUSR1)


def _enter_safe_standby():
    try:
        safe_stop()
    except Exception:
        pass

    safe_buzzer_off()
    safe_ultrasonic_off()

    try:
        rgb_off()
    except Exception:
        pass

    try:
        reset_line_tracker_state()
    except Exception:
        pass


def initialize_camera_and_servo():
    if CAMERA_SERVO_ENABLE and init_camera_servo is not None:
        try:
            servo_info = init_camera_servo(
                pan_id=CAMERA_SERVO_PAN_ID,
                pan_angle=CAMERA_SERVO_PAN_ANGLE,
                tilt_id=CAMERA_SERVO_TILT_ID,
                tilt_angle=CAMERA_SERVO_TILT_ANGLE,
            )
            log(f"摄像头云台已初始化：{servo_info}")
        except Exception as exc:
            log(f"摄像头云台初始化失败，继续运行：{exc}")

    return open_camera()


def run_drive_session(cap):
    object_trigger_count = 0
    object_clear_count = 0
    object_armed = True
    ignore_object_until = 0.0

    last_line_seen_time = time.monotonic()
    last_status_print_time = 0.0

    reset_line_tracker_state()
    safe_buzzer_off()
    rgb_off()
    safe_ultrasonic_on()

    wait_for_start_line()
    last_line_seen_time = time.monotonic()

    while True:
        now = time.monotonic()

        try:
            line_state = read_line_state()
            has_line = line_detected(line_state)
        except Exception as exc:
            line_state = None
            has_line = False
            if DEBUG_PRINT:
                print(f"\r巡线传感器读取异常：{exc}", end="")

        if has_line:
            last_line_seen_time = now

        if not has_line and now - last_line_seen_time >= END_LINE_LOST_SEC:
            safe_stop()
            safe_buzzer_off()
            print(
                "\n连续 4 秒没有检测到黑线，"
                "开始左右摆动车头 8 秒寻找黑线。"
            )

            line_recovered = search_line_by_head_swing(
                timeout_sec=POST_BYPASS_SWEEP_TIMEOUT_SEC,
            )

            if line_recovered:
                # 找回黑线后重新计时，继续当前自动驾驶会话。
                last_line_seen_time = time.monotonic()
                object_trigger_count = 0
                print("已通过车头左右摆动找回黑线，继续巡线。")
                continue

            safe_stop()
            safe_buzzer_off()
            rgb_red()
            print(
                "\n车头左右摆动 8 秒后仍未找到黑线，"
                "小车已停车并返回语音待机。"
            )
            return "route_end"

        distance = safe_read_distance()

        if not object_armed:
            released = (
                distance > 0
                and distance >= OBJECT_RELEASE_MM
            )
            if now >= ignore_object_until and released:
                object_clear_count += 1
            else:
                object_clear_count = 0

            if object_clear_count >= OBJECT_RELEASE_COUNT:
                object_armed = True
                object_clear_count = 0
                log("前方物体已离开，重新允许物体触发。")

        valid_object = (
            object_armed
            and now >= ignore_object_until
            and 0 < distance <= OBJECT_TRIGGER_MM
        )
        object_trigger_count = (
            object_trigger_count + 1 if valid_object else 0
        )

        if object_trigger_count >= OBJECT_TRIGGER_COUNT:
            object_trigger_count = 0
            object_armed = False
            object_clear_count = 0

            safe_stop()
            safe_buzzer_off()
            print(f"\n前方物体距离：{distance} mm，小车停车检查。")

            if not obstacle_bypass_is_locked():
                # 本次程序的第一次前方物体，直接执行一次平移绕障。
                # 只有重新找到黑线并成功回正后，才锁住避障模块。
                print(
                    "避障模块尚未锁定："
                    "开始执行本次程序唯一一次平移绕障。"
                )
                ok = execute_obstacle_bypass(side="right")

                if not ok:
                    safe_stop()
                    rgb_red()
                    print(
                        "平移绕障及 8 秒车头摆动找线均失败，"
                        "小车保持停车。"
                    )
                    return "fatal"

                if not recover_line_after_action("第一次平移绕障"):
                    safe_stop()
                    rgb_red()
                    print(
                        "第一次绕障后仍无法稳定找到黑线，"
                        "小车已停车。"
                    )
                    return "fatal"

                lock_obstacle_bypass()
                print(
                    "已完成第一次平移绕障并稳定找到黑线。"
                    "避障模块现已锁定；"
                    "后续只识别红绿灯和交通标识。"
                )

            else:
                # 避障锁定后，仍使用完整交通设施识别：
                # 红灯、绿灯、方向路牌及注意行人标识。
                sign = identify_front_traffic_sign(cap)

                if sign == "camera_error":
                    safe_stop()
                    rgb_red()
                    print("摄像头无有效画面，为安全起见停止程序。")
                    return "fatal"

                if sign == TRAFFIC_UNCERTAIN:
                    safe_stop()
                    safe_buzzer_off()
                    rgb_yellow()
                    print(
                        "避障模块已锁定，检测到疑似交通设施，"
                        "但类别不够稳定。小车保持停车并返回语音待机。"
                    )
                    return "traffic_uncertain"

                if sign == "none":
                    safe_stop()
                    safe_buzzer_off()
                    rgb_yellow()
                    print(
                        "避障模块已锁定，本轮未识别到红绿灯或交通标识。"
                        "小车保持停车并返回语音待机，不再执行绕障。"
                    )
                    return "recognition_none_after_lock"

                print(f"执行已确认的交通目标动作：{sign}")
                ok = execute_confirmed_sign(sign, cap)

                if ok and not recover_line_after_action(
                    f"交通目标动作 {sign}"
                ):
                    ok = False

                if not ok:
                    safe_stop()
                    rgb_red()
                    print(
                        "交通目标动作完成后仍无法稳定找到黑线，"
                        "小车保持停车。"
                    )
                    return "fatal"

            ignore_object_until = (
                time.monotonic() + OBJECT_COOLDOWN_SEC
            )
            last_line_seen_time = time.monotonic()
            continue

        line_follow_step(speed=LINE_SPEED, debug=False)

        if DEBUG_PRINT and now - last_status_print_time >= 0.25:
            if line_state is None:
                line_text = "sensor_error"
            else:
                line_text = (
                    f"{line_state['L1']}"
                    f"{line_state['L2']}"
                    f"{line_state['R1']}"
                    f"{line_state['R2']}"
                )

            print(
                "\r"
                f"巡线中 | distance={distance:>4} mm "
                f"| line={line_text} | armed={object_armed}",
                end="",
            )
            last_status_print_time = now

        time.sleep(MAIN_LOOP_DELAY_SEC)


def main():
    cap = None
    voice = None
    fatal_error = False

    # 每次启动程序，重新允许一次平移绕障。
    reset_obstacle_bypass_lock()

    print("Raspbot V2 + Yahboom 官方语音 Demo 整合程序启动")
    print(
        "流程：先完成一次平移绕障并找回黑线，"
        "随后锁定避障，只识别红绿灯和交通标识。"
    )
    print("语音流程：小雅小雅 → 小车前进（命令 4）→ 自动驾驶。")
    print("小车停止 / Robot stop（命令 1~3）可随时紧急停车。")
    print("语音协议完全交给官方 Speech_Lib，不再学习或猜测 HEX。")

    try:
        if not hasattr(signal, "SIGUSR1"):
            raise RuntimeError(
                "当前系统不支持 SIGUSR1，无法启用即时语音停车。"
            )

        signal.signal(
            signal.SIGUSR1,
            _voice_stop_signal_handler,
        )

        voice = OfficialSpeechController(
            emergency_callback=_notify_main_thread_emergency,
            debug=True,
            reply_command_ids=(0, 1, 2, 3, 4),
        )

        _enter_safe_standby()
        cap = initialize_camera_and_servo()
        voice.start()

        if not voice.wait_until_ready(timeout_sec=8.0):
            print("官方 Speech_Lib 暂未连接，小车保持停车并继续自动重试。")

        while True:
            try:
                _enter_safe_standby()
                voice.clear_commands()
                print("\n小车已进入官方语音待机。")

                if not voice.wait_for_start():
                    break

                print(
                    "官方前进命令已确认，准备寻找黑线。"
                    "小车停止可随时停车。"
                )
                result = run_drive_session(cap)

                _enter_safe_standby()
                if result in (
                    "route_end",
                    "traffic_uncertain",
                    "recognition_none_after_lock",
                ):
                    continue

                if result == "fatal":
                    fatal_error = True
                    break

            except VoiceStopRequested:
                reason = (
                    voice.last_emergency_reason
                    if voice is not None
                    else "STOP"
                )
                _enter_safe_standby()
                print(
                    f"\n收到官方语音紧急停车请求：{reason}。"
                    "已停车并返回待机。"
                )
                if voice is not None:
                    voice.clear_commands()
                continue

    except SpeechLibraryError as exc:
        print("\n无法加载 Yahboom 官方 Speech_Lib：")
        print(exc)
        print("请先运行：python3 -u test_official_voice.py")

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在停车。")

    except VoiceStopRequested:
        _enter_safe_standby()
        print("\n初始化阶段收到官方停止命令，已停车。")

    except Exception:
        fatal_error = True
        print("\n程序异常，已尝试停车：")
        traceback.print_exc()

    finally:
        _enter_safe_standby()

        # 程序结束时显式开锁；下次启动重新允许一次绕障。
        reset_obstacle_bypass_lock()

        if voice is not None:
            try:
                voice.close()
            except Exception:
                pass

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

        try:
            cleanup()
        except Exception:
            pass

        print("已停车，官方语音库、摄像头和硬件资源已释放。")
        if fatal_error:
            print("程序因故障结束；排除故障后再重新启动。")


if __name__ == "__main__":
    main()
