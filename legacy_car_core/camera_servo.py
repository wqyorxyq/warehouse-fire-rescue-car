# -*- coding: utf-8 -*-
"""
摄像头云台/舵机控制模块。

官方舵机控制函数：
    bot.Ctrl_Servo(id, angle)

id:
    1 -> S1 接口
    2 -> S2 接口

angle:
    0~180 度

说明：
- 主程序只在启动时把摄像头转到设定角度，不做持续自动追踪，避免影响巡线实时性。
- 如果摄像头朝天，通常不是识别代码问题，而是 tilt_angle 需要重新调。
"""

import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAR_CODE_DIR = os.path.join(BASE_DIR, "raspbot_stage1_line_ultrasonic_buzzer")

for _path in [
    CAR_CODE_DIR,
    "/home/pi/project_demo/lib",
    "/home/pi/py_install",
]:
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _get_bot():
    # 优先复用 hardware.py 中已有的 bot，保证和小车底层库共用同一个对象。
    try:
        from hardware import bot  # type: ignore
        if hasattr(bot, "Ctrl_Servo"):
            return bot
    except Exception:
        pass

    # 如果 hardware.py 不可用，再直接创建 Raspbot 对象。
    try:
        from Raspbot_Lib import Raspbot  # type: ignore
        return Raspbot()
    except Exception as e:
        raise RuntimeError(f"无法导入 Raspbot_Lib / Ctrl_Servo：{e}")


def clamp_angle(angle):
    return max(0, min(180, int(angle)))


def set_servo_angle(servo_id, angle, delay=0.12):
    servo_id = int(servo_id)
    angle = clamp_angle(angle)

    bot = _get_bot()
    bot.Ctrl_Servo(servo_id, angle)

    time.sleep(float(delay))
    return angle


def init_camera_servo(pan_id=1, pan_angle=90, tilt_id=2, tilt_angle=60):
    """启动时校正摄像头方向。"""
    pan = set_servo_angle(pan_id, pan_angle)
    tilt = set_servo_angle(tilt_id, tilt_angle)
    return {
        "pan_id": pan_id,
        "pan_angle": pan,
        "tilt_id": tilt_id,
        "tilt_angle": tilt,
    }
