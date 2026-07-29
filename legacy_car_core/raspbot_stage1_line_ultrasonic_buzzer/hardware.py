# -*- coding: utf-8 -*-
"""
硬件统一入口。
把树莓派小车官方库统一放在这里导入，其他模块只导入本文件，方便后续维护。
"""

import sys
import time

LIB_PATH = "/home/pi/project_demo/lib"
if LIB_PATH not in sys.path:
    sys.path.append(LIB_PATH)

# 导入麦克纳姆小车驱动库
# 官方示例中：from McLumk_Wheel_Sports import *
from McLumk_Wheel_Sports import *  # noqa: F403,F401


def safe_stop():
    """
    安全停车。
    不同示例里有 stop() / stop_robot() 两种写法，这里做兼容。
    """
    stop_robot_func = globals().get("stop_robot")
    stop_func = globals().get("stop")

    if callable(stop_robot_func):
        stop_robot_func()
    elif callable(stop_func):
        stop_func()
    else:
        raise RuntimeError("未找到 stop_robot() 或 stop()，请检查 McLumk_Wheel_Sports 库。")


def forward(speed):
    move_forward(int(speed))  # noqa: F405


def backward(speed):
    move_backward(int(speed))  # noqa: F405


def turn_left(speed):
    rotate_left(int(speed))  # noqa: F405


def turn_right(speed):
    rotate_right(int(speed))  # noqa: F405


def cleanup():
    """
    程序退出时统一收尾：停车、关闭超声波、关闭蜂鸣器。
    """
    try:
        safe_stop()
    except Exception:
        pass

    try:
        bot.Ctrl_Ulatist_Switch(0)  # noqa: F405
    except Exception:
        pass

    try:
        bot.Ctrl_BEEP_Switch(0)  # noqa: F405
    except Exception:
        pass

    time.sleep(0.1)
def rgb_red():
    try:
        bot.Ctrl_WQ2812_ALL(1, 0)
    except Exception:
        pass


def rgb_green():
    try:
        bot.Ctrl_WQ2812_ALL(1, 1)
    except Exception:
        pass


def rgb_yellow():
    try:
        bot.Ctrl_WQ2812_ALL(1, 3)
    except Exception:
        pass


def rgb_off():
    try:
        bot.Ctrl_WQ2812_ALL(0, 7)
    except Exception:
        pass
