# -*- coding: utf-8 -*-
"""
蜂鸣器模块。
单独运行本文件可测试蜂鸣器。
"""

import time
from hardware import bot  # noqa: F401


def buzzer_on():
    """打开蜂鸣器。"""
    bot.Ctrl_BEEP_Switch(1)


def buzzer_off():
    """关闭蜂鸣器。"""
    bot.Ctrl_BEEP_Switch(0)


def beep(times=3, on_time=0.15, off_time=0.15):
    """短鸣测试。"""
    for _ in range(times):
        buzzer_on()
        time.sleep(on_time)
        buzzer_off()
        time.sleep(off_time)


if __name__ == "__main__":
    try:
        print("蜂鸣器测试：响 3 次")
        beep(times=3)
        print("蜂鸣器测试结束")
    finally:
        buzzer_off()
