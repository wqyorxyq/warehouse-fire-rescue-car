# -*- coding: utf-8 -*-
"""
超声波模块。
功能：读取前方距离；判断是否有障碍物。
单独运行本文件可测试：遇到障碍物时停车 + 蜂鸣器报警。
"""

import time

from config import OBSTACLE_DISTANCE_MM, ULTRASONIC_SETTLE_SEC
from hardware import bot, safe_stop
from buzzer import buzzer_on, buzzer_off


def ultrasonic_on():
    """打开超声波测距功能。"""
    bot.Ctrl_Ulatist_Switch(1)
    time.sleep(ULTRASONIC_SETTLE_SEC)


def ultrasonic_off():
    """关闭超声波测距功能。"""
    bot.Ctrl_Ulatist_Switch(0)
    time.sleep(0.1)


def read_distance_mm():
    """
    读取超声波距离，单位 mm。
    官方示例中高位从 0x1b 读，低位从 0x1a 读，然后合成为距离。
    """
    diss_h = bot.read_data_array(0x1B, 1)[0]
    diss_l = bot.read_data_array(0x1A, 1)[0]
    distance = (int(diss_h) << 8) | int(diss_l)
    return distance


def has_obstacle(distance_mm=None, threshold_mm=OBSTACLE_DISTANCE_MM):
    """
    是否检测到近距离障碍物。
    distance=0 有时可能是无效读数，所以这里用 0 < distance < threshold。
    """
    if distance_mm is None:
        distance_mm = read_distance_mm()
    return 0 < distance_mm < threshold_mm


if __name__ == "__main__":
    print("超声波停车报警测试：距离小于阈值时停车并打开蜂鸣器，移开障碍物后关闭蜂鸣器。")
    print(f"当前阈值：{OBSTACLE_DISTANCE_MM} mm")
    try:
        ultrasonic_on()
        while True:
            dis = read_distance_mm()
            if has_obstacle(dis):
                safe_stop()
                buzzer_on()
                print(f"检测到障碍物：{dis} mm -> 停车 + 报警")
            else:
                buzzer_off()
                print(f"无近距离障碍物：{dis} mm")
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n超声波测试结束")
    finally:
        buzzer_off()
        ultrasonic_off()
        safe_stop()
