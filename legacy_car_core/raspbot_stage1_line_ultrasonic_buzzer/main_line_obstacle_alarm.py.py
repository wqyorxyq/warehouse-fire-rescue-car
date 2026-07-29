# -*- coding: utf-8 -*-
"""
最终整合程序：
红外巡线 + 前方障碍物停车报警 + 障碍物移开后继续巡线

运行：
    python3 main_line_obstacle_alarm.py
"""

import time

from config import (
    SPEED,
    OBSTACLE_DISTANCE_MM,
    OBSTACLE_CLEAR_COUNT,
    DEBUG,
)
from hardware import safe_stop, cleanup
from buzzer import buzzer_on, buzzer_off
from ultrasonic_sensor import ultrasonic_on, ultrasonic_off, read_distance_mm, has_obstacle
from line_tracker import line_follow_step


def main():
    obstacle_mode = False
    clear_count = 0

    print("启动：红外巡线 + 超声波停车报警")
    print(f"速度 SPEED = {SPEED}")
    print(f"障碍物阈值 OBSTACLE_DISTANCE_MM = {OBSTACLE_DISTANCE_MM} mm")

    ultrasonic_on()

    try:
        while True:
            distance = read_distance_mm()
            obstacle_now = has_obstacle(distance, OBSTACLE_DISTANCE_MM)

            if obstacle_now:
                # 只要检测到障碍物，立即进入停车报警状态
                obstacle_mode = True
                clear_count = 0
            else:
                # 已经处于障碍物模式时，连续多次确认障碍物移开后再恢复巡线
                if obstacle_mode:
                    clear_count += 1
                    if clear_count >= OBSTACLE_CLEAR_COUNT:
                        obstacle_mode = False
                        clear_count = 0
                        buzzer_off()
                        if DEBUG:
                            print("障碍物已移开 -> 关闭蜂鸣器，恢复巡线")

            if obstacle_mode:
                safe_stop()
                buzzer_on()
                if DEBUG:
                    print(f"检测到障碍物：{distance} mm -> 停车 + 报警")
                time.sleep(0.05)
                continue

            # 没有障碍物时，执行一步巡线
            buzzer_off()
            line_follow_step(speed=SPEED, debug=False)

    except KeyboardInterrupt:
        print("\n用户中断，程序结束")

    finally:
        buzzer_off()
        ultrasonic_off()
        cleanup()
        print("已停车，蜂鸣器关闭，超声波关闭")


if __name__ == "__main__":
    main()
