# -*- coding: utf-8 -*-
"""
阶段1配置文件：红外巡线 + 超声波停车报警
可根据实际小车速度、赛道、障碍物距离进行调整。
"""

# 小车基础速度，原红外巡线示例中常用 10
SPEED = 10

# 黑线判定值：
# 原示例代码中按 0 表示检测到黑线；如果你的模块实际读数相反，把 BLACK 改为 1，WHITE 改为 0。
BLACK = 0
WHITE = 1

# 超声波障碍物距离阈值，单位 mm。
# 小于该距离：停车 + 蜂鸣器报警
OBSTACLE_DISTANCE_MM = 200

# 超声波启动后等待时间
ULTRASONIC_SETTLE_SEC = 0.1

# 主循环延时
MAIN_LOOP_DELAY_SEC = 0.01

# 为避免超声波偶发抖动，连续几次“无障碍”后才恢复巡线
OBSTACLE_CLEAR_COUNT = 3

# 打印调试信息
DEBUG = True


# =========================
# 巡线稳定性调参
# =========================
# 小车左右摆动频繁：优先减小 LINE_FINE_SPEED_RATIO / LINE_OUTER_SPEED_RATIO。
# 小车修正太慢：适当增大这些比例。
LINE_FINE_SPEED_RATIO = 0.55
LINE_OUTER_SPEED_RATIO = 0.60
LINE_SEARCH_SPEED_RATIO = 0.50

# 每次微调转向持续时间。原程序左大弯存在 0.15s 的长时间旋转，容易造成蛇形摆动。
LINE_FINE_TURN_SEC = 0.004
LINE_OUTER_TURN_SEC = 0.014
LINE_BIG_TURN_SEC = 0.030

# 连续丢线多少次后才真正停车。测试巡线时避免一帧丢线就停住。
LINE_LOST_CONTINUE_COUNT = 20
