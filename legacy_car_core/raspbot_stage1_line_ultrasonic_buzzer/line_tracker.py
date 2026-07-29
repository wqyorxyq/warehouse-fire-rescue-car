# -*- coding: utf-8 -*-
"""
红外巡线模块（稳定版）。

改动目标：
1. 减少原程序“左右频繁大幅摆动”的问题。
2. 短时间丢线时不立刻停车，而是按上一次看到黑线的方向轻微找线。
3. 真正长时间丢线才停车，避免小车跑到一半突然不动。

说明：
- BLACK / WHITE 仍然从 config.py 读取。
- line_follow_step() 接口保持不变，主程序不用改调用方式。
"""

import time

from config import SPEED, BLACK, WHITE, MAIN_LOOP_DELAY_SEC
from hardware import forward, turn_left, turn_right, safe_stop


# =========================
# 巡线稳定参数：优先调这里
# =========================
# 直线速度系数。小车左右摆动明显时，把主程序 LINE_SPEED 先降到 14~18。
LINE_FORWARD_GAIN = 1.00

# 小偏差修正转向速度系数。越小越稳，越大越灵敏。
LINE_FINE_TURN_GAIN = 0.55

# 大偏差修正转向速度系数。
LINE_BIG_TURN_GAIN = 0.70

# 每次修正的脉冲时间。原程序有 0.05~0.15s 的强转，容易过冲；这里改小。
LINE_FINE_PULSE_SEC = 0.006
LINE_BIG_PULSE_SEC = 0.014

# 全部传感器没看到黑线时，先用上一次方向找线这么久；超过才停车。
LINE_LOST_RECOVERY_SEC = 0.45

# 丢线恢复时的转向速度系数。
LINE_LOST_TURN_GAIN = 0.55

# 打印动作不要太频繁。
_last_seen_time = time.time()
_last_error = 0.0
_last_action = "init"


def _clamp_speed(value, min_speed=8, max_speed=100):
    return max(min_speed, min(max_speed, int(value)))


def read_line_state():
    """
    读取四路巡线传感器状态。

    位解析后映射：
        L1 左外侧
        L2 左内侧
        R1 右内侧
        R2 右外侧
    """
    from hardware import bot  # 延迟引用，便于单独导入时不提前占硬件

    track_data = bot.read_data_array(0x0A, 1)
    track = int(track_data[0])

    x1 = (track >> 3) & 0x01
    x2 = (track >> 2) & 0x01
    x3 = (track >> 1) & 0x01
    x4 = track & 0x01

    return {
        "raw": track,
        "L1": x2,
        "L2": x1,
        "R1": x3,
        "R2": x4,
    }


def _line_error(s):
    """
    计算黑线相对车身中心的位置。
    负数：黑线偏左，需要左修正。
    正数：黑线偏右，需要右修正。
    None：四路都没看到黑线。
    """
    weights = {
        "L1": -3.0,
        "L2": -1.0,
        "R1": 1.0,
        "R2": 3.0,
    }

    active = []
    for key, weight in weights.items():
        if s[key] == BLACK:
            active.append(weight)

    if not active:
        return None

    return sum(active) / float(len(active))



def reset_line_tracker_state():
    """重置巡线器内部历史状态。"""
    global _last_seen_time, _last_error, _last_action

    _last_seen_time = time.time()
    _last_error = 0.0
    _last_action = "init"


def line_follow_step(speed=SPEED, debug=False):
    """
    执行一次稳定巡线控制。
    """
    global _last_seen_time, _last_error, _last_action

    s = read_line_state()
    err = _line_error(s)

    base_speed = _clamp_speed(speed * LINE_FORWARD_GAIN)
    fine_speed = _clamp_speed(speed * LINE_FINE_TURN_GAIN)
    big_speed = _clamp_speed(speed * LINE_BIG_TURN_GAIN)
    lost_speed = _clamp_speed(speed * LINE_LOST_TURN_GAIN)

    now = time.time()
    action = "none"

    if err is None:
        lost_time = now - _last_seen_time

        if lost_time <= LINE_LOST_RECOVERY_SEC:
            # 短时间丢线：按上一次黑线方向轻微找线，不立刻停车。
            if _last_error < -0.2:
                turn_left(lost_speed)
                time.sleep(LINE_BIG_PULSE_SEC)
                action = "line_lost_recover_left"
            elif _last_error > 0.2:
                turn_right(lost_speed)
                time.sleep(LINE_BIG_PULSE_SEC)
                action = "line_lost_recover_right"
            else:
                forward(max(8, int(base_speed * 0.7)))
                time.sleep(LINE_FINE_PULSE_SEC)
                action = "line_lost_forward_search"
        else:
            safe_stop()
            action = "line_lost_stop"

    else:
        _last_seen_time = now
        _last_error = err

        # 误差接近 0，直接前进。
        if abs(err) <= 0.35:
            forward(base_speed)
            action = "forward_center"

        # 小偏差：低速短脉冲微调，减少左右摆动。
        elif err < 0:
            if abs(err) >= 2.2:
                turn_left(big_speed)
                time.sleep(LINE_BIG_PULSE_SEC)
                action = "left_big_adjust"
            else:
                turn_left(fine_speed)
                time.sleep(LINE_FINE_PULSE_SEC)
                action = "fine_left"

        else:
            if abs(err) >= 2.2:
                turn_right(big_speed)
                time.sleep(LINE_BIG_PULSE_SEC)
                action = "right_big_adjust"
            else:
                turn_right(fine_speed)
                time.sleep(LINE_FINE_PULSE_SEC)
                action = "fine_right"

    _last_action = action

    if debug:
        print(
            f"line: L1={s['L1']}, L2={s['L2']}, R1={s['R1']}, R2={s['R2']}, "
            f"raw={s['raw']}, err={err}, action={action}"
        )

    time.sleep(MAIN_LOOP_DELAY_SEC)
    return action, s


if __name__ == "__main__":
    print("红外巡线稳定版单模块测试：Ctrl+C 退出")
    try:
        while True:
            line_follow_step(speed=SPEED, debug=True)
    except KeyboardInterrupt:
        print("\n巡线测试结束")
    finally:
        safe_stop()
