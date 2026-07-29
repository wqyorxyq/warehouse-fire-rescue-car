# -*- coding: utf-8 -*-
"""
注意行人标识牌识别模块

返回：
    "pedestrian_warning" / "none"
"""

import cv2
import numpy as np


# 黄色范围：比之前略收紧，减少误识别
YELLOW_LOWER = np.array([18, 80, 90])
YELLOW_UPPER = np.array([38, 255, 255])

# 黑色范围：用于判断牌子里面是否有黑色图案或边框
BLACK_LOWER = np.array([0, 0, 0])
BLACK_UPPER = np.array([179, 255, 105])

# 黄色面积阈值
# 如果注意行人牌靠近时 yellow_area 有 3000 多，这里建议 1000~1500
MIN_YELLOW_AREA = 1500

# 黑色像素阈值，防止普通黄色物体误触发
MIN_BLACK_AREA = 88

# 标识牌宽高比范围
MIN_ASPECT_RATIO = 0.65
MAX_ASPECT_RATIO = 1.55

# 黄色区域填充比例
# 三角/菱形警告牌一般不会把整个矩形框填满
MIN_FILL_RATIO = 0.25
MAX_FILL_RATIO = 0.75


def _clean_mask(mask):
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def detect_pedestrian_warning_sign(frame):
    """
    检测注意行人标识牌。

    参数：
        frame: 摄像头画面

    返回：
        sign: "pedestrian_warning" / "none"
        info: 调试信息
    """
    frame = cv2.resize(frame, (320, 240))

    h, w = frame.shape[:2]

    # 只看画面中上区域，减少地面黑线、车身、桌面颜色干扰
    x_offset = int(w * 0.08)
    y_offset = 0
    roi = frame[0:int(h * 0.80), x_offset:int(w * 0.92)]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    yellow_mask = _clean_mask(yellow_mask)

    contours = cv2.findContours(
        yellow_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    best = None

    for cnt in contours:
        yellow_area = cv2.contourArea(cnt)

        if yellow_area < MIN_YELLOW_AREA:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)

        if bw <= 0 or bh <= 0:
            continue

        aspect_ratio = bw / float(bh)
        rect_area = bw * bh
        fill_ratio = yellow_area / float(rect_area)

        if not (MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO):
            continue

        if not (MIN_FILL_RATIO <= fill_ratio <= MAX_FILL_RATIO):
            continue

        sign_roi = roi[y:y + bh, x:x + bw]
        hsv_sign = cv2.cvtColor(sign_roi, cv2.COLOR_BGR2HSV)

        black_mask = cv2.inRange(hsv_sign, BLACK_LOWER, BLACK_UPPER)
        black_mask = _clean_mask(black_mask)

        black_area = cv2.countNonZero(black_mask)

        if black_area < MIN_BLACK_AREA:
            continue

        score = yellow_area + black_area * 2

        if best is None or score > best["score"]:
            best = {
                "score": score,
                "yellow_area": yellow_area,
                "black_area": black_area,
                "bbox": (x + x_offset, y + y_offset, bw, bh),
                "aspect_ratio": aspect_ratio,
                "fill_ratio": fill_ratio,
            }

    if best is None:
        return "none", {
            "yellow_area": 0,
            "black_area": 0,
            "bbox": None,
            "aspect_ratio": 0,
            "fill_ratio": 0,
            "score": 0,
        }

    return "pedestrian_warning", best
