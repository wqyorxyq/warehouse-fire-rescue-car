# -*- coding: utf-8 -*-
"""
红绿灯颜色识别模块
功能：
1. 输入摄像头画面 frame
2. 输出 red / green / none
"""

import cv2
import numpy as np


# 红色 HSV 范围，红色需要两段
RED_LOWER_1 = np.array([0, 80, 80])
RED_UPPER_1 = np.array([10, 255, 255])

RED_LOWER_2 = np.array([156, 80, 80])
RED_UPPER_2 = np.array([179, 255, 255])

# 绿色 HSV 范围
GREEN_LOWER = np.array([35, 80, 80])
GREEN_UPPER = np.array([85, 255, 255])

# 最小识别面积，小于这个值认为不是红绿灯
MIN_COLOR_AREA = 500

# 两种颜色面积差距不明显时，不做判断
AREA_RATIO = 1.2


def _clean_mask(mask):
    """
    对颜色掩膜做去噪处理。
    """
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    return mask


def _largest_contour_area(mask):
    """
    返回 mask 中最大色块面积。
    """
    contours = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    if len(contours) == 0:
        return 0

    cnt = max(contours, key=cv2.contourArea)
    return cv2.contourArea(cnt)


def detect_traffic_light(frame):
    """
    识别红绿灯。

    返回：
        signal: "red" / "green" / "none"
        info: 调试信息
    """
    frame = cv2.resize(frame, (320, 240))

    # 可以只识别画面中上区域，减少地面、黑线等干扰
    h, w = frame.shape[:2]
    roi = frame[0:int(h * 0.75), int(w * 0.1):int(w * 0.9)]

    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    red_mask_1 = cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1)
    red_mask_2 = cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2)
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

    green_mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)

    red_mask = _clean_mask(red_mask)
    green_mask = _clean_mask(green_mask)

    red_area = _largest_contour_area(red_mask)
    green_area = _largest_contour_area(green_mask)

    signal = "none"

    if red_area >= MIN_COLOR_AREA or green_area >= MIN_COLOR_AREA:
        if red_area > green_area * AREA_RATIO:
            signal = "red"
        elif green_area > red_area * AREA_RATIO:
            signal = "green"
        else:
            signal = "none"

    info = {
        "red_area": red_area,
        "green_area": green_area,
    }

    return signal, info
