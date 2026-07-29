# -*- coding: utf-8 -*-
"""
交通标识识别模块
功能：
    识别直行、左转、右转、掉头四种蓝底白箭头标志

返回：
    "straight" / "left" / "right" / "uturn" / "none"
"""

import os
import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

TEMPLATE_FILES = {
    "straight": "straight.png",
    "left": "left.png",
    "right": "right.png",
    "uturn": "uturn.png",
}

# 蓝色交通标志 HSV 范围
BLUE_LOWER = np.array([90, 60, 40])
BLUE_UPPER = np.array([135, 255, 255])

# 白色箭头 HSV 范围
WHITE_LOWER = np.array([0, 0, 150])
WHITE_UPPER = np.array([179, 90, 255])

# 匹配尺寸
MATCH_SIZE = 120

# 画面中蓝色标志最小面积，太小认为没识别到
MIN_BLUE_AREA = 800

# 模板匹配阈值，识别不稳定时可以适当降低，比如 0.15
MATCH_THRESHOLD = 0.20

# 第一名和第二名分数差距太小，就认为不确定
SCORE_MARGIN = 0.02


def _clean_mask(mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _find_blue_roi(image):
    """
    从画面中找最大的蓝色圆形标识区域。
    返回 roi, bbox, area
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
    blue_mask = _clean_mask(blue_mask)

    contours = cv2.findContours(
        blue_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    if len(contours) == 0:
        return None, None, 0

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)

    if area < MIN_BLUE_AREA:
        return None, None, area

    x, y, w, h = cv2.boundingRect(cnt)

    # 过滤过扁、过长的蓝色干扰
    ratio = w / float(h)
    if ratio < 0.65 or ratio > 1.55:
        return None, None, area

    margin = 8
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(image.shape[1], x + w + margin)
    y2 = min(image.shape[0], y + h + margin)

    roi = image[y1:y2, x1:x2]
    bbox = (x1, y1, x2 - x1, y2 - y1)

    return roi, bbox, area


def _preprocess_sign_image(image):
    """
    将交通标识图片转成标准白色箭头 mask。
    为了避免白色背景干扰，只保留蓝色圆形内部区域的白色部分。
    """
    roi, _, _ = _find_blue_roi(image)

    # 模板图有时已经裁剪很干净，找不到蓝色时直接用原图
    if roi is None:
        roi = image

    roi = cv2.resize(roi, (MATCH_SIZE, MATCH_SIZE))

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    blue_mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
    blue_mask = _clean_mask(blue_mask)

    white_mask = cv2.inRange(hsv, WHITE_LOWER, WHITE_UPPER)
    white_mask = _clean_mask(white_mask)

    contours = cv2.findContours(
        blue_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )[-2]

    # 生成一个内部圆形 mask，尽量去掉外圈和背景
    circle_mask = np.zeros((MATCH_SIZE, MATCH_SIZE), dtype=np.uint8)

    if len(contours) > 0:
        cnt = max(contours, key=cv2.contourArea)
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        radius = int(radius * 0.82)
        cv2.circle(circle_mask, (int(cx), int(cy)), radius, 255, -1)
    else:
        cv2.circle(circle_mask, (MATCH_SIZE // 2, MATCH_SIZE // 2), 50, 255, -1)

    white_mask = cv2.bitwise_and(white_mask, circle_mask)

    return white_mask


def _load_templates():
    templates = {}

    for sign_name, filename in TEMPLATE_FILES.items():
        path = os.path.join(TEMPLATE_DIR, filename)
        img = cv2.imread(path)

        if img is None:
            raise FileNotFoundError(
                f"没有找到模板图片：{path}\n"
                f"请确认 templates 文件夹下有 {filename}"
            )

        mask = _preprocess_sign_image(img)

        if cv2.countNonZero(mask) < 50:
            raise ValueError(f"模板 {filename} 提取白色箭头失败，请检查图片是否清晰")

        templates[sign_name] = mask

    return templates


_TEMPLATES = None


def get_templates():
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = _load_templates()
    return _TEMPLATES


def detect_traffic_sign(frame):
    """
    输入摄像头画面，返回：
        sign: "straight" / "left" / "right" / "uturn" / "none"
        info: 调试信息
    """
    frame = cv2.resize(frame, (320, 240))

    roi, bbox, blue_area = _find_blue_roi(frame)

    if roi is None:
        return "none", {
            "blue_area": blue_area,
            "best_score": 0,
            "scores": {},
            "bbox": None,
        }

    roi_mask = _preprocess_sign_image(roi)

    if cv2.countNonZero(roi_mask) < 50:
        return "none", {
            "blue_area": blue_area,
            "best_score": 0,
            "scores": {},
            "bbox": bbox,
        }

    templates = get_templates()

    scores = {}

    for sign_name, template_mask in templates.items():
        result = cv2.matchTemplate(
            roi_mask,
            template_mask,
            cv2.TM_CCOEFF_NORMED
        )

        score = float(result[0][0])

        if np.isnan(score):
            score = -1

        scores[sign_name] = score

    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    best_sign, best_score = sorted_scores[0]
    second_score = sorted_scores[1][1]

    if best_score < MATCH_THRESHOLD:
        sign = "none"
    elif best_score - second_score < SCORE_MARGIN:
        sign = "none"
    else:
        sign = best_sign

    info = {
        "blue_area": blue_area,
        "best_score": best_score,
        "scores": scores,
        "bbox": bbox,
    }

    return sign, info
