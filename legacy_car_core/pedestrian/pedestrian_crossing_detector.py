# -*- coding: utf-8 -*-
"""
行人过马路检测模块

改进点：
1. 用帧差法检测运动物体
2. 加入运动面积阈值
3. 支持 reset()
4. 只检测画面中下方道路区域
"""

import cv2
import numpy as np


class PedestrianCrossingDetector:
    def __init__(self):
        self.prev_gray = None

        # 行人运动面积阈值
        # 如果人走过去检测不到，调小，比如 250
        # 如果人走过去后一直误判有运动，调大，比如 700 / 900
        self.motion_area_threshold = 650

        # 检测区域：画面中下方
        # 如果你摄像头看到的马路在更下面，就把 y1 调大一点
        self.roi_x1_ratio = 0.12
        self.roi_x2_ratio = 0.88
        self.roi_y1_ratio = 0.40
        self.roi_y2_ratio = 0.95

    def reset(self):
        self.prev_gray = None

    def detect(self, frame):
        frame = cv2.resize(frame, (320, 240))

        h, w = frame.shape[:2]

        x1 = int(w * self.roi_x1_ratio)
        x2 = int(w * self.roi_x2_ratio)
        y1 = int(h * self.roi_y1_ratio)
        y2 = int(h * self.roi_y2_ratio)

        roi = frame[y1:y2, x1:x2]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        if self.prev_gray is None:
            self.prev_gray = gray
            return False, {
                "motion_area": 0,
                "roi": (x1, y1, x2 - x1, y2 - y1),
            }

        diff = cv2.absdiff(self.prev_gray, gray)
        self.prev_gray = gray

        _, thresh = cv2.threshold(diff, 35, 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        thresh = cv2.dilate(thresh, kernel, iterations=2)

        contours = cv2.findContours(
            thresh.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )[-2]

        max_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > max_area:
                max_area = area

        has_pedestrian = max_area >= self.motion_area_threshold

        return has_pedestrian, {
            "motion_area": max_area,
            "roi": (x1, y1, x2 - x1, y2 - y1),
        }
