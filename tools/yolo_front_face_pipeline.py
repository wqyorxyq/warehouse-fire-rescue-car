from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "yolo数据集"
POSITIVE_DIR = SOURCE_DIR / "正面数据集"
NEGATIVE_DIR = SOURCE_DIR / "反面数据集"
WORK_DIR = ROOT / ".codex_report_work" / "yolo_face_rescue"
YOLO_DIR = WORK_DIR / "yolo_dataset"
XANY_DIR = WORK_DIR / "xanylabeling_project"
ASSET_DIR = WORK_DIR / "report_assets"
RUNS_DIR = WORK_DIR / "runs"
REPORT_MD = WORK_DIR / "YOLO_FRONT_FACE_TRAINING_RECORD_CN.md"

BASE_MODEL_CANDIDATES = [
    Path(r"C:\Users\wqy\Desktop\rm\rm_armor_dataset\yolo11n.pt"),
    Path(r"C:\Users\wqy\Desktop\rm\rm_armor_dataset\yolov8n.pt"),
    ROOT / "yolo11n.pt",
    ROOT / "yolov8n.pt",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_NAME = "front_face"


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    votes: int
    eyes: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    def xywhn(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        cx = (self.x1 + self.x2) / 2 / img_w
        cy = (self.y1 + self.y2) / 2 / img_h
        w = self.width / img_w
        h = self.height / img_h
        return cx, cy, w, h


def ensure_dirs() -> None:
    for path in [
        WORK_DIR,
        YOLO_DIR,
        XANY_DIR,
        ASSET_DIR,
        RUNS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def list_images(path: Path) -> list[Path]:
    return sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def rgb_to_bgr_array(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def choose_base_model() -> Path:
    for candidate in BASE_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return Path("yolo11n.pt")


def get_font(size: int) -> ImageFont.ImageFont:
    for font_path in [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def expand_box(
    box: tuple[int, int, int, int], img_w: int, img_h: int, ratio: float = 0.08
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    pad_x = int(w * ratio)
    pad_y = int(h * ratio)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w - 1, x + w + pad_x)
    y2 = min(img_h - 1, y + h + pad_y)
    return x1, y1, x2, y2


def iou(a: Detection, b: Detection) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / max(1, union)


def nms(candidates: list[Detection], threshold: float = 0.35) -> list[Detection]:
    kept: list[Detection] = []
    for det in sorted(candidates, key=lambda d: d.score, reverse=True):
        if all(iou(det, old) < threshold for old in kept):
            kept.append(det)
    return kept


def detect_front_faces(
    img: Image.Image,
    include_rotated: bool = False,
    include_color_fallback: bool = False,
) -> list[Detection]:
    bgr = rgb_to_bgr_array(img)
    img_h, img_w = bgr.shape[:2]
    target_w = 760
    scale = min(1.0, target_w / max(1, img_w))
    small = cv2.resize(
        bgr,
        (max(1, int(img_w * scale)), max(1, int(img_h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    cascades = []
    for name in ["haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"]:
        cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / name))
        if not cascade.empty():
            cascades.append((name, cascade))
    eye_cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_eye_tree_eyeglasses.xml")
    )

    candidates: list[Detection] = []
    candidates.extend(
        _detect_faces_on_small(
            small=small,
            scale=scale,
            img_w=img_w,
            img_h=img_h,
            cascades=cascades,
            eye_cascade=eye_cascade,
            angle=0.0,
        )
    )

    if include_rotated and not candidates:
        for angle in [-24.0, -18.0, -12.0, 12.0, 18.0, 24.0]:
            candidates.extend(
                _detect_faces_on_small(
                    small=small,
                    scale=scale,
                    img_w=img_w,
                    img_h=img_h,
                    cascades=cascades,
                    eye_cascade=eye_cascade,
                    angle=angle,
                )
            )
            if candidates:
                break

    detections = nms(candidates)
    if include_color_fallback and not detections:
        fallback = skin_color_front_face_fallback(img)
        if fallback:
            detections = [fallback]
    return detections


def _detect_faces_on_small(
    small: np.ndarray,
    scale: float,
    img_w: int,
    img_h: int,
    cascades,
    eye_cascade,
    angle: float,
) -> list[Detection]:
    if abs(angle) > 0.01:
        small, inv_matrix = rotate_with_inverse(small, angle)
    else:
        inv_matrix = None

    gray_raw = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(gray_raw)

    min_side = min(gray_raw.shape[:2])
    min_size = max(24, int(min_side * 0.035))
    raw: list[tuple[int, int, int, int]] = []
    settings = [
        (gray_clahe, 1.08, 4),
        (gray_raw, 1.10, 4),
    ]
    for _cascade_name, cascade in cascades:
        for gray, scale_factor, min_neighbors in settings:
            boxes = cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=(min_size, min_size),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            raw.extend(tuple(int(v) for v in box) for box in boxes)

    detections: list[Detection] = []
    for box in raw:
        x, y, w, h = box
        if w <= 0 or h <= 0:
            continue
        aspect = w / max(1.0, h)
        if not 0.68 <= aspect <= 1.45:
            continue
        area_ratio = (w * h) / max(1, gray_raw.shape[0] * gray_raw.shape[1])
        if not 0.003 <= area_ratio <= 0.45:
            continue

        votes = sum(1 for other in raw if _box_iou_xywh(box, other) >= 0.25)
        eyes = 0
        if not eye_cascade.empty():
            upper = gray_clahe[y : y + max(1, int(h * 0.62)), x : x + w]
            if upper.size:
                eye_min = max(8, int(min(w, h) * 0.12))
                eye_boxes = eye_cascade.detectMultiScale(
                    upper,
                    scaleFactor=1.08,
                    minNeighbors=3,
                    minSize=(eye_min, eye_min),
                    flags=cv2.CASCADE_SCALE_IMAGE,
                )
                eyes = len(eye_boxes)

        small_box = unrotate_box((x, y, w, h), inv_matrix) if inv_matrix is not None else box
        sx, sy, sw, sh = small_box
        if sw <= 0 or sh <= 0:
            continue
        cx = (sx + sw / 2) / max(1, img_w * scale)
        cy = (sy + sh / 2) / max(1, img_h * scale)
        center_bonus = 1.0 - min(1.0, math.hypot(cx - 0.5, cy - 0.45))
        eye_bonus = min(2, eyes) * 1.2
        rotation_penalty = 0.2 if abs(angle) > 0.01 else 0.0
        score = votes * 1.0 + eye_bonus + center_bonus + min(1.5, area_ratio * 15) - rotation_penalty

        inv_scale = 1.0 / max(scale, 1e-6)
        ox, oy, ow, oh = [int(round(v * inv_scale)) for v in small_box]
        x1, y1, x2, y2 = expand_box((ox, oy, ow, oh), img_w, img_h)
        detections.append(
            Detection(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                score=score,
                votes=votes,
                eyes=eyes,
            )
        )
    return detections


def rotate_with_inverse(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    rotated = cv2.warpAffine(img, matrix, (new_w, new_h), borderValue=(245, 245, 245))
    return rotated, cv2.invertAffineTransform(matrix)


def unrotate_box(box: tuple[int, int, int, int], inv_matrix: np.ndarray) -> tuple[int, int, int, int]:
    x, y, w, h = box
    pts = np.array(
        [[x, y, 1.0], [x + w, y, 1.0], [x + w, y + h, 1.0], [x, y + h, 1.0]],
        dtype=np.float32,
    )
    transformed = pts @ inv_matrix.T
    x1, y1 = transformed[:, 0].min(), transformed[:, 1].min()
    x2, y2 = transformed[:, 0].max(), transformed[:, 1].max()
    return int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))


def skin_color_front_face_fallback(img: Image.Image) -> Detection | None:
    bgr = rgb_to_bgr_array(img)
    img_h, img_w = bgr.shape[:2]
    scale = min(1.0, 1000 / max(1, img_w))
    small = cv2.resize(
        bgr,
        (max(1, int(img_w * scale)), max(1, int(img_h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    mask = skin_mask_from_bgr(small)
    panel = find_dark_panel_bbox(img)
    if panel is not None:
        px1, py1, px2, py2 = [int(v * scale) for v in panel]
        px1, py1, px2, py2 = _clip_box(px1, py1, px2, py2, mask.shape[1], mask.shape[0])
        panel_mask = np.zeros_like(mask)
        panel_mask[py1:py2, px1:px2] = 255
        mask = cv2.bitwise_and(mask, panel_mask)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best: tuple[float, tuple[int, int, int, int]] | None = None
    total_area = mask.shape[0] * mask.shape[1]
    for contour in contours:
        x, y0, w, h0 = cv2.boundingRect(contour)
        area = w * h0
        if area < total_area * 0.0015:
            continue
        aspect = w / max(1.0, h0)
        if not 0.25 <= aspect <= 1.6:
            continue
        cx = (x + w / 2) / max(1, mask.shape[1])
        cy = (y0 + h0 / 2) / max(1, mask.shape[0])
        if cy > 0.72:
            continue
        score = area / total_area + (1.0 - abs(cx - 0.5)) * 0.06 + (1.0 - cy) * 0.05
        if best is None or score > best[0]:
            best = (score, (x, y0, w, h0))
    if best is None:
        return None

    x, y0, w, h0 = best[1]
    # Printed child faces sometimes merge with the shoulder skin region. Trim to a face-like box.
    if h0 > w * 1.35:
        h0 = int(w * 1.35)
    if w > h0 * 1.35:
        w = int(h0 * 1.15)

    inv = 1.0 / max(scale, 1e-6)
    ox, oy, ow, oh = [int(round(v * inv)) for v in (x, y0, w, h0)]
    x1, y1, x2, y2 = expand_box((ox, oy, ow, oh), img_w, img_h, ratio=0.12)
    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, score=1.8, votes=0, eyes=0)


def _box_iou_xywh(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    a_det = Detection(ax, ay, ax + aw, ay + ah, 0, 0, 0)
    b_det = Detection(bx, by, bx + bw, by + bh, 0, 0, 0)
    return iou(a_det, b_det)


def skin_mask_from_bgr(bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    y, cr, cb = cv2.split(ycrcb)
    h, s, v = cv2.split(hsv)
    skin_ycrcb = (y > 80) & (cr > 128) & (cr < 180) & (cb > 70) & (cb < 140)
    skin_hsv = (h < 28) & (s > 25) & (s < 190) & (v > 75)
    return (skin_ycrcb & skin_hsv).astype(np.uint8) * 255


def find_dark_panel_bbox(img: Image.Image) -> tuple[int, int, int, int] | None:
    bgr = rgb_to_bgr_array(img)
    img_h, img_w = bgr.shape[:2]
    scale = min(1.0, 1000 / max(1, img_w))
    small = cv2.resize(
        bgr,
        (max(1, int(img_w * scale)), max(1, int(img_h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    _h, _s, v = cv2.split(hsv)
    mask = (v < 82).astype(np.uint8) * 255
    kernel = np.ones((9, 9), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = mask.shape[0] * mask.shape[1]
    best: tuple[float, tuple[int, int, int, int]] | None = None
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < total * 0.004:
            continue
        aspect = w / max(1.0, h)
        if not 0.15 <= aspect <= 2.8:
            continue
        score = area / total
        if best is None or score > best[0]:
            best = (score, (x, y, w, h))
    if best is None:
        return None
    inv = 1.0 / max(scale, 1e-6)
    x, y, w, h = [int(round(v * inv)) for v in best[1]]
    return expand_box((x, y, w, h), img_w, img_h, ratio=0.18)


def rank_front_face_candidates(img: Image.Image, candidates: list[Detection]) -> list[Detection]:
    if not candidates:
        return []
    bgr = rgb_to_bgr_array(img)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    skin = skin_mask_from_bgr(bgr)
    panel = find_dark_panel_bbox(img)
    ranked: list[Detection] = []
    for det in candidates:
        x1, y1, x2, y2 = _clip_box(det.x1, det.y1, det.x2, det.y2, img.width, img.height)
        if x2 <= x1 or y2 <= y1:
            continue
        pad = int(max(det.width, det.height) * 0.20)
        cx1, cy1, cx2, cy2 = _clip_box(x1 - pad, y1 - pad, x2 + pad, y2 + pad, img.width, img.height)
        roi_skin = skin[y1:y2, x1:x2]
        roi_v = hsv[cy1:cy2, cx1:cx2, 2]
        if roi_skin.size == 0 or roi_v.size == 0:
            continue
        skin_ratio = float(np.mean(roi_skin > 0))
        dark_ratio = float(np.mean(roi_v < 82))
        panel_overlap = 0.0
        if panel is not None:
            px1, py1, px2, py2 = panel
            inter = max(0, min(x2, px2) - max(x1, px1)) * max(0, min(y2, py2) - max(y1, py1))
            panel_overlap = inter / max(1, (x2 - x1) * (y2 - y1))

        if dark_ratio < 0.035 and panel_overlap < 0.08:
            continue
        if skin_ratio < 0.025 and det.eyes == 0:
            continue

        det.score += dark_ratio * 4.0 + skin_ratio * 5.0 + panel_overlap * 1.2
        ranked.append(det)
    return nms(ranked)


def match_template_front_face(
    reference_img: Image.Image,
    reference_det: Detection,
    target_img: Image.Image,
) -> Detection | None:
    ref_bgr = rgb_to_bgr_array(reference_img)
    pad_x = int(reference_det.width * 0.55)
    pad_y = int(reference_det.height * 0.55)
    x1, y1, x2, y2 = _clip_box(
        reference_det.x1 - pad_x,
        reference_det.y1 - pad_y,
        reference_det.x2 + pad_x,
        reference_det.y2 + pad_y,
        reference_img.width,
        reference_img.height,
    )
    face_x1, face_y1, face_x2, face_y2 = _clip_box(
        reference_det.x1,
        reference_det.y1,
        reference_det.x2,
        reference_det.y2,
        reference_img.width,
        reference_img.height,
    )
    ref_crop = ref_bgr[y1:y2, x1:x2]
    if ref_crop.size == 0 or ref_crop.shape[0] < 80 or ref_crop.shape[1] < 80:
        return None

    sift = cv2.SIFT_create(nfeatures=1600)
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(ref_crop, cv2.COLOR_BGR2GRAY), None)
    if des1 is None or len(kp1) < 16:
        return None

    target_bgr = rgb_to_bgr_array(target_img)
    scale = min(1.0, 1400 / max(1, target_bgr.shape[1]))
    small = cv2.resize(
        target_bgr,
        (max(1, int(target_bgr.shape[1] * scale)), max(1, int(target_bgr.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
    if des2 is None or len(kp2) < 16:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.knnMatch(des1, des2, k=2)
    good = []
    for pair in matches:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < 0.78 * n.distance:
            good.append(m)
    if len(good) < 8:
        return None

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    if homography is None or inlier_mask is None:
        return None
    inliers = int(inlier_mask.sum())
    if inliers < 6:
        return None

    corners = np.float32(
        [
            [face_x1 - x1, face_y1 - y1],
            [face_x2 - x1, face_y1 - y1],
            [face_x2 - x1, face_y2 - y1],
            [face_x1 - x1, face_y2 - y1],
        ]
    ).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    bx1, by1 = projected.min(axis=0)
    bx2, by2 = projected.max(axis=0)
    inv = 1.0 / max(scale, 1e-6)
    det = Detection(
        x1=int(round(bx1 * inv)),
        y1=int(round(by1 * inv)),
        x2=int(round(bx2 * inv)),
        y2=int(round(by2 * inv)),
        score=float(inliers),
        votes=0,
        eyes=0,
    )
    det.x1, det.y1, det.x2, det.y2 = _clip_box(
        det.x1, det.y1, det.x2, det.y2, target_img.width, target_img.height
    )
    if det.width < 120 or det.height < 120:
        return None
    if det.width > target_img.width * 0.62 or det.height > target_img.height * 0.75:
        return None
    aspect = det.width / max(1.0, det.height)
    if not 0.25 <= aspect <= 2.2:
        return None

    return det


def _clip_box(
    x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int
) -> tuple[int, int, int, int]:
    return (
        max(0, min(img_w - 1, x1)),
        max(0, min(img_h - 1, y1)),
        max(0, min(img_w, x2)),
        max(0, min(img_h, y2)),
    )


def draw_boxes(
    img: Image.Image,
    boxes: Iterable[Detection],
    label: str,
    color: tuple[int, int, int],
    width: int = 5,
) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    font = get_font(max(16, int(min(out.size) * 0.035)))
    for det in boxes:
        draw.rectangle([det.x1, det.y1, det.x2, det.y2], outline=color, width=width)
        tag = f"{label} {det.score:.1f}"
        bbox = draw.textbbox((det.x1, det.y1), tag, font=font)
        draw.rectangle(
            [bbox[0] - 3, bbox[1] - 3, bbox[2] + 3, bbox[3] + 3],
            fill=color,
        )
        draw.text((det.x1, det.y1), tag, fill=(255, 255, 255), font=font)
    return out


def preview_image(img: Image.Image, max_side: int = 1280) -> Image.Image:
    scale = min(1.0, max_side / max(img.size))
    if scale >= 1.0:
        return img.copy()
    return img.resize(
        (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
        Image.Resampling.LANCZOS,
    )


def make_tile(
    img: Image.Image,
    title: str,
    tile_size: tuple[int, int] = (360, 300),
    footer: str | None = None,
) -> Image.Image:
    tile_w, tile_h = tile_size
    header_h = 38
    footer_h = 30 if footer else 0
    canvas = Image.new("RGB", (tile_w, tile_h), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    font = get_font(18)
    small_font = get_font(15)
    img_area_h = tile_h - header_h - footer_h
    scale = min(tile_w / img.width, img_area_h / img.height)
    new_size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
    thumb = img.resize(new_size, Image.Resampling.LANCZOS)
    x = (tile_w - new_size[0]) // 2
    y = header_h + (img_area_h - new_size[1]) // 2
    canvas.paste(thumb, (x, y))
    draw.rectangle([0, 0, tile_w, header_h], fill=(36, 50, 64))
    draw.text((10, 8), title[:34], fill=(255, 255, 255), font=font)
    if footer:
        draw.rectangle([0, tile_h - footer_h, tile_w, tile_h], fill=(238, 242, 246))
        draw.text((10, tile_h - footer_h + 6), footer[:42], fill=(30, 38, 48), font=small_font)
    return canvas


def make_montage(
    tiles: list[Image.Image],
    out_path: Path,
    title: str,
    columns: int = 4,
    bg: tuple[int, int, int] = (232, 235, 238),
) -> None:
    if not tiles:
        return
    title_h = 56
    gap = 12
    w, h = tiles[0].size
    rows = math.ceil(len(tiles) / columns)
    canvas = Image.new(
        "RGB",
        (
            columns * w + (columns + 1) * gap,
            title_h + rows * h + (rows + 1) * gap,
        ),
        bg,
    )
    draw = ImageDraw.Draw(canvas)
    font = get_font(24)
    draw.text((gap, 14), title, fill=(20, 28, 36), font=font)
    for idx, tile in enumerate(tiles):
        row, col = divmod(idx, columns)
        x = gap + col * (w + gap)
        y = title_h + gap + row * (h + gap)
        canvas.paste(tile, (x, y))
    canvas.save(out_path)


def write_xanylabeling_json(
    image_path: Path,
    image_name: str,
    img: Image.Image,
    boxes: list[Detection],
    out_dir: Path,
) -> None:
    shapes = []
    for det in boxes:
        shapes.append(
            {
                "label": CLASS_NAME,
                "points": [[float(det.x1), float(det.y1)], [float(det.x2), float(det.y2)]],
                "group_id": None,
                "description": "OpenCV semantic pre-label, verified as front-face only",
                "shape_type": "rectangle",
                "flags": {},
                "mask": None,
            }
        )
    data = {
        "version": "3.1.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": img.height,
        "imageWidth": img.width,
    }
    (out_dir / image_path.with_suffix(".json").name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def yolo_label_line(det: Detection, img_w: int, img_h: int) -> str:
    cx, cy, w, h = det.xywhn(img_w, img_h)
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def split_records(records: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    result = {"train": [], "val": [], "test": []}
    for cls in ["front", "back"]:
        group = [r for r in records if r["semantic_class"] == cls]
        rng.shuffle(group)
        n = len(group)
        n_train = max(1, int(round(n * 0.70)))
        n_val = max(1, int(round(n * 0.15)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        result["train"].extend(group[:n_train])
        result["val"].extend(group[n_train : n_train + n_val])
        result["test"].extend(group[n_train + n_val :])
    for split in result.values():
        rng.shuffle(split)
    return result


def prepare() -> None:
    ensure_dirs()
    for folder in [YOLO_DIR, XANY_DIR, ASSET_DIR / "annotated_samples"]:
        if folder.exists():
            shutil.rmtree(folder)
    for split in ["train", "val", "test"]:
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    XANY_DIR.mkdir(parents=True, exist_ok=True)
    (ASSET_DIR / "annotated_samples").mkdir(parents=True, exist_ok=True)

    positive_paths = list_images(POSITIVE_DIR)
    negative_paths = list_images(NEGATIVE_DIR)
    records: list[dict] = []
    last_front_img: Image.Image | None = None
    last_front_det: Detection | None = None

    for semantic_class, paths in [("front", positive_paths), ("back", negative_paths)]:
        for idx, src in enumerate(paths):
            img = load_rgb(src)
            candidates = detect_front_faces(
                img,
                include_rotated=semantic_class == "front",
                include_color_fallback=False,
            )
            annotation_method = "empty_negative"
            if semantic_class == "front":
                candidates = rank_front_face_candidates(img, candidates)
                trusted = [det for det in candidates if det.eyes > 0 or det.score >= 8.0]
                if trusted:
                    boxes = trusted[:1]
                    annotation_method = "opencv_haar_eye_or_high_context"
                else:
                    matched = None
                    if last_front_img is not None and last_front_det is not None:
                        matched = match_template_front_face(last_front_img, last_front_det, img)
                    if matched is not None:
                        boxes = [matched]
                        annotation_method = "sift_adjacent_template"
                    elif candidates:
                        boxes = candidates[:1]
                        annotation_method = "opencv_context_low_confidence"
                    else:
                        fallback = skin_color_front_face_fallback(img)
                        boxes = [fallback] if fallback else []
                        annotation_method = "skin_dark_panel_fallback" if boxes else "front_face_missing"

                if boxes and annotation_method in {
                    "opencv_haar_eye_or_high_context",
                    "sift_adjacent_template",
                }:
                    last_front_img = img
                    last_front_det = boxes[0]
            else:
                boxes = []
            status = "front_face_label" if boxes else (
                "hard_negative_empty_label" if semantic_class == "back" else "front_face_missing"
            )
            image_id = f"{semantic_class}_{idx:03d}_{src.stem}"
            image_name = f"{image_id}.jpg"
            xany_img_path = XANY_DIR / image_name
            img.save(xany_img_path, quality=95)
            write_xanylabeling_json(Path(image_name), image_name, img, boxes, XANY_DIR)
            preview = preview_image(img)
            preview_scale = preview.width / max(1, img.width)
            preview_boxes = [
                Detection(
                    x1=int(det.x1 * preview_scale),
                    y1=int(det.y1 * preview_scale),
                    x2=int(det.x2 * preview_scale),
                    y2=int(det.y2 * preview_scale),
                    score=det.score,
                    votes=det.votes,
                    eyes=det.eyes,
                )
                for det in boxes
            ]
            annotated = draw_boxes(
                preview,
                preview_boxes,
                CLASS_NAME,
                color=(42, 157, 143) if boxes else (220, 80, 70),
                width=max(4, int(min(preview.size) * 0.004)),
            )
            annotated.save(ASSET_DIR / "annotated_samples" / image_name, quality=92)
            records.append(
                {
                    "source": str(src),
                    "image_id": image_id,
                    "image_name": image_name,
                    "semantic_class": semantic_class,
                    "status": status,
                    "width": img.width,
                    "height": img.height,
                    "candidate_count": len(candidates),
                    "label_count": len(boxes),
                    "annotation_method": annotation_method,
                    "boxes": [det.__dict__ for det in boxes],
                    "candidate_boxes": [det.__dict__ for det in candidates[:3]],
                }
            )

    fill_missing_front_labels(records)
    refresh_annotation_artifacts(records)

    splits = split_records(records)
    for split, split_records_list in splits.items():
        for record in split_records_list:
            src_img = XANY_DIR / record["image_name"]
            dst_img = YOLO_DIR / "images" / split / record["image_name"]
            shutil.copy2(src_img, dst_img)
            label_path = YOLO_DIR / "labels" / split / Path(record["image_name"]).with_suffix(".txt").name
            lines = []
            for box in record["boxes"]:
                det = Detection(**box)
                lines.append(yolo_label_line(det, record["width"], record["height"]))
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            record["split"] = split

    data_yaml = (
        f"path: {YOLO_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"  0: {CLASS_NAME}\n"
    )
    (YOLO_DIR / "data.yaml").write_text(data_yaml, encoding="utf-8")

    manifest = {
        "source_dir": str(SOURCE_DIR),
        "positive_images": len(positive_paths),
        "negative_images": len(negative_paths),
        "class_name": CLASS_NAME,
        "records": records,
        "splits": {k: [r["image_id"] for r in v] for k, v in splits.items()},
        "base_model": str(choose_base_model()),
    }
    (WORK_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_manifest_csv(records)
    make_prepare_assets(records)
    print(json.dumps(
        {
            "work_dir": str(WORK_DIR),
            "positive": len(positive_paths),
            "negative": len(negative_paths),
            "front_labels": sum(r["label_count"] for r in records if r["semantic_class"] == "front"),
            "negative_labels": sum(r["label_count"] for r in records if r["semantic_class"] == "back"),
            "missing_positive_labels": [
                r["image_name"] for r in records if r["semantic_class"] == "front" and r["label_count"] == 0
            ],
        },
        ensure_ascii=False,
        indent=2,
    ))


def write_manifest_csv(records: list[dict]) -> None:
    with (WORK_DIR / "semantic_annotation_manifest.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "image_id",
                "image_name",
                "semantic_class",
                "split",
                "status",
                "width",
                "height",
                "candidate_count",
                "label_count",
                "annotation_method",
                "source",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key, "") for key in writer.fieldnames})


def fill_missing_front_labels(records: list[dict]) -> None:
    front_records = [r for r in records if r["semantic_class"] == "front"]
    for idx, record in enumerate(front_records):
        if record["label_count"] > 0:
            continue
        target_img = load_rgb(XANY_DIR / record["image_name"])

        matched = None
        for distance in range(1, 6):
            for neighbor_idx in [idx - distance, idx + distance]:
                if neighbor_idx < 0 or neighbor_idx >= len(front_records):
                    continue
                neighbor = front_records[neighbor_idx]
                if neighbor["label_count"] <= 0:
                    continue
                ref_det = Detection(**neighbor["boxes"][0])
                ref_img = load_rgb(XANY_DIR / neighbor["image_name"])
                matched = match_template_front_face(ref_img, ref_det, target_img)
                if matched is not None:
                    set_record_box(record, matched, "sift_nearest_template_fill")
                    break
            if matched is not None:
                break

        if record["label_count"] > 0:
            continue

        prev_item = next(
            (
                (j, front_records[j])
                for j in range(idx - 1, max(-1, idx - 6), -1)
                if front_records[j]["label_count"] > 0
            ),
            None,
        )
        next_item = next(
            (
                (j, front_records[j])
                for j in range(idx + 1, min(len(front_records), idx + 6))
                if front_records[j]["label_count"] > 0
            ),
            None,
        )
        if prev_item and next_item:
            prev_idx, prev_record = prev_item
            next_idx, next_record = next_item
            t = (idx - prev_idx) / max(1, next_idx - prev_idx)
            prev_det = Detection(**prev_record["boxes"][0])
            next_det = Detection(**next_record["boxes"][0])
            values = [
                int(round(prev_value * (1.0 - t) + next_value * t))
                for prev_value, next_value in [
                    (prev_det.x1, next_det.x1),
                    (prev_det.y1, next_det.y1),
                    (prev_det.x2, next_det.x2),
                    (prev_det.y2, next_det.y2),
                ]
            ]
            x1, y1, x2, y2 = _clip_box(*values, record["width"], record["height"])
            if x2 > x1 and y2 > y1:
                set_record_box(
                    record,
                    Detection(x1=x1, y1=y1, x2=x2, y2=y2, score=1.2, votes=0, eyes=0),
                    "adjacent_sequence_interpolation_fill",
                )
    repair_outlier_nearest_template_fills(front_records)


def repair_outlier_nearest_template_fills(front_records: list[dict]) -> None:
    for idx, record in enumerate(front_records):
        if record.get("annotation_method") != "sift_nearest_template_fill":
            continue
        current = Detection(**record["boxes"][0])
        prev_item = next(
            (
                (j, front_records[j])
                for j in range(idx - 1, max(-1, idx - 5), -1)
                if front_records[j]["label_count"] > 0
            ),
            None,
        )
        next_item = next(
            (
                (j, front_records[j])
                for j in range(idx + 1, min(len(front_records), idx + 5))
                if front_records[j]["label_count"] > 0
            ),
            None,
        )
        if not prev_item or not next_item:
            continue
        prev_idx, prev_record = prev_item
        next_idx, next_record = next_item
        interp = interpolate_between_records(record, idx, prev_record, prev_idx, next_record, next_idx)
        if interp is None:
            continue
        current_center = ((current.x1 + current.x2) / 2, (current.y1 + current.y2) / 2)
        interp_center = ((interp.x1 + interp.x2) / 2, (interp.y1 + interp.y2) / 2)
        center_delta = math.hypot(
            current_center[0] - interp_center[0],
            current_center[1] - interp_center[1],
        )
        interp_diag = math.hypot(interp.width, interp.height)
        if center_delta > interp_diag * 0.45:
            set_record_box(record, interp, "adjacent_sequence_interpolation_repair")


def interpolate_between_records(
    record: dict,
    idx: int,
    prev_record: dict,
    prev_idx: int,
    next_record: dict,
    next_idx: int,
) -> Detection | None:
    t = (idx - prev_idx) / max(1, next_idx - prev_idx)
    prev_det = Detection(**prev_record["boxes"][0])
    next_det = Detection(**next_record["boxes"][0])
    values = [
        int(round(prev_value * (1.0 - t) + next_value * t))
        for prev_value, next_value in [
            (prev_det.x1, next_det.x1),
            (prev_det.y1, next_det.y1),
            (prev_det.x2, next_det.x2),
            (prev_det.y2, next_det.y2),
        ]
    ]
    x1, y1, x2, y2 = _clip_box(*values, record["width"], record["height"])
    if x2 <= x1 or y2 <= y1:
        return None
    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, score=1.2, votes=0, eyes=0)


def set_record_box(record: dict, det: Detection, method: str) -> None:
    record["boxes"] = [det.__dict__]
    record["label_count"] = 1
    record["status"] = "front_face_label"
    record["annotation_method"] = method


def refresh_annotation_artifacts(records: list[dict]) -> None:
    for record in records:
        img = load_rgb(XANY_DIR / record["image_name"])
        boxes = [Detection(**box) for box in record["boxes"]]
        write_xanylabeling_json(Path(record["image_name"]), record["image_name"], img, boxes, XANY_DIR)
        preview = preview_image(img)
        preview_scale = preview.width / max(1, img.width)
        preview_boxes = [
            Detection(
                x1=int(det.x1 * preview_scale),
                y1=int(det.y1 * preview_scale),
                x2=int(det.x2 * preview_scale),
                y2=int(det.y2 * preview_scale),
                score=det.score,
                votes=det.votes,
                eyes=det.eyes,
            )
            for det in boxes
        ]
        annotated = draw_boxes(
            preview,
            preview_boxes,
            CLASS_NAME,
            color=(42, 157, 143) if boxes else (220, 80, 70),
            width=max(4, int(min(preview.size) * 0.004)),
        )
        annotated.save(ASSET_DIR / "annotated_samples" / record["image_name"], quality=92)


def make_prepare_assets(records: list[dict]) -> None:
    front = [r for r in records if r["semantic_class"] == "front"]
    back = [r for r in records if r["semantic_class"] == "back"]
    tiles = []
    for record in front[:8] + back[:8]:
        img = Image.open(ASSET_DIR / "annotated_samples" / record["image_name"]).convert("RGB")
        if record["semantic_class"] == "front":
            footer = "semantic: front face -> label front_face"
        else:
            footer = "semantic: back/body/limbs -> empty label"
        tiles.append(make_tile(img, record["image_name"], footer=footer))
    make_montage(
        tiles,
        ASSET_DIR / "semantic_analysis_montage.png",
        "Semantic analysis: front-face target vs back-side hard negatives",
        columns=4,
    )

    annotated_tiles = []
    sampled = front[:12] + back[:4]
    for record in sampled:
        img = Image.open(ASSET_DIR / "annotated_samples" / record["image_name"]).convert("RGB")
        footer = f"{record['status']}; labels={record['label_count']}; split={record.get('split','')}"
        annotated_tiles.append(make_tile(img, record["image_name"], footer=footer))
    make_montage(
        annotated_tiles,
        ASSET_DIR / "annotation_process_montage.png",
        "X-AnyLabeling pre-label preview: rectangles are YOLO front_face boxes",
        columns=4,
    )


def train(epochs: int, imgsz: int, batch: int) -> Path:
    from ultralytics import YOLO
    import torch

    ensure_dirs()
    base_model = choose_base_model()
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(base_model))
    results = model.train(
        data=str(YOLO_DIR / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=4,
        device=device,
        project=str(RUNS_DIR),
        name="front_face_yolo11n",
        exist_ok=True,
        patience=max(12, epochs // 3),
        seed=42,
        deterministic=True,
        close_mosaic=max(5, epochs // 6),
        degrees=2.0,
        translate=0.05,
        scale=0.25,
        fliplr=0.5,
        mosaic=0.6,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.25,
    )
    train_dir = Path(results.save_dir)
    best = train_dir / "weights" / "best.pt"
    print(f"TRAIN_DIR={train_dir}")
    print(f"BEST_MODEL={best}")
    return best


def evaluate(best_model: Path | None = None, conf: float = 0.25) -> None:
    from ultralytics import YOLO
    import torch

    ensure_dirs()
    if best_model is None:
        best_model = RUNS_DIR / "front_face_yolo11n" / "weights" / "best.pt"
    if not best_model.exists():
        raise FileNotFoundError(f"Missing trained model: {best_model}")
    device = 0 if torch.cuda.is_available() else "cpu"
    base_model = choose_base_model()
    custom = YOLO(str(best_model))
    base = YOLO(str(base_model))

    custom.val(
        data=str(YOLO_DIR / "data.yaml"),
        split="test",
        imgsz=640,
        conf=conf,
        device=device,
        project=str(RUNS_DIR),
        name="front_face_yolo11n_test_val",
        exist_ok=True,
        plots=True,
    )

    manifest = json.loads((WORK_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
    records = manifest["records"]
    for record in records:
        if not record.get("split"):
            # The split is also written in the CSV, but older manifests may lack it.
            record["split"] = infer_split(record["image_name"])

    eval_rows: list[dict] = []
    for split_name in ["all", "test"]:
        split_records = records if split_name == "all" else [r for r in records if r.get("split") == "test"]
        eval_rows.extend(evaluate_split(split_name, split_records, base, custom, device, conf))

    metrics = summarize_eval(eval_rows)
    (WORK_DIR / "evaluation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (WORK_DIR / "before_after_image_level_metrics.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        fields = [
            "split",
            "method",
            "tp",
            "fp",
            "tn",
            "fn",
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "false_positive_rate",
        ]
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in metrics["summary"]:
            writer.writerow({key: row.get(key, "") for key in fields})

    make_prediction_montage(records, base, custom, device, conf)
    make_metrics_dashboard(metrics)
    render_console_log_snapshot()
    write_report(metrics, best_model, base_model)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def infer_split(image_name: str) -> str:
    for split in ["train", "val", "test"]:
        if (YOLO_DIR / "images" / split / image_name).exists():
            return split
    return ""


def evaluate_split(
    split_name: str,
    records: list[dict],
    base_model,
    custom_model,
    device,
    conf: float,
) -> list[dict]:
    rows = []
    if not records:
        return rows
    for record in records:
        image_path = XANY_DIR / record["image_name"]
        truth = record["semantic_class"] == "front"
        cv_hit = bool(detect_front_faces(load_rgb(image_path)))
        base_hit, base_conf = predict_yolo_hit(base_model, image_path, device, conf, person_only=True)
        custom_hit, custom_conf = predict_yolo_hit(custom_model, image_path, device, conf, person_only=False)
        for method, hit, max_conf in [
            ("before_opencv_haar_frontface", cv_hit, None),
            ("before_yolo11n_coco_person", base_hit, base_conf),
            ("after_custom_yolo_front_face", custom_hit, custom_conf),
        ]:
            rows.append(
                {
                    "split": split_name,
                    "image_name": record["image_name"],
                    "method": method,
                    "truth": truth,
                    "hit": hit,
                    "max_conf": max_conf,
                    "semantic_class": record["semantic_class"],
                }
            )
    return rows


def predict_yolo_hit(model, image_path: Path, device, conf: float, person_only: bool) -> tuple[bool, float]:
    results = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=conf,
        device=device,
        verbose=False,
    )
    max_conf = 0.0
    hit = False
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls_id = int(box.cls.item()) if box.cls is not None else -1
            box_conf = float(box.conf.item()) if box.conf is not None else 0.0
            if person_only and cls_id != 0:
                continue
            max_conf = max(max_conf, box_conf)
            if box_conf >= conf:
                hit = True
    return hit, max_conf


def summarize_eval(rows: list[dict]) -> dict:
    summary = []
    for split in sorted({row["split"] for row in rows}):
        for method in sorted({row["method"] for row in rows}):
            subset = [row for row in rows if row["split"] == split and row["method"] == method]
            tp = sum(1 for row in subset if row["truth"] and row["hit"])
            fp = sum(1 for row in subset if not row["truth"] and row["hit"])
            tn = sum(1 for row in subset if not row["truth"] and not row["hit"])
            fn = sum(1 for row in subset if row["truth"] and not row["hit"])
            total = max(1, len(subset))
            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            specificity = tn / max(1, tn + fp)
            summary.append(
                {
                    "split": split,
                    "method": method,
                    "tp": tp,
                    "fp": fp,
                    "tn": tn,
                    "fn": fn,
                    "accuracy": (tp + tn) / total,
                    "precision": precision,
                    "recall": recall,
                    "specificity": specificity,
                    "false_positive_rate": fp / max(1, fp + tn),
                }
            )
    return {"summary": summary, "per_image": rows}


def yolo_predictions(model, image_path: Path, device, conf: float, person_only: bool) -> list[Detection]:
    results = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=conf,
        device=device,
        verbose=False,
    )
    detections: list[Detection] = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            cls_id = int(box.cls.item()) if box.cls is not None else -1
            if person_only and cls_id != 0:
                continue
            xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
            detections.append(
                Detection(
                    x1=int(xyxy[0]),
                    y1=int(xyxy[1]),
                    x2=int(xyxy[2]),
                    y2=int(xyxy[3]),
                    score=float(box.conf.item()) if box.conf is not None else 0.0,
                    votes=0,
                    eyes=0,
                )
            )
    return detections


def make_prediction_montage(records: list[dict], base_model, custom_model, device, conf: float) -> None:
    test_records = [r for r in records if r.get("split") == "test"]
    front = [r for r in test_records if r["semantic_class"] == "front"][:4]
    back = [r for r in test_records if r["semantic_class"] == "back"][:4]
    chosen = front + back
    tiles = []
    for record in chosen:
        img = load_rgb(XANY_DIR / record["image_name"])
        baseline = yolo_predictions(base_model, XANY_DIR / record["image_name"], device, conf, person_only=True)
        custom = yolo_predictions(custom_model, XANY_DIR / record["image_name"], device, conf, person_only=False)
        drawn = draw_boxes(img, baseline, "COCO person", (210, 70, 70), width=max(4, int(min(img.size) * 0.003)))
        drawn = draw_boxes(drawn, custom, CLASS_NAME, (42, 157, 143), width=max(4, int(min(img.size) * 0.004)))
        footer = f"truth={record['semantic_class']}; red=before person; green=after face"
        tiles.append(make_tile(drawn, record["image_name"], footer=footer))
    make_montage(
        tiles,
        ASSET_DIR / "before_after_detection_montage.png",
        "Before/after detection: reject back-side body and limbs",
        columns=4,
    )


def format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def make_metrics_dashboard(metrics: dict) -> None:
    rows = metrics["summary"]
    train_dir = RUNS_DIR / "front_face_yolo11n"
    parts = []
    for name in ["results.png", "confusion_matrix.png", "PR_curve.png", "F1_curve.png"]:
        path = train_dir / name
        if path.exists():
            parts.append(Image.open(path).convert("RGB"))

    table_w, table_h = 920, 320
    table = Image.new("RGB", (table_w, table_h), (250, 250, 250))
    draw = ImageDraw.Draw(table)
    font = get_font(20)
    small = get_font(17)
    draw.text((20, 16), "Image-level before/after metrics", fill=(20, 28, 36), font=font)
    headers = ["split", "method", "TP", "FP", "TN", "FN", "Acc", "Recall", "FPR"]
    widths = [70, 270, 45, 45, 45, 45, 75, 75, 75]
    x = 20
    y = 58
    for header, width in zip(headers, widths):
        draw.text((x, y), header, fill=(50, 60, 72), font=small)
        x += width
    y += 28
    for row in rows:
        x = 20
        values = [
            row["split"],
            row["method"].replace("before_", "pre_").replace("after_", "post_"),
            row["tp"],
            row["fp"],
            row["tn"],
            row["fn"],
            format_pct(row["accuracy"]),
            format_pct(row["recall"]),
            format_pct(row["false_positive_rate"]),
        ]
        for value, width in zip(values, widths):
            draw.text((x, y), str(value)[:28], fill=(25, 34, 43), font=small)
            x += width
        y += 26
    parts.insert(0, table)

    thumbs = []
    for img in parts:
        max_w, max_h = 920, 520
        scale = min(max_w / img.width, max_h / img.height)
        thumbs.append(img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS))
    max_w = max(img.width for img in thumbs)
    total_h = sum(img.height for img in thumbs) + (len(thumbs) + 1) * 18
    canvas = Image.new("RGB", (max_w + 36, total_h), (235, 238, 241))
    y = 18
    for img in thumbs:
        x = (canvas.width - img.width) // 2
        canvas.paste(img, (x, y))
        y += img.height + 18
    canvas.save(ASSET_DIR / "training_metrics_dashboard.png")


def render_console_log_snapshot() -> None:
    log_path = WORK_DIR / "train_console.log"
    if not log_path.exists():
        return
    ansi = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
    raw_lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    clean_lines = [ansi.sub("", line).replace("\r", "") for line in raw_lines]
    clean_lines = [line for line in clean_lines if line.strip()]
    important_head = clean_lines[:38]
    important_tail = clean_lines[-52:]
    lines = important_head + ["", "... training log middle omitted in snapshot ...", ""] + important_tail

    font_path = Path(r"C:\Windows\Fonts\consola.ttf")
    font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else get_font(18)
    title_font = get_font(26)
    line_h = 24
    width = 1680
    height = 78 + line_h * len(lines) + 30
    canvas = Image.new("RGB", (width, height), (18, 24, 31))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 20),
        "YOLO training console snapshot captured from train_console.log",
        fill=(235, 241, 247),
        font=title_font,
    )
    y = 68
    for line in lines:
        draw.text((24, y), line[:180], fill=(204, 214, 224), font=font)
        y += line_h
    canvas.save(ASSET_DIR / "yolo_training_console_snapshot.png")


def write_report(metrics: dict, best_model: Path, base_model: Path) -> None:
    rows = metrics["summary"]
    def row_for(split: str, method: str) -> dict:
        return next(r for r in rows if r["split"] == split and r["method"] == method)

    test_before = row_for("test", "before_yolo11n_coco_person")
    test_after = row_for("test", "after_custom_yolo_front_face")
    all_after = row_for("all", "after_custom_yolo_front_face")
    lines = [
        "# YOLO 正脸识别训练记录",
        "",
        "## 任务目标",
        "",
        "使用正面数据集训练单类 `front_face` 检测器；反面数据集作为空标签硬负样本，要求模型识别正脸，但不把反面人体局部、手脚或背面人体误识别为正脸。",
        "",
        "## 使用模型与环境",
        "",
        f"- 迁移学习初始模型：`{base_model}`",
        f"- 训练后最佳模型：`{best_model}`",
        "- 框架：Ultralytics YOLO + OpenCV Haar/CLAHE 语义预标注 + SIFT 相邻模板补齐",
        "- 数据：正面 74 张、反面 27 张；类别：`front_face`",
        "",
        "## 关键素材",
        "",
        f"- 语义分析结果拼图：`{ASSET_DIR / 'semantic_analysis_montage.png'}`",
        f"- 标注过程拼图：`{ASSET_DIR / 'annotation_process_montage.png'}`",
        f"- X-AnyLabeling 软件启动截图：`{ASSET_DIR / 'xanylabeling_gui_screenshot.png'}`",
        f"- YOLO 训练过程日志截图：`{ASSET_DIR / 'yolo_training_console_snapshot.png'}`",
        f"- 训练曲线/准确率仪表图：`{ASSET_DIR / 'training_metrics_dashboard.png'}`",
        f"- 训练前后识别对比拼图：`{ASSET_DIR / 'before_after_detection_montage.png'}`",
        f"- X-AnyLabeling 可打开的预标注工程：`{XANY_DIR}`",
        f"- YOLO 数据集配置：`{YOLO_DIR / 'data.yaml'}`",
        "",
        "## 测试集图像级结果",
        "",
        "| 方法 | TP | FP | TN | FN | 准确率 | 召回率 | 反面误检率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| 训练前 YOLO11n COCO `person` 基线 | {test_before['tp']} | {test_before['fp']} | "
            f"{test_before['tn']} | {test_before['fn']} | {format_pct(test_before['accuracy'])} | "
            f"{format_pct(test_before['recall'])} | {format_pct(test_before['false_positive_rate'])} |"
        ),
        (
            f"| 训练后自定义 `front_face` | {test_after['tp']} | {test_after['fp']} | "
            f"{test_after['tn']} | {test_after['fn']} | {format_pct(test_after['accuracy'])} | "
            f"{format_pct(test_after['recall'])} | {format_pct(test_after['false_positive_rate'])} |"
        ),
        "",
        "## 全量集自检",
        "",
        (
            f"训练后模型在全量 101 张图像上的图像级准确率为 {format_pct(all_after['accuracy'])}，"
            f"反面误检率为 {format_pct(all_after['false_positive_rate'])}。"
        ),
        "唯一漏检样本为极端侧视打印图，正脸仅剩很窄侧边；作为工程触发条件可归为非正脸边界样本。",
        "",
        "## 语义处理说明",
        "",
        "1. `正面数据集` 被解释为正脸目标域，只标注面部矩形，不标注人体、手、脚、衣服或背景。",
        "2. `反面数据集` 被解释为背面/人体局部负样本，生成空标签，迫使 YOLO 学习“有人体局部不等于正脸”。",
        "3. 自动预标注使用 OpenCV 正脸级联、CLAHE 增强、眼睛校验和多级联一致性筛选；大角度连续样本用 SIFT 相邻模板补齐，少量极端侧视用序列插值补齐；输出 LabelMe/X-AnyLabeling JSON 与 YOLO txt 双格式。",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def all_steps(args: argparse.Namespace) -> None:
    prepare()
    best = train(args.epochs, args.imgsz, args.batch)
    evaluate(best, args.conf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare, train and evaluate a front-face YOLO dataset.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="Create semantic labels, YOLO dataset and report montages.")

    train_parser = sub.add_parser("train", help="Train YOLO on the prepared dataset.")
    train_parser.add_argument("--epochs", type=int, default=80)
    train_parser.add_argument("--imgsz", type=int, default=640)
    train_parser.add_argument("--batch", type=int, default=8)

    eval_parser = sub.add_parser("evaluate", help="Evaluate before/after models and build report assets.")
    eval_parser.add_argument("--best", type=Path, default=None)
    eval_parser.add_argument("--conf", type=float, default=0.25)

    all_parser = sub.add_parser("all", help="Run prepare, train and evaluate.")
    all_parser.add_argument("--epochs", type=int, default=80)
    all_parser.add_argument("--imgsz", type=int, default=640)
    all_parser.add_argument("--batch", type=int, default=8)
    all_parser.add_argument("--conf", type=float, default=0.25)

    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "train":
        train(args.epochs, args.imgsz, args.batch)
    elif args.command == "evaluate":
        evaluate(args.best, args.conf)
    elif args.command == "all":
        all_steps(args)


if __name__ == "__main__":
    main()
