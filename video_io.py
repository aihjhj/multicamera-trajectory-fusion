"""Input validation, video I/O and deterministic drawing utilities."""
from contextlib import contextmanager
from pathlib import Path
import json
import math

import cv2
import numpy as np


def size(value):
    if len(value) != 2 or any(type(n) is not int or n < 2 for n in value):
        raise ValueError("Expected [width, height] in pixels")
    return tuple(value)


def homography(points, dimensions):
    src = np.asarray(points, dtype=np.float32)
    if (src.shape != (4, 2) or not np.isfinite(src).all()
            or not cv2.isContourConvex(src) or abs(cv2.contourArea(src)) < 1):
        raise ValueError("Use four distinct corners in convex perimeter order")
    w, h = size(dimensions)
    dst = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    return cv2.getPerspectiveTransform(src, dst)


def project(matrix, point, bounds):
    x, y, z = matrix @ [*point, 1.]
    if not np.isfinite([x, y, z]).all() or abs(z) < 1e-8:
        return None
    u, v = round(float(x / z)), round(float(y / z))
    if 0 <= u < bounds[0] and 0 <= v < bounds[1]:
        return u, v
    return None


def color(key):
    palette = [(184, 216, 32), (75, 164, 255), (240, 146, 183),
               (129, 215, 156), (243, 176, 84), (139, 120, 255)]
    return palette[(int(key)-1) % len(palette)]


def label(image, text, xy, ink=(240, 245, 245), scale=.55):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, ink, 2, cv2.LINE_AA)


def panel(image, width, height):
    h, w = image.shape[:2]
    ratio = min(width / w, height / h)
    a, b = max(1, round(w*ratio)), max(1, round(h*ratio))
    left, top = (width-a)//2, (height-b)//2
    result = np.full((height, width, 3), (33, 26, 19), np.uint8)
    result[top:top+b, left:left+a] = cv2.resize(image, (a, b), interpolation=cv2.INTER_AREA)
    return result


def write_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Cannot encode PNG")
    Path(path).write_bytes(data.tobytes())


def new_run(path):
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    return out


@contextmanager
def capture(path, expected):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {path}")
        dims = int(cap.get(3)), int(cap.get(4))
        if dims != size(expected):
            raise ValueError(f"{path.name} is {dims}, calibration expects {expected}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS for {path.name}")
        yield cap, fps
    finally:
        cap.release()


@contextmanager
def writer(path, fps, dims):
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, dims)
    try:
        if not video.isOpened():
            raise OSError("OpenCV needs an MP4 encoder and a writable output path")
        yield video
    finally:
        video.release()


class Detector:
    """Keep tracker state separate for each source."""

    def __init__(self, weights, device, confidence):
        if not Path(weights).is_file():
            raise FileNotFoundError(f"Provide a local YOLO checkpoint: {weights}")
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device, self.confidence = device, confidence

    def __call__(self, frame):
        result = self.model.track(frame, persist=True, classes=[0], verbose=False,
                                  conf=self.confidence, iou=.45, imgsz=640,
                                  device=self.device, tracker="bytetrack.yaml")[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        return [(int(k), tuple(map(float, box))) for k, box in
                zip(boxes.id.cpu().tolist(), boxes.xyxy.cpu().tolist())]


def finish(out, **metrics):
    text = json.dumps(metrics, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
