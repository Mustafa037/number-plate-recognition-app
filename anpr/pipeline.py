"""Two-stage plate reader: detect and crop the plate, then detect its characters.

Works with both PyTorch (.pt) and ONNX (.onnx) weights: Ultralytics runs .onnx
files through ONNX Runtime with the same API, so the two backends share every
line of pre- and post-processing and differ only in the inference engine.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ordering import CharBox, order_text

DET_CONF = 0.4
CHAR_CONF = 0.3


@dataclass
class Plate:
    text: str
    box: tuple[int, int, int, int]
    conf: float
    chars: list[CharBox] = field(default_factory=list)


@dataclass
class Reading:
    plates: list[Plate]
    ms: float  # end-to-end wall time for both stages

    @property
    def best(self) -> Plate | None:
        return max(self.plates, key=lambda p: p.conf) if self.plates else None


class PlateReader:
    def __init__(self, det_weights: str | Path, ocr_weights: str | Path, imgsz: int = 640):
        from ultralytics import YOLO  # imported lazily so tests can run without it

        self.det = YOLO(str(det_weights), task="detect")
        self.ocr = YOLO(str(ocr_weights), task="detect")
        self.imgsz = imgsz

    def crop_plates(self, image: np.ndarray) -> list[tuple[tuple[int, int, int, int], float, np.ndarray]]:
        h, w = image.shape[:2]
        res = self.det.predict(image, conf=DET_CONF, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for box in res.boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            crop = image[y1:y2, x1:x2]
            if crop.size:
                out.append(((x1, y1, x2, y2), float(box.conf[0]), crop))
        return out

    def read_crop(self, crop: np.ndarray) -> list[CharBox]:
        res = self.ocr.predict(crop, conf=CHAR_CONF, imgsz=self.imgsz, verbose=False)[0]
        names = res.names
        return [CharBox(names[int(b.cls[0])], *(float(v) for v in b.xyxy[0].tolist()), float(b.conf[0]))
                for b in res.boxes]

    def __call__(self, image: np.ndarray) -> Reading:
        """image: RGB uint8 array (as from PIL).

        Ultralytics treats numpy input as BGR, like cv2.imread and like the training
        images, so the array is flipped to BGR first. Passing a PIL-made RGB array
        directly would feed the models swapped colour channels.
        """
        t0 = time.perf_counter()
        bgr = np.ascontiguousarray(image[..., ::-1])
        plates = []
        for box, conf, crop in self.crop_plates(bgr):
            chars = self.read_crop(crop)
            plates.append(Plate(order_text(chars), box, conf, chars))
        return Reading(plates, (time.perf_counter() - t0) * 1000)
