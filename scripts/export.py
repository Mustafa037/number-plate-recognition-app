"""Exports both YOLOv8 models to ONNX (and optionally OpenVINO INT8).

    python -m scripts.export                      # models/*.onnx
    python -m scripts.export --openvino-int8 --data-det data/plates.yaml --data-ocr data/chars.yaml

INT8 needs calibration images, given as an Ultralytics dataset YAML per model.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

MODELS = {"det": Path("models/plate_detection.pt"), "ocr": Path("models/plate_reading.pt")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--openvino-int8", action="store_true")
    ap.add_argument("--data-det")
    ap.add_argument("--data-ocr")
    a = ap.parse_args()

    for key, pt in MODELS.items():
        out = YOLO(str(pt)).export(format="onnx", imgsz=a.imgsz, simplify=True, dynamic=False)
        print(f"{key}: {out}")
        if a.openvino_int8:
            data = a.data_det if key == "det" else a.data_ocr
            if not data:
                raise SystemExit(f"--data-{key} is required for INT8 calibration")
            ov = YOLO(str(pt)).export(format="openvino", imgsz=a.imgsz, int8=True, data=data)
            target = pt.with_name(f"{pt.stem}_int8_openvino_model")
            if Path(ov) != target:
                shutil.rmtree(target, ignore_errors=True)
                shutil.move(ov, target)
            print(f"{key} int8: {target}")


if __name__ == "__main__":
    main()
