"""End-to-end benchmark: YOLO (PyTorch / ONNX / OpenVINO INT8) vs a Gemini VLM.

Test set layout (images the models were NOT trained on):

    data/test/
        images/  car_001.jpg, car_002.jpg, ...
        labels.csv   filename,plate      (one plate per image, e.g. car_001.jpg,34ABC123)

    python -m eval.evaluate --data data/test                       # YOLO backends only
    python -m eval.evaluate --data data/test --vlm                 # + Gemini (needs GEMINI_API_KEY)
    python -m eval.evaluate --data data/test --vlm --offline       # rebuild from cached answers

Writes eval/RESULTS.md (table) and eval/predictions.csv (one row per image and method).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from anpr.metrics import cer, exact_match, normalize, percentile

BACKENDS = {
    "YOLOv8n · PyTorch": ("models/plate_detection.pt", "models/plate_reading.pt"),
    "YOLOv8n · ONNX Runtime": ("models/plate_detection.onnx", "models/plate_reading.onnx"),
    "YOLOv8n · OpenVINO INT8": ("models/plate_detection_int8_openvino_model", "models/plate_reading_int8_openvino_model"),
}
WARMUP = 3


@dataclass
class Run:
    method: str
    preds: dict[str, str] = field(default_factory=dict)
    ms: list[float] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0


def load_labels(data: Path) -> dict[str, str]:
    with open(data / "labels.csv", newline="", encoding="utf-8") as f:
        return {row["filename"]: row["plate"] for row in csv.DictReader(f)}


def run_yolo(name: str, det: str, ocr: str, data: Path, labels: dict[str, str]) -> Run:
    from anpr.pipeline import PlateReader

    reader = PlateReader(det, ocr)
    images = {fn: np.array(Image.open(data / "images" / fn).convert("RGB")) for fn in labels}
    first = next(iter(images.values()))
    for _ in range(WARMUP):
        reader(first)
    run = Run(name)
    for fn, img in images.items():
        r = reader(img)
        run.preds[fn] = r.best.text if r.best else ""
        run.ms.append(r.ms)
    return run


def run_vlm(model: str, offline: bool, data: Path, labels: dict[str, str]) -> Run:
    from eval.vlm import GeminiReader

    vlm = GeminiReader(model=model, offline=offline)
    run = Run(f"{model} · VLM (tam görsel)")
    for i, fn in enumerate(labels, 1):
        path = data / "images" / fn
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        a = vlm.read(path.read_bytes(), mime)
        run.preds[fn], run.tokens_in, run.tokens_out = a.plate, run.tokens_in + a.input_tokens, run.tokens_out + a.output_tokens
        run.ms.append(a.ms)
        if not a.cached:
            print(f"  VLM {i}/{len(labels)}", flush=True)
    return run


def cost_per_1000(run: Run, model: str, n: int) -> str:
    prices = json.loads(Path("eval/prices.json").read_text())["models"].get(model)
    if not prices or not n:
        return "—"
    usd = (run.tokens_in * prices["input"] + run.tokens_out * prices["output"]) / 1e6
    return f"{usd / n * 1000:.2f}"


def table(runs: list[Run], labels: dict[str, str], vlm_model: str) -> str:
    refs = list(labels.values())
    rows = ["| Yöntem | Tam plaka doğruluğu | CER | Plaka bulunamadı | p50 ms | p95 ms | $ / 1.000 görsel* |",
            "|---|---|---|---|---|---|---|"]
    for r in runs:
        preds = [r.preds[fn] for fn in labels]
        missing = sum(1 for p in preds if not normalize(p))
        cost = cost_per_1000(r, vlm_model, len(preds)) if "VLM" in r.method else "0 (yerel)"
        rows.append(f"| {r.method} | {exact_match(preds, refs):.1%} | {cer(preds, refs):.1%} | {missing} | "
                    f"{percentile(r.ms, 50):.0f} | {percentile(r.ms, 95):.0f} | {cost} |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--vlm", action="store_true")
    ap.add_argument("--vlm-model", default="gemini-3.1-flash-lite")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("eval/RESULTS.md"))
    a = ap.parse_args()

    labels = load_labels(a.data)
    runs = []
    for name, (det, ocr) in BACKENDS.items():
        if Path(det).exists() and Path(ocr).exists():
            print(f"{name} ...", flush=True)
            runs.append(run_yolo(name, det, ocr, a.data, labels))
        else:
            print(f"{name}: skipped ({det} not found; run `python -m scripts.export` first)")
    if a.vlm:
        print("VLM ...", flush=True)
        runs.append(run_vlm(a.vlm_model, a.offline, a.data, labels))

    md = (f"# Sonuçlar\n\n{len(labels)} test görseli · {platform.processor() or platform.machine()} CPU · "
          f"{time.strftime('%Y-%m-%d')}\n\n{table(runs, labels, a.vlm_model)}\n\n"
          "YOLO süreleri yerel CPU'da iki aşamanın toplamıdır (ilk 3 çağrı ısınma, sayılmadı). VLM süresi API gecikmesidir "
          "ve ücretsiz katmanda yüke göre değişir.\n\n"
          "\\* VLM maliyeti token sayılarından hesaplanan ücretli katman karşılığıdır (`eval/prices.json`).\n")
    a.out.write_text(md, encoding="utf-8")
    with open(a.out.with_name("predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label", *[r.method for r in runs]])
        for fn, ref in labels.items():
            w.writerow([fn, ref, *[r.preds[fn] for r in runs]])
    print(md)


if __name__ == "__main__":
    main()
