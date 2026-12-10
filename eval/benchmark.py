"""Latency and backend-agreement benchmark on any folder of photos (no labels needed).

    python -m eval.benchmark --images data/ro/images

Runs the full two-stage pipeline with each available backend on every image and
reports p50/p95 latency, throughput, and how often the backends return the same
plate text for the most confident plate.
"""
from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path

import numpy as np
from PIL import Image

from anpr.metrics import percentile
from eval.evaluate import BACKENDS, WARMUP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from anpr.pipeline import PlateReader

    files = sorted(p for p in a.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    files = files[: a.limit] if a.limit else files
    images = [np.array(Image.open(p).convert("RGB")) for p in files]

    texts: dict[str, list[str]] = {}
    rows = []
    for name, (det, ocr) in BACKENDS.items():
        if not (Path(det).exists() and Path(ocr).exists()):
            continue
        reader = PlateReader(det, ocr)
        for _ in range(WARMUP):
            reader(images[0])
        ms, out, found = [], [], 0
        for img in images:
            r = reader(img)
            ms.append(r.ms)
            out.append(r.best.text if r.best else "")
            found += bool(r.plates)
        texts[name] = out
        rows.append(f"| {name} | {percentile(ms, 50):.0f} | {percentile(ms, 95):.0f} | "
                    f"{1000 / (sum(ms) / len(ms)):.1f} | {found} / {len(images)} |")

    cpu = platform.processor() or platform.machine()
    print(f"{len(images)} görsel · {cpu} · {os.cpu_count()} çekirdek\n")
    print("| Arka uç | p50 ms | p95 ms | Görsel / sn | Plaka bulunan görsel |\n|---|---|---|---|---|")
    print("\n".join(rows))
    names = list(texts)
    for other in names[1:]:
        same = sum(x == y for x, y in zip(texts[names[0]], texts[other]))
        print(f"\n{names[0]} ile {other}: en güvenli plakanın metni {same} / {len(images)} görselde aynı.")


if __name__ == "__main__":
    main()
