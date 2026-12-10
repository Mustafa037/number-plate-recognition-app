"""Converts a Pascal VOC plate dataset into a YOLO test set for `yolo val`.

    python -m scripts.voc_to_yolo --src path/to/license-plate-dataset/dataset --out data/ro

Every object is mapped to class 0 (license_plate). Files are renamed to ro_0000.jpg, ...
because some source names contain '#', and a data.yaml pointing at the result is written.
"""
import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


def convert(src: Path, out: Path) -> tuple[int, int]:
    images = {p.name: p for p in src.rglob("*.jpg")}
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    n = boxes = 0
    for xml in sorted(src.rglob("*.xml")):
        root = ET.parse(xml).getroot()
        img = images.get(root.findtext("filename"))
        if img is None:
            continue
        w, h = float(root.findtext("size/width")), float(root.findtext("size/height"))
        lines = []
        for obj in root.findall("object"):
            b = obj.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        stem = f"ro_{n:04d}"
        shutil.copy(img, out / "images" / f"{stem}.jpg")
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines))
        n, boxes = n + 1, boxes + len(lines)
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images\nval: images\nnames:\n  0: license_plate\n")
    return n, boxes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/ro"))
    a = ap.parse_args()
    print("%d görsel, %d plaka" % convert(a.src, a.out))
