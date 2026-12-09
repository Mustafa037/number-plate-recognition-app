"""Streamlit demo: upload a car photo, see the detected plates and their text."""
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from anpr.pipeline import PlateReader

st.set_page_config(page_title="Plaka Tanıma", layout="wide")


@st.cache_resource
def load_reader() -> PlateReader:
    return PlateReader("models/plate_detection.pt", "models/plate_reading.pt")


def draw(image: np.ndarray, reading) -> np.ndarray:
    out = image.copy()
    for p in reading.plates:
        x1, y1, x2, y2 = p.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 3)
        cv2.putText(out, f"{p.text} ({p.conf:.2f})", (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    return out


def draw_chars(crop: np.ndarray, chars) -> np.ndarray:
    out = crop.copy()
    for c in chars:
        cv2.rectangle(out, (int(c.x1), int(c.y1)), (int(c.x2), int(c.y2)), (255, 0, 0), 1)
    return out


try:
    reader = load_reader()
except Exception as e:  # noqa: BLE001 - shown to the user
    st.error(f"Modeller yüklenemedi: {e}")
    st.stop()

st.title("Otomatik Araç Plaka Tanıma")
st.write("İki aşamalı YOLOv8: önce plaka bulunup kırpılır, sonra ayrı bir model karakterleri tespit eder.")

file = st.file_uploader("Bir araç fotoğrafı seçin", type=["png", "jpg", "jpeg"])
if file is not None:
    image = np.array(Image.open(file).convert("RGB"))
    reading = reader(image)

    col1, col2 = st.columns(2)
    col1.image(image, caption="Orijinal", use_container_width=True)
    col2.image(draw(image, reading), caption=f"Sonuç ({reading.ms:.0f} ms)", use_container_width=True)

    if not reading.plates:
        st.warning("Plaka bulunamadı. Daha net ya da farklı açıdan bir görsel deneyin.")
    for i, p in enumerate(reading.plates, 1):
        x1, y1, x2, y2 = p.box
        c1, c2 = st.columns([1, 2])
        c1.image(draw_chars(image[y1:y2, x1:x2], p.chars), caption=f"Plaka #{i}", use_container_width=True)
        c2.markdown(f"### {p.text or 'Okunamadı'}")
        c2.caption(f"Plaka güveni {p.conf:.2f} · {len(p.chars)} karakter")
