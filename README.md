# Plaka Tanıma: Özel YOLO Modeli mi, VLM mi?

**Türkçe** · *English summary below*

İki aşamalı bir plaka okuma hattı (YOLOv8n ile plaka tespiti, ardından ikinci bir YOLOv8n ile karakter tespiti) ve aynı test setinde genel amaçlı bir görsel dil modeliyle (Gemini VLM) kıyası. Soru şu: küçük, özel bir model ile büyük bir VLM arasında doğruluk, gecikme ve maliyet nasıl değişiyor?

[Canlı demo (Streamlit)](https://number-plate-recognition-app-6sv7vxpkfkpk6w3pkt692l.streamlit.app/)

## Sonuçlar

<!-- results:start -->
Uçtan uca kıyas tablosu `python -m eval.evaluate --data <test seti> --vlm` ile üretilir ve buraya eklenir.
<!-- results:end -->

**Modellerin kendi doğrulama setlerindeki değerleri** (eğitim sonunda checkpoint'e kaydedilen, Ultralytics):

| Model | Görev | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| `plate_detection.pt` (YOLOv8n, 640 px, 100 epoch) | Plaka tespiti | 0,646 | 0,830 | 0,779 | 0,442 |
| `plate_reading.pt` (YOLOv8n, 640 px, 100 epoch) | Karakter tespiti (31 sınıf) | 1,000 | 1,000 | 0,995 | 0,870 |

Darboğaz plaka tespiti: karakter modeli kırpılmış plakada neredeyse hatasız, plaka modelinin kutu hassasiyeti (mAP50-95 0,44) ise düşük. Uçtan uca hatanın çoğunun bu aşamadan gelmesi beklenir; `eval/predictions.csv` hangi görselin hangi aşamada kaybedildiğini gösterir.

## Nasıl çalışır

```mermaid
flowchart LR
    A[Araç fotoğrafı] --> B[YOLOv8n: plaka tespiti]
    B -->|kırpılmış plaka| C[YOLOv8n: karakter tespiti]
    C --> D[Satırlara ayır, soldan sağa diz]
    D --> E[Plaka metni]
    A -.->|aynı görsel| V[Gemini VLM]
    V -.-> E2[Plaka metni]
```

1. **Plaka tespiti:** `plate_detection` modeli plakaları bulur (güven ≥ 0,4) ve kırpar.
2. **Karakter tespiti:** `plate_reading` modeli kırpılmış plakada her karakteri ayrı bir nesne olarak bulur (31 sınıf: 0–9 ve A B C D E F G H K L M N P R S T U V X Y Z).
3. **Sıralama:** Kutular dikey merkezlerine göre iki belirgin gruba ayrılıyorsa (iki satırlı motosiklet ve kare plakalar) üst satır önce okunur; her satır soldan sağa dizilir. Yalnızca x'e göre sıralamak iki satırlı plakada karakterleri karıştırır (`tests/test_core.py`).

**Renk kanalı düzeltmesi.** İlk sürüm PIL'den gelen RGB diziyi doğrudan modele veriyordu. Ultralytics numpy girdisini BGR kabul ettiği için modeller ters kanallarla çalışıyordu. Hat artık diziyi BGR'ye çevirip veriyor (`anpr/pipeline.py`).

## Çalıştırma

```bash
pip install -r requirements.txt
streamlit run main.py                       # demo arayüzü
uvicorn api.main:app --port 8000            # API: http://localhost:8000/docs
```

**Docker (API):**

```bash
docker build -t plaka-api .
docker run -p 8000:8000 plaka-api
curl -F "file=@araba.jpg" http://localhost:8000/predict
```

```json
{"plates": [{"text": "34ABC123", "box": [212, 388, 402, 436], "confidence": 0.8731}], "ms": 81.4, "backend": "pytorch"}
```

ONNX modelleriyle sunmak için önce `python -m scripts.export`, sonra `ANPR_BACKEND=onnx`.

## Değerlendirme

Test seti, modellerin eğitimde görmediği görsellerden oluşmalı:

```
data/test/
    images/      car_001.jpg, car_002.jpg, ...
    labels.csv   filename,plate
```

```bash
pip install -r requirements-dev.txt
python -m scripts.export                                   # ONNX modelleri
python -m eval.evaluate --data data/test                   # PyTorch ve ONNX Runtime
export GEMINI_API_KEY=...                                  # ücretsiz anahtar: https://aistudio.google.com/apikey
python -m eval.evaluate --data data/test --vlm             # + Gemini VLM
python -m eval.evaluate --data data/test --vlm --offline   # önbellekten, API çağrısı olmadan
```

- **Metrikler:** tam plaka doğruluğu (boşluk ve tire yok sayılır), karakter hata oranı (CER), plaka bulunamayan görsel sayısı, p50/p95 gecikme ve 1.000 görsel başına maliyet.
- **YOLO süreleri** yerel CPU'da iki aşamanın toplamıdır; ilk 3 çağrı ısınma sayılır.
- **VLM cevapları** `eval/cache/` altında görsel özetiyle saklanır; tablo, API'ye tekrar gitmeden yeniden üretilebilir. Maliyet, token sayılarından hesaplanan ücretli katman karşılığıdır (`eval/prices.json`).
- **OpenVINO INT8** (isteğe bağlı): `python -m scripts.export --openvino-int8 --data-det <yaml> --data-ocr <yaml>`; kalibrasyon için iki modelin veri seti YAML'ı gerekir.

## Testler

```bash
pip install -r requirements-dev.txt
python -m pytest
```

21 test: satır ayırma ve sıralama, metrikler, VLM cevap ayrıştırma ve önbellek, API (sahte okuyucuyla) ve gerçek modellerin PyTorch ve ONNX ile yüklenip çalışması.

## Sınırlar

- Karakter modeli yalnızca 31 sınıfı tanır; bu kümede olmayan harfler (ör. I, O, Q, W) okunamaz.
- Doğrulama değerleri modellerin kendi doğrulama setlerine aittir; genelleme ancak ayrı bir test setinde ölçülür.
- Satır ayırma sezgiseldir: çok eğik çekilmiş tek satırlı bir plakada iki satır sanılabilir.

## Yapı

```
anpr/        ordering.py (satır ayırma, sıralama), metrics.py (CER, tam eşleşme), pipeline.py (iki aşamalı okuyucu)
api/         FastAPI uygulaması
eval/        evaluate.py (kıyas), vlm.py (önbellekli Gemini istemcisi), prices.json
scripts/     export.py (ONNX, OpenVINO INT8)
models/      plate_detection.pt, plate_reading.pt
main.py      Streamlit demo
```

---

**English summary.** A two-stage license plate reader (YOLOv8n plate detector + YOLOv8n character detector) benchmarked against a Gemini VLM on the same held-out test set: exact-match accuracy, character error rate, p50/p95 latency and cost per 1,000 images, with PyTorch, ONNX Runtime and optional OpenVINO INT8 backends. Includes a FastAPI service with Docker, a Streamlit demo, a cached VLM client for offline re-runs, and 21 tests.
