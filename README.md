# Plaka Tanıma: İki Aşamalı YOLOv8n, Bağımsız Test ve ONNX Optimizasyonu

**Türkçe** · *English summary below*

İki aşamalı bir plaka okuma hattı: YOLOv8n ile plaka tespiti, ardından ikinci bir YOLOv8n ile karakter tespiti. Plaka tespiti, modelin hiç görmediği 534 görsellik bağımsız bir veri setinde ölçüldü; ONNX Runtime'a aktarılan sürüm aynı sonuçları %17 daha düşük gecikmeyle veriyor.

[Canlı demo (Streamlit)](https://number-plate-recognition-app-6sv7vxpkfkpk6w3pkt692l.streamlit.app/)

## Sonuçlar

### Bağımsız test: plaka tespiti

Test verisi: [Romanya plaka veri seti](https://github.com/RobertLucian/license-plate-dataset). 534 görsel, 652 plaka, 1280×720 araç içi kamera kareleri (gündüz ve gece), medyan plaka genişliği ~100 px. Model bu veriyi eğitimde görmedi. Karakter kümesi farklı bir ülkenin plakalarına ait olduğu için bu sette yalnızca tespit aşaması ölçüldü.

| Veri | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Modelin kendi doğrulama seti | 0,646 | 0,830 | 0,779 | 0,442 |
| Romanya seti (bağımsız) | 0,820 | 0,667 | 0,756 | 0,387 |

Başka bir ülkenin plakalarında mAP50 yalnızca 0,02 düştü, yani tespit modeli plaka görünümünü iyi genelliyor. Zayıf nokta küçük plakalar. Uygulamanın kullandığı 0,4 güven eşiğinde recall plaka genişliğine göre şöyle değişiyor:

| Plaka genişliği | Plaka | Recall |
|---|---|---|
| < 80 px | 172 | 0,20 |
| 80–120 px | 245 | 0,47 |
| ≥ 120 px | 235 | 0,89 |

Kaçan plakaların medyan genişliği 82 px, yakalananlarınki 140 px. Sıradaki iyileştirme adayı, uzak plakalar için daha yüksek giriş çözünürlüğü (ör. 960 px) ya da görseli parçalara bölerek tespit.

### Hız: PyTorch ve ONNX Runtime

Aynı 534 görselde uçtan uca süre (iki aşama toplamı). İşlemci: Intel Xeon 2,1 GHz, 2 çekirdek (bulut CPU).

| Arka uç | p50 ms | p95 ms | Görsel / sn | Plaka bulunan görsel |
|---|---|---|---|---|
| PyTorch | 99 | 151 | 10,2 | 347 / 534 |
| ONNX Runtime (dinamik boyut) | **82** | **120** | **12,4** | 347 / 534 |

ONNX sürümü 534 görselin hepsinde PyTorch ile birebir aynı plaka metnini verdi; tespit mAP'i de aynı.

**Neden dinamik boyut?** İlk ONNX dışa aktarımı sabit 640×640 girdiyle yapılmıştı ve PyTorch'tan 1,8 kat yavaştı (p50 176 ms). PyTorch 1280×720 bir kareyi en-boy oranını koruyarak 640×384'e küçültüyor; sabit boyutlu ONNX ise kareyi 640×640'a dolduruyor, yani %67 daha fazla piksel işliyor. Kırpılmış plakalarda fark daha da büyük. Dışa aktarma `dynamic=True` yapılınca ONNX hem sabit sürümden 2,1 kat hem de PyTorch'tan %17 daha hızlı oldu.

### Henüz ölçülmeyen: okuma doğruluğu ve VLM kıyası

Karakter modelinin 31 sınıfı (I, J, O, Q, W yok; R ve X var) Vietnam plakalarının harf kümesiyle aynı. Okuma doğruluğunu ölçmek için bu harf kümesine uyan, metin etiketli bağımsız bir set gerekiyor (ör. [VNLP](https://github.com/fict-labs/VNLP)). Tam plaka doğruluğu, CER ve Gemini VLM kıyası için `eval/evaluate.py` ve önbellekli Gemini istemcisi hazır; set ve API anahtarıyla tek komutla çalışır.

**Modellerin kendi doğrulama setlerindeki değerleri** (eğitim sonunda checkpoint'e kaydedilen, Ultralytics):

| Model | Görev | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| `plate_detection.pt` (YOLOv8n, 640 px, 100 epoch) | Plaka tespiti | 0,646 | 0,830 | 0,779 | 0,442 |
| `plate_reading.pt` (YOLOv8n, 640 px, 100 epoch) | Karakter tespiti (31 sınıf) | 1,000 | 1,000 | 0,995 | 0,870 |

Darboğaz plaka tespiti: karakter modeli kırpılmış plakada neredeyse hatasız, plaka modelinin kutu hassasiyeti (mAP50-95 0,44) ise düşük. Bağımsız testteki recall bulgusu da bunu destekliyor.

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

ONNX modelleriyle sunmak için önce `python -m scripts.export`, sonra `ANPR_BACKEND=onnx` (PyTorch'tan %17 daha hızlı, sonuçlar aynı).

## Değerlendirme

**Plaka tespiti ve hız (bağımsız set):**

```bash
git clone https://github.com/RobertLucian/license-plate-dataset /tmp/ro-src
python -m scripts.voc_to_yolo --src /tmp/ro-src/dataset --out data/ro
python -m scripts.export                                                      # ONNX (dinamik boyut)
yolo val model=models/plate_detection.pt data=data/ro/data.yaml batch=1        # mAP
python -m eval.benchmark --images data/ro/images                              # gecikme ve arka uç uyumu
```

**Okuma doğruluğu ve VLM kıyası:** test seti, modellerin eğitimde görmediği görsellerden oluşmalı:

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
eval/        evaluate.py (okuma doğruluğu + VLM kıyası), benchmark.py (gecikme), vlm.py (önbellekli Gemini istemcisi)
scripts/     export.py (ONNX, OpenVINO INT8), voc_to_yolo.py (test seti dönüştürme)
models/      plate_detection.pt, plate_reading.pt
main.py      Streamlit demo
```

---

**English summary.** A two-stage license plate reader (YOLOv8n plate detector + YOLOv8n character detector). On 534 held-out images from an independent dataset the plate detector reaches 0.756 mAP50 (0.779 on its own validation set). Exporting to ONNX with dynamic input shapes gives identical outputs on all 534 images and cuts CPU latency from 99 to 82 ms (p50); a fixed 640×640 export was 1.8× slower than PyTorch because it pads every frame to a square. Includes a FastAPI service with Docker, a Streamlit demo, a ready-to-run Gemini VLM comparison with a cached client, and 21 tests.
