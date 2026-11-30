# SmartDoc — Kurumsal Dökümanlar İçin Yerel RAG Asistanı

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?logo=flask&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL%20RAG-1C3C3C?logo=chainlink&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-005BB5)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(Local)-222222)
![RAGAS](https://img.shields.io/badge/Evaluation-RAGAS-10B981)
![SQLite](https://img.shields.io/badge/Feedback-SQLite-003B57?logo=sqlite&logoColor=white)

**SmartDoc**, kurumsal PDF dökümanlarını (İK politikaları, teknik kılavuzlar, üretim prosedürleri vb.) tamamen **yerel dil modelleri (Ollama)** ve **FAISS vektör veritabanı** ile indeksleyip Türkçe soru-cevap yapabilen uçtan uca bir **RAG (Retrieval-Augmented Generation)** uygulamasıdır.

Proje yalnızca bir sohbet arayüzünden ibaret değildir; gerçek sistemlerde kaliteyi ölçmek ve sürekli iyileştirmek için **RAGAS tabanlı otomatik değerlendirme katmanı** ve **kullanıcı geri bildirimi (👍 / 👎 + yorum → SQLite → test seti besleme) döngüsü** içerir.

---

## Öne Çıkan Özellikler

- **%100 Yerel Çalışma & Veri Gizliliği:** PDF parçalama, çok dilli vektörleştirme (`paraphrase-multilingual-MiniLM-L12-v2`), FAISS araması ve Ollama (`mistral` / `llama3.2`) çıkarımı tamamen yerel makinede çalışır; kurumsal belgeler dış sunuculara gönderilmez.
- **Canlı PDF Yükleme & Anında İndeksleme:** Hem *Döküman Yönetimi* sekmesinden hem de sohbet penceresindeki ataş ikonundan yeni PDF yüklenebilir; belge otomatik olarak `chunk_size=1000`, `chunk_overlap=200` ayarlarıyla parçalanıp FAISS indeksine eklenir.
- **Halüsinasyon Önleyici Sistem İstemi:** Bağlamda bilgisi bulunmayan sorularda uydurma cevap yerine *"Bu konu hakkında dökümanlarda bilgi bulamadım"* yanıtı hedeflenir.
- **Kullanıcı Geri Bildirimi Döngüsü:** Her asistan cevabının altında 👍 / 👎 değerlendirme butonları ve isteğe bağlı kısa yorum alanı bulunur. Kayıtlar soru, cevap, getirilen kaynak parçaları, model adı ve zaman damgasıyla yerel `feedback/feedback.db` (SQLite) dosyasına yazılır.
- **Raporlama ve Test Seti Büyütme:** `feedback/report.py` memnuniyet oranını, en çok 👎 alan soruları ve yorumları raporlar; `feedback/export_to_eval.py` seçilen olumsuz geri bildirimleri `category: "from_feedback"` etiketiyle doğrudan `eval/dataset.json` test setine aktarır.
- **RAGAS Değerlendirme Katmanı:** 45 soruluk doğrulanmış Türkçe test seti (`direct`, `multi_hop`, `unanswerable`) üzerinde `Faithfulness`, `Answer Relevancy`, `Context Precision` ve `Context Recall` metriklerini ölçer.

---

## Ekran Görüntüleri

### Gösterge Paneli ve Canlı BI Asistanı
Kullanıcılar kurumsal panel üzerinden sohbet penceresini açıp yüklü PDF'lere dayanarak anlık Türkçe sorular sorabilir ve her cevabı 👍 / 👎 ile değerlendirebilir.

![Gösterge Paneli ve BI Asistanı](assets/screenshots/02_dashboard_chat.png)

### Döküman Yönetimi
Yeni PDF dosyalarını tek tıkla sisteme öğretebilir ve indekslenmiş belgeleri anlık olarak takip edebilirsiniz.

![Döküman Yönetimi](assets/screenshots/03_documents.png)

### Sohbet Geri Bildirimi & Giriş Ekranı

| BI Asistanı ve 👍/👎 Geri Bildirim | Giriş Ekranı |
| :---: | :---: |
| ![Sohbet Geri Bildirimi](assets/screenshots/04_chat_feedback.png) | ![Giriş Ekranı](assets/screenshots/01_login.png) |

---

## Sistem Mimarisi

```mermaid
flowchart LR
    PDF["PDF Dökümanları (docs/)"] --> SPLIT["PyPDFLoader + TextSplitter (1000 / 200)"]
    SPLIT --> EMB["HuggingFace Multilingual Embeddings"]
    EMB --> FAISS[("FAISS Vektör Deposu (k=3)")]

    UI["Web Arayüzü (index.html)"] -- "POST /ask" --> API["Flask REST API (app.py)"]
    API --> FAISS
    FAISS -- "Top-3 Bağlam" --> LLM["Yerel LLM (Ollama: mistral / llama3.2)"]
    LLM -- "Cevap + Kaynaklar" --> UI

    UI -- "POST / PATCH /feedback" --> API
    API --> DB[("SQLite (feedback/feedback.db)")]
    DB --> REP["feedback/report.py (Memnuniyet Raporu)"]
    DB --> EXP["feedback/export_to_eval.py (👎 -> Test Seti)"]
    EXP --> DS["eval/dataset.json (45+ Soru)"]
    DS --> RAGAS["eval/run_ragas.py (RAGAS + Gemini Judge)"]
```

---

## RAGAS Baseline Değerlendirme Sonuçları

Mevcut temel (baseline) RAG hattı (`mistral`, `paraphrase-multilingual-MiniLM-L12-v2`, `chunk_size=1000`, `chunk_overlap=200`, `k=3`, Judge: `gemini-3.5-flash-lite`) 45 soruluk test seti üzerinde ölçülmüştür. Ayrıntılı rapor: [`eval/results/baseline_summary.md`](eval/results/baseline_summary.md).

### Cevaplanabilir Sorular (n = 35)

| Metrik | Cevaplanabilir (n = 35) | Direct (n = 19) | Multi-hop (n = 16) |
| --- | ---: | ---: | ---: |
| **Faithfulness** (Sadakat) | **0.6793** | 0.6482 | 0.7162 |
| **Answer Relevancy** (Cevap İlgililiği) | **0.8659** | 0.8634 | 0.8689 |
| **Context Precision** (Bağlam Kesinliği) | **0.5048** | 0.7544 | 0.2083 |
| **Context Recall** (Bağlam Duyarlılığı) | **0.9024** | 0.9474 | 0.8490 |

### Cevapsız Sorular — Unanswerable (n = 10)

| Durum | Sayı | Oran | Soru ID'leri |
| --- | ---: | ---: | --- |
| Doğru Reddetme (`abstained = true`) | 7 | %70.00 (0.7000) | Q36, Q38, Q39, Q41, Q42, Q43, Q44 |
| Halüsinasyon (`abstained = false`) | 3 | %30.00 (0.3000) | Q37, Q40, Q45 |

> **Metrik Notu:** Cevapsız sorularda *Answer Relevancy* doğru reddetme yanıtlarını `0.0000` ile cezalandırıp uydurma yanıtlara yüksek puan verebildiği, *Context Precision* ise belgede cevap bulunmadığı için doğası gereği `0.0000` döndürdüğü için cevaplanabilir ve cevapsız sorular ayrı raporlanır.

---

## Proje Yapısı

```text
smartdoc_project/
├── app.py                              # Flask REST API, RAG boru hattı ve /feedback rotaları
├── index.html                          # Tek sayfalık web arayüzü ve sohbet + 👍/👎 geri bildirim bileşeni
├── create_db.py                        # Örnek PDF'ten FAISS indeksi oluşturma betiği
├── docs/                               # Örnek kurumsal PDF belgeleri
│   ├── MarturFompak2.pdf               # İnsan Kaynakları ve Etik Politikaları (HR-2026-002)
│   └── MarturFompak3.pdf               # Teknik Kılavuzlar ve Üretim Süreçleri (TECH-2026-003)
├── faiss_index/                        # Hazır FAISS vektör veritabanı
├── feedback/
│   ├── db.py                           # Yerel SQLite (feedback/feedback.db) veri erişim katmanı
│   ├── report.py                       # Memnuniyet oranı, en çok 👎 alan sorular ve yorumlar raporu
│   └── export_to_eval.py               # 👎 alan soruları eval/dataset.json'a aktaran etkileşimli betik
├── eval/
│   ├── dataset.json                    # 45 soruluk Türkçe test seti (direct / multi_hop / unanswerable)
│   ├── run_ragas.py                    # RAGAS değerlendirme betiği (Gemini Judge, 429 retry & cache)
│   └── results/
│       ├── baseline_20261127_180243.json
│       ├── baseline_20261127_180243.csv
│       └── baseline_summary.md         # Cevaplanabilir / cevapsız ayrıştırılmış baseline özeti
├── assets/screenshots/                 # README ekran görüntüleri
├── .env.example                        # Ortam değişkeni şablonu (gerçek anahtar içermez)
└── .gitignore                          # .env, feedback.db ve önbellek gizlilik kuralları
```

---

## Kurulum ve Çalıştırma

### 1. Ön Gereksinimler
- **Python 3.10+**
- **[Ollama](https://ollama.com/)** kurulu ve çalışır durumda olmalı

Gerekli yerel modeli indirin:

```bash
# Varsayılan değerlendirme modeli
ollama pull mistral

# İsteğe bağlı: CPU üzerinde daha hızlı yanıt için hafif model
ollama pull llama3.2
```

### 2. Repoyu Klonlayın ve Bağımlılıkları Kurun

```bash
git clone https://github.com/hndnacar/smartdoc_project.git
cd smartdoc_project

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install flask flask-cors langchain langchain-community langchain-huggingface langchain-ollama faiss-cpu pypdf sentence-transformers requests python-dotenv
```

### 3. Uygulamayı Başlatın

```bash
# Varsayılan (mistral) ile başlatma:
python app.py

# CPU'da daha hızlı test için llama3.2 ile başlatma (Windows PowerShell):
$env:OLLAMA_MODEL="llama3.2"; python app.py
```

Sunucu `http://127.0.0.1:5000` adresinde ayağa kalktığında **`index.html`** dosyasını tarayıcınızda açın.

- **Demo Giriş Bilgileri:** Kullanıcı adı `demo` / Şifre `smartdoc2026`

---

## API Uç Noktaları

| Metot | Uç Nokta | Açıklama |
| --- | --- | --- |
| `POST` | `/ask` | Kullanıcı sorusunu RAG zincirinden geçirir; `answer`, `sources` ve `model` döner. |
| `POST` | `/upload` | Yüklenen PDF dosyasını parçalar, FAISS indeksine ekler ve kaydeder. |
| `GET` | `/list_docs` | `docs/` klasöründeki yüklü PDF dosyalarını listeler. |
| `POST` | `/clear_memory` | Yüklenen PDF'leri ve FAISS hafızasını sıfırlar. |
| `POST` | `/feedback` | 👍/👎 değerlendirmesini, yorumu, kaynak parçalarını, model adını ve zaman damgasını SQLite'a kaydeder. |
| `PATCH` | `/feedback/<id>` | Mevcut bir geri bildirim kaydının puanını veya isteğe bağlı yorumunu günceller. |

---

## Geri Bildirim ve Değerlendirme Araçları

### Kullanıcı Geri Bildirimi Raporu
```bash
python feedback/report.py
```
Memnuniyet oranını (`👍 / toplam`), en çok `👎` alan soruları ve bırakılan tüm kullanıcı yorumlarını listeler.

### Olumsuz Geri Bildirimleri Test Setine Aktarma
```bash
python feedback/export_to_eval.py
```
`👎` alan soruları numaralandırarak listeler; seçtiğiniz kayıtları `category: "from_feedback"` ve boş `reference_answer` alanı (elle doldurulmak üzere) ile `eval/dataset.json` dosyasına ekler.

### RAGAS Değerlendirmesini Çalıştırma (İsteğe Bağlı)
RAGAS değerlendirme betiği yalnızca yargıç (judge) puanlaması için Gemini API kullanır. `.env.example` dosyasını `.env` olarak kopyalayıp kendi anahtarınızı ekleyin:

```bash
cp .env.example .env
# .env içine kendi GEMINI_API_KEY değerinizi yazın

python eval/run_ragas.py --tag experiment_1
```

---

## Gizlilik ve Güvenlik

- **API Anahtarları:** `.env` dosyası `.gitignore` içindedir ve repoya kesinlikle dahil edilmez; yalnızca boş şablon olan `.env.example` paylaşılır.
- **Kullanıcı Geri Bildirimleri:** `feedback/feedback.db` (SQLite) dosyası `.gitignore` kapsamındadır; gerçek kullanıcı soruları ve yorumları yalnızca yerel ortamda tutulur.
- **Değerlendirme Önbelleği ve Yerel Belgeler:** `eval/.cache/` ile gizli/kişisel yerel test belgeleri versiyon kontrolü dışında bırakılır.
