<div align="center">

# 📄 SmartDoc — Kurumsal Dökümanlar İçin Yerel RAG Asistanı

**%100 Yerel LLM (Ollama) · LangChain LCEL · FAISS Vektör Arama · Halüsinasyon Koruması · RAGAS Değerlendirme · SQLite Geri Bildirim Döngüsü**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?style=flat-square&logo=flask&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-LCEL%20RAG-1C3C3C?style=flat-square&logo=chainlink&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-005BB5?style=flat-square)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(Local)-222222?style=flat-square)
![RAGAS](https://img.shields.io/badge/Evaluation-RAGAS-10B981?style=flat-square)
![SQLite](https://img.shields.io/badge/Feedback-SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

<p>
  <a href="https://hndnacar.github.io/smartdoc.html">Proje Vitrini</a> •
  <a href="#ekran-görüntüleri">Ekran Görüntüleri</a> •
  <a href="#sistem-mimarisi-ve-teknik-parametreler">Mimari</a> •
  <a href="#ragas-baseline-değerlendirme-sonuçları">RAGAS Sonuçları</a> •
  <a href="#kurulum-ve-çalıştırma">Kurulum</a> •
  <a href="#api-uç-noktaları-ve-örnek-şemalar">API</a>
</p>

<img src="assets/screenshots/03_chat_qa_feedback.png" alt="SmartDoc Canlı BI Asistanı ve Kaynak Teyitli Soru-Cevap" width="96%" />

</div>

---

**SmartDoc**, kurumsal PDF dökümanlarını (İnsan Kaynakları politikaları, etik ilkeler, teknik üretim kılavuzları, kalite ve İSG prosedürleri vb.) tamamen **yerel dil modelleri (Ollama)**, **çok dilli Hugging Face gömme (embedding) modelleri** ve **FAISS vektör veritabanı** ile indeksleyip Türkçe soru-cevap yapabilen uçtan uca bir **RAG (Retrieval-Augmented Generation)** platformudur.

Proje yalnızca bir sohbet arayüzünden ibaret değildir; gerçek kurumsal RAG sistemlerinde yanıt kalitesini bilimsel olarak ölçmek ve sürekli iyileştirmek için **RAGAS tabanlı otomatik değerlendirme katmanı** ile **uçtan uca kullanıcı geri bildirimi (👍 / 👎 + yorum → SQLite → raporlama → test seti besleme) döngüsü** içerir.

---

## İçindekiler

- [Öne Çıkan Özellikler ve Modüller](#öne-çıkan-özellikler-ve-modüller)
- [Ekran Görüntüleri](#ekran-görüntüleri)
- [Sistem Mimarisi ve Teknik Parametreler](#sistem-mimarisi-ve-teknik-parametreler)
- [Örnek Kurumsal Bilgi Bankası](#örnek-kurumsal-bilgi-bankası)
- [RAGAS Baseline Değerlendirme Sonuçları](#ragas-baseline-değerlendirme-sonuçları)
- [Proje Yapısı](#proje-yapısı)
- [Kurulum ve Çalıştırma](#kurulum-ve-çalıştırma)
- [API Uç Noktaları ve Örnek Şemalar](#api-uç-noktaları-ve-örnek-şemalar)
- [Geri Bildirim ve Değerlendirme Araçları](#geri-bildirim-ve-değerlendirme-araçları)
- [Gizlilik ve Güvenlik](#gizlilik-ve-güvenlik)

---

## Öne Çıkan Özellikler ve Modüller

- **%100 Yerel Çalışma & Kurumsal Veri Gizliliği:** PDF metin çıkarma (`PyPDFLoader`), parçalama (`RecursiveCharacterTextSplitter`), çok dilli vektörleştirme (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), FAISS benzerlik araması (`k=3`) ve Ollama (`mistral` / `llama3.2`, `temperature=0.0`) çıkarımı tamamen yerel makinede çalışır; kurumsal belgeler dış bulut API'lerine gönderilmez.
- **4 Sekmeli Kurumsal Web Paneli (`index.html`):**
  - **Kurumsal Giriş Ekranı:** Demo oturum doğrulaması ve kullanıcı profili/çıkış akışı.
  - **Gösterge Paneli:** Aktif yerel dil modeli, FAISS vektör veritabanı bağlantı durumu ve sistem sağlığı özet kartları.
  - **Döküman Yönetimi:** Sürükle/tıkla alanı veya sohbet içi ataş (📎) ikonu üzerinden canlı PDF yükleme, `chunk_size=1000` / `chunk_overlap=200` ile anında parçalama, FAISS indeksine ekleme ve başlangıçtaki yer tutucu kaydı otomatik temizleme.
  - **İK Raporları:** Departman bazlı çalışan sayısı, tamamlanan eğitim saatleri ve hedef uyum oranlarını sunan kurumsal rapor görünümü.
  - **Sistem Ayarları:** Tek tıkla yüklü PDF'leri ve FAISS vektör hafızasını sıfırlayıp temiz bir bellek başlatma (`POST /clear_memory`).
- **Yüzen BI Asistanı & Halüsinasyon Koruması:** Sıkı Türkçe sistem istemi sayesinde bağlamda yanıtı bulunmayan sorularda uydurma bilgi üretmek yerine *"Bu konu hakkında dökümanlarda bilgi bulamadım"* yanıtı hedeflenir; her yanıt *"Kaynaktan Teyitli"* rozetiyle sunulur.
- **Kullanıcı Geri Bildirimi & Sürekli İyileştirme Döngüsü (`feedback/`):**
  - Her asistan cevabının altında 👍 / 👎 değerlendirme butonları ve isteğe bağlı kısa yorum (en fazla 300 karakter) girişi yer alır.
  - Geri bildirimler soru, cevap, getirilen bağlam parçaları (`sources`), model adı, puan, yorum ve ISO-8601 zaman damgasıyla yerel `feedback/feedback.db` (SQLite) veritabanına kaydedilir (`POST /feedback`) ve sonradan güncellenebilir (`PATCH /feedback/<id>`).
  - `feedback/report.py` memnuniyet oranını, en çok 👎 alan soruları ve bırakılan tüm kullanıcı yorumlarını özetler.
  - `feedback/export_to_eval.py` seçilen olumsuz geri bildirimleri mükerrer kontrolü yaparak otomatik ardışık ID (`Q46+`) ve `category: "from_feedback"` etiketiyle doğrudan `eval/dataset.json` test setine aktarır.
- **RAGAS Otomatik Değerlendirme Katmanı (`eval/`):** 45 soruluk elle doğrulanmış Türkçe test seti (`19 direct`, `16 multi_hop`, `10 unanswerable`) üzerinde `Faithfulness`, `Answer Relevancy`, `Context Precision` ve `Context Recall` metriklerini Gemini Judge (429 rate-limit yeniden deneme ve yerel önbellekleme destekli) ile ölçer; cevapsız sorularda doğru reddetme (`abstained`) oranını ayrıca raporlar.

---

## Ekran Görüntüleri

### 1. Kurumsal Giriş Ekranı
Kullanıcı adı ve şifre doğrulaması ile güvenli oturum açma ekranı (`demo` / `smartdoc2026`).

![Kurumsal Giriş Ekranı](assets/screenshots/01_login.png)

### 2. Gösterge Paneli (Genel Bakış)
Yerel Ollama dil modeli, FAISS vektör veritabanı bağlantı durumu, sistem sağlığı göstergeleri ve sağ alt köşede yüzen BI Asistanı erişim düğmesi.

![Gösterge Paneli](assets/screenshots/02_dashboard.png)

### 3. Canlı BI Asistanı: Kaynak Teyitli Soru-Cevap & 👍 Geri Bildirim
Kurumsal PDF'lerden getirilen bağlamla üretilen Türkçe yanıt, *"Kaynaktan Teyitli"* rozeti, 👍/👎 puanlama ve SQLite'a anlık kaydedilen kullanıcı yorumu.

![Canlı BI Asistanı ve Geri Bildirim](assets/screenshots/03_chat_qa_feedback.png)

### 4. Halüsinasyon Koruması (Kapsam Dışı Soru Reddi)
Yüklü kurumsal dökümanlarda yer almayan bir soru sorulduğunda sistem bilgi uydurmadan reddetme yanıtı verir.

![Halüsinasyon Koruması](assets/screenshots/04_chat_hallucination_guard.png)

### 5. Döküman Yönetimi (Canlı PDF Yükleme & İndeksleme)
Yeni PDF dosyalarını tek tıkla parçalayıp FAISS vektör veritabanına ekleme ve aktif bilgi bankasındaki belgeleri anlık listeleme.

![Döküman Yönetimi](assets/screenshots/05_documents.png)

### 6. İK Raporları & Sistem Ayarları

| İK Raporları (Eğitim İstatistikleri) | Sistem Ayarları (FAISS Hafıza Sıfırlama) |
| :---: | :---: |
| ![İK Raporları](assets/screenshots/06_hr_reports.png) | ![Sistem Ayarları](assets/screenshots/07_settings.png) |

---

## Sistem Mimarisi ve Teknik Parametreler

```mermaid
flowchart LR
    PDF["PDF Dökümanları (docs/)"] --> SPLIT["PyPDFLoader + RecursiveCharacterTextSplitter (1000 / 200)"]
    SPLIT --> EMB["HuggingFace Multilingual Embeddings (MiniLM-L12-v2)"]
    EMB --> FAISS[("FAISS Vektör Deposu (k=3)")]

    UI["Tek Sayfalık Web Arayüzü (index.html)"] -- "POST /ask" --> API["Flask REST API (app.py)"]
    UI -- "POST /upload" --> API
    API --> FAISS
    FAISS -- "Top-3 Bağlam" --> LLM["Yerel LLM (Ollama: mistral / llama3.2, T=0.0)"]
    LLM -- "Cevap + Kaynaklar" --> UI

    UI -- "POST / PATCH /feedback" --> API
    API --> DB[("SQLite (feedback/feedback.db)")]
    DB --> REP["feedback/report.py (Memnuniyet Raporu)"]
    DB --> EXP["feedback/export_to_eval.py (👎 -> Test Seti)"]
    EXP --> DS["eval/dataset.json (45+ Soru)"]
    DS --> RAGAS["eval/run_ragas.py (RAGAS + Gemini Judge)"]
```

### Temel RAG & Sistem Parametreleri

| Bileşen | Yapılandırma / Değer | Açıklama |
| --- | --- | --- |
| **PDF Yükleyici** | `PyPDFLoader` | Kurumsal PDF belgelerini sayfa bazlı metne dönüştürür. |
| **Metin Parçalama** | `chunk_size=1000`, `chunk_overlap=200` | `RecursiveCharacterTextSplitter` ile bağlam bütünlüğünü koruyarak böler. |
| **Embedding Modeli** | `paraphrase-multilingual-MiniLM-L12-v2` | Türkçe dâhil çok dilli anlamsal arama için yerel Hugging Face modeli. |
| **Vektör Veritabanı** | `FAISS` (`faiss_index/`, `k=3`) | Diskte kalıcı yerel indeks; her sorguda en yakın 3 parça getirilir. |
| **Yerel LLM** | `Ollama` (`mistral` / `llama3.2`, `temperature=0.0`) | `OLLAMA_MODEL` ortam değişkeniyle seçilebilir; deterministik üretim. |
| **Orkestrasyon** | `LangChain LCEL` | `retriever \| format_docs \| prompt \| llm \| StrOutputParser()` zinciri. |
| **Geri Bildirim Deposu** | `SQLite` (`feedback/feedback.db`) | `question`, `answer`, `sources`, `model_name`, `rating`, `comment`, `timestamp`. |

---

## Örnek Kurumsal Bilgi Bankası

Depoda sistemin doğrudan test edilebilmesi için hazır iki örnek kurumsal PDF belgesi ve önceden oluşturulmuş `faiss_index/` klasörü yer alır:

| Dosya | Belge No | Kapsam |
| --- | --- | --- |
| `docs/MarturFompak2.pdf` | `HR-2026-002` | **İnsan Kaynakları ve Etik Politikaları** — İşe alım ilkeleri, 5 günlük mavi yaka oryantasyonu, polivalans matrisi (1–4 skalası), 360° değerlendirme, ISO 45001 İSG hedefleri ve eğitim KPI'ları. |
| `docs/MarturFompak3.pdf` | `TECH-2026-003` | **Teknik Kılavuzlar ve Üretim Süreçleri** — Poliüretan enjeksiyon (55–65°C kalıp sıcaklığı), CAD/CAM kılıf kesimi, FMVSS 302 & NVH doğrulama testleri, çevrim süresi (< %2 sapma), plansız duruş (< %3) ve SMED (< 10 dk) KPI'ları. |

---

## RAGAS Baseline Değerlendirme Sonuçları

Mevcut temel (baseline) RAG hattı (`mistral`, `paraphrase-multilingual-MiniLM-L12-v2`, `chunk_size=1000`, `chunk_overlap=200`, `k=3`, Judge: `gemini-3.5-flash-lite`) 45 soruluk doğrulanmış Türkçe test seti üzerinde ölçülmüştür. Ayrıntılı rapor: [`eval/results/baseline_summary.md`](eval/results/baseline_summary.md).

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

### Baseline Analiz Notları
- **Yüksek Bağlam Duyarlılığı (`0.9024`):** Doğru bilginin büyük oranda getirilen ilk 3 parçanın içine girdiği görülmektedir (`direct` sorularda `0.9474`).
- **Multi-hop Bağlam Kesinliği (`0.2083`):** Birden fazla belge/bölüm birleştiren sorularda `k=3` sabit vektör araması gürültülü parçaları üst sıralara alabilmektedir; bu bulgu hibrit arama (BM25 + Dense) ve reranking iyileştirmeleri için somut bir temel oluşturur.
- **Metrik Ayrıştırma Notu:** Cevapsız sorularda *Answer Relevancy* doğru reddetme yanıtlarını `0.0000` ile cezalandırıp uydurma yanıtlara yüksek puan verebildiği, *Context Precision* ise belgede cevap bulunmadığı için doğası gereği `0.0000` döndürdüğü için cevaplanabilir ve cevapsız sorular ayrı raporlanır.

---

## Proje Yapısı

```text
smartdoc_project/
├── app.py                              # Flask REST API, LCEL RAG hattı ve /feedback uç noktaları
├── index.html                          # 4 sekmeli kurumsal panel, sohbet arayüzü ve 👍/👎 geri bildirim bileşeni
├── create_db.py                        # Örnek PDF'ten sıfırdan FAISS vektör veritabanı oluşturma betiği
├── test_hf.py                          # Hugging Face Inference API bağlantı test betiği
├── docs/                               # Örnek kurumsal PDF belgeleri
│   ├── MarturFompak2.pdf               # İnsan Kaynakları ve Etik Politikaları (HR-2026-002)
│   └── MarturFompak3.pdf               # Teknik Kılavuzlar ve Üretim Süreçleri (TECH-2026-003)
├── faiss_index/                        # Hazır FAISS vektör veritabanı (index.faiss & index.pkl)
├── feedback/
│   ├── db.py                           # Yerel SQLite (feedback/feedback.db) CRUD ve puan normalizasyon katmanı
│   ├── report.py                       # Memnuniyet oranı, en çok 👎 alan sorular ve yorumlar CLI raporu
│   └── export_to_eval.py               # 👎 alan soruları eval/dataset.json test setine aktaran etkileşimli betik
├── eval/
│   ├── dataset.json                    # 45 soruluk doğrulanmış Türkçe test seti (direct / multi_hop / unanswerable)
│   ├── run_ragas.py                    # RAGAS değerlendirme betiği (Gemini Judge, 429 retry & önbellekleme)
│   └── results/
│       ├── baseline_20261127_180243.json
│       ├── baseline_20261127_180243.csv
│       └── baseline_summary.md         # Cevaplanabilir / cevapsız ayrıştırılmış baseline özeti
├── assets/screenshots/                 # Uygulama ekran görüntüleri (01_login.png – 07_settings.png)
├── .env.example                        # Ortam değişkeni şablonu (gerçek anahtar içermez)
└── .gitignore                          # .env, feedback.db, eval/.cache ve gizli belge koruma kuralları
```

---

## Kurulum ve Çalıştırma

### 1. Ön Gereksinimler
- **Python 3.10+**
- **[Ollama](https://ollama.com/)** kurulu ve arka planda çalışır durumda olmalı

Gerekli yerel modeli indirin:

```bash
# Varsayılan değerlendirme ve çalışma modeli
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
# Varsayılan (mistral) modeliyle başlatma:
python app.py

# CPU üzerinde daha hızlı test için llama3.2 ile başlatma (Windows PowerShell):
$env:OLLAMA_MODEL="llama3.2"; python app.py
```

Sunucu `http://127.0.0.1:5000` adresinde ayağa kalktığında **`index.html`** dosyasını tarayıcınızda açın.

- **Demo Giriş Bilgileri:** Kullanıcı adı `demo` / Şifre `smartdoc2026`
- **Vektör İndeksini Sıfırdan Oluşturmak İçin (İsteğe Bağlı):** `python create_db.py`

---

## API Uç Noktaları ve Örnek Şemalar

| Metot | Uç Nokta | Açıklama |
| --- | --- | --- |
| `POST` | `/ask` | Kullanıcı sorusunu RAG zincirinden geçirir; `answer`, `sources` (Top-3 bağlam) ve `model` döner. |
| `POST` | `/upload` | Yüklenen PDF dosyasını `secure_filename` ile kaydeder, parçalar, FAISS indeksine ekler ve zinciri yeniler. |
| `GET` | `/list_docs` | `docs/` klasöründeki yüklü PDF dosyalarını JSON listesi olarak döner. |
| `POST` | `/clear_memory` | Yüklenen PDF'leri ve FAISS hafızasını sıfırlayıp temiz bir vektör deposu oluşturur. |
| `POST` | `/feedback` | 👍/👎 değerlendirmesini, yorumu, kaynak parçalarını, model adını ve zaman damgasını SQLite'a kaydeder. |
| `PATCH` | `/feedback/<id>` | Mevcut bir geri bildirim kaydının puanını (`rating`) veya isteğe bağlı yorumunu (`comment`) günceller. |

### Örnek `/ask` İsteği ve Yanıtı

```json
// POST /ask
{
  "question": "Yeni işe başlayan mavi yaka çalışanların oryantasyon süresi kaç gündür?"
}
```

```json
// 200 OK
{
  "answer": "Yeni işe başlayan mavi yaka çalışanların oryantasyon süresi 5 gündür.",
  "sources": ["..."],
  "model": "mistral"
}
```

### Örnek `/feedback` İsteği

```json
// POST /feedback
{
  "question": "Yeni işe başlayan mavi yaka çalışanların oryantasyon süresi kaç gündür?",
  "answer": "Yeni işe başlayan mavi yaka çalışanların oryantasyon süresi 5 gündür.",
  "sources": ["..."],
  "model_name": "mistral",
  "rating": "up",
  "comment": "Net ve doğru cevap, teşekkürler."
}
```

---

## Geri Bildirim ve Değerlendirme Araçları

### Kullanıcı Geri Bildirimi Raporu
```bash
python feedback/report.py
python feedback/report.py --top 10
```
Memnuniyet oranını (`👍 / toplam`), en çok `👎` alan soruları ve bırakılan tüm kullanıcı yorumlarını listeler.

### Olumsuz Geri Bildirimleri Test Setine Aktarma
```bash
python feedback/export_to_eval.py
# Etkileşimsiz seçim örneği:
python feedback/export_to_eval.py --select 1,2
```
`👎` alan soruları numaralandırarak listeler; seçtiğiniz kayıtları `category: "from_feedback"` ve elle doldurulmak üzere boş `reference_answer` alanıyla `eval/dataset.json` dosyasına ekler.

### RAGAS Değerlendirmesini Çalıştırma (İsteğe Bağlı)
RAGAS değerlendirme betiği yalnızca yargıç (judge) puanlaması için Gemini API kullanır. `.env.example` dosyasını `.env` olarak kopyalayıp kendi anahtarınızı ekleyin:

```bash
cp .env.example .env
# .env içine kendi GEMINI_API_KEY değerinizi yazın

python eval/run_ragas.py --tag experiment_1
# Yalnızca yerel RAG smoke testi (API anahtarı gerekmez):
python eval/run_ragas.py --limit 5 --skip-judge
```

---

## Gizlilik ve Güvenlik

- **API Anahtarları:** `.env` dosyası `.gitignore` içindedir ve repoya kesinlikle dahil edilmez; yalnızca boş şablon olan `.env.example` paylaşılır.
- **Kullanıcı Geri Bildirimleri:** `feedback/feedback.db` (SQLite) dosyası `.gitignore` kapsamındadır; gerçek kullanıcı soruları, kaynak parçaları ve yorumlar yalnızca yerel ortamda tutulur.
- **Değerlendirme Önbelleği ve Yerel Belgeler:** `eval/.cache/` klasörü ve gizli/kişisel yerel test belgeleri (`docs/template_2.pdf`) versiyon kontrolü dışında bırakılır.
