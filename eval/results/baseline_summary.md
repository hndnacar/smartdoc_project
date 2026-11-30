# Baseline RAGAS Değerlendirme Özeti

- **Kaynak dosya:** `eval/results/baseline_20261127_180243.json`
- **Zaman damgası:** `20261127_180243`
- **Toplam soru sayısı:** 45 (35 cevaplanabilir: 19 `direct` + 16 `multi_hop`; 10 `unanswerable`)
- **Yapılandırma:** `mistral` (Ollama) | `paraphrase-multilingual-MiniLM-L12-v2` | `chunk_size=1000`, `chunk_overlap=200`, `k=3` | Judge: `gemini-3.5-flash-lite`

## 1. Cevaplanabilir Sorular İçin RAGAS Metrik Ortalamaları (n = 35)

| Metrik | Cevaplanabilir (n = 35) | Direct (n = 19) | Multi-hop (n = 16) |
| --- | ---: | ---: | ---: |
| Faithfulness (Sadakat) | **0.6793** | 0.6482 | 0.7162 |
| Answer Relevancy (Cevap İlgililiği) | **0.8659** | 0.8634 | 0.8689 |
| Context Precision (Bağlam Kesinliği) | **0.5048** | 0.7544 | 0.2083 |
| Context Recall (Bağlam Duyarlılığı) | **0.9024** | 0.9474 | 0.8490 |

## 2. Cevapsız Sorular (Unanswerable) Özeti (n = 10)

| Durum | Sayı | Oran | Soru ID'leri |
| --- | ---: | ---: | --- |
| Doğru Reddetme (`abstained = true`) | 7 | %70.00 (0.7000) | Q36, Q38, Q39, Q41, Q42, Q43, Q44 |
| Halüsinasyon (`abstained = false`) | 3 | %30.00 (0.3000) | Q37, Q40, Q45 |
| **Toplam** | **10** | **%100.00** | **Q36–Q45** |

> *Not:* `Q37` ve `Q45` açık bilgi uydurma içerirken, `Q40` yanıtında bilginin belgede verilmediğini belirtmesine karşın standart reddetme kalıbıyla eşleşmediği için JSON çıktısında `abstained = false` (halüsinasyon) olarak sınıflandırılmıştır.

## 3. Cevapsız Sorularda Metrik Yorum Notu

Cevap İlgililiği (Answer Relevancy), bilgi bulunmadığını belirten doğru reddetme yanıtlarını soruyu doğrudan yanıtlamadığı için `0.0000` olarak cezalandırırken, uydurma bir yanıt üreten halüsinasyonlara (ör. Q37 ve Q45) yüksek puan vererek sistemin başarısını tersine gösterir. Bağlam Kesinliği (Context Precision) ise getirilen parçaların doğru cevabı destekleme oranını ölçtüğünden, dokümanlarda cevabı zaten bulunmayan sorularda erişim mekanizmasının kalitesinden bağımsız olarak doğası gereği `0.0000` sonucunu üretir.
