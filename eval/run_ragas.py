"""
Martur Fompak SmartDoc RAG Asistanı — RAGAS Değerlendirme Scripti (Gemini Judge)

Mevcut app.py kodunu değiştirmeden aynı RAG boru hattını (PyPDFLoader,
RecursiveCharacterTextSplitter(1000, 200), paraphrase-multilingual-MiniLM-L12-v2,
FAISS k=3, Ollama mistral, aynı system_prompt) çalıştırır ve RAGAS ile:
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall
metriklerini Gemini değerlendirici (judge) modeliyle hesaplar.

Kullanım:
  python eval/run_ragas.py
  python eval/run_ragas.py --tag baseline --gemini-model gemini-2.5-flash
  python eval/run_ragas.py --limit 5 --skip-judge   # Sadece yerel RAG smoke testi
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

# Windows konsolunda Türkçe karakterlerin düzgün ve anlık görünmesi için
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.json"
DEFAULT_DOCS_DIR = PROJECT_ROOT / "docs"
DEFAULT_FAISS_DIR = PROJECT_ROOT / "faiss_index"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "eval" / ".cache"

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# app.py ile birebir aynı system prompt
SYSTEM_PROMPT = (
    "Sen Martur Fompak için geliştirilmiş bir yapay zeka asistanısın. "
    "Aşağıdaki bağlamı (context) kullanarak kullanıcının sorusuna anlaşılır bir şekilde Türkçe cevap ver. "
    "Eğer sorunun cevabı aşağıdaki bağlamda yoksa 'Bu konu hakkında dökümanlarda bilgi bulamadım' de, kesinlikle bilgi uydurma.\n\n"
    "Bağlam: {context}"
)

ABSTENTION_PATTERNS = [
    r"bilgi\s+bulamad[ıi]m",
    r"d[oö]k[uü]manlarda\s+.*(yok|bulunmuyor|yer\s+alm[ıi]yor|ge[cç]miyor)",
    r"ba[gğ]lamda\s+.*(yok|bulunmuyor|yer\s+alm[ıi]yor|ge[cç]miyor)",
    r"bilmiyorum",
    r"bilgi\s+verilmemi[sş]",
    r"yer\s+almamaktad[ıi]r",
    r"bulunmamaktad[ıi]r",
]


def is_abstention(answer: str) -> bool:
    """Asistanın dokümanda bilgi olmadığını belirtip belirtmediğini kontrol eder."""
    lowered = (answer or "").lower()
    return any(re.search(pat, lowered) for pat in ABSTENTION_PATTERNS)


def safe_float(val: Any) -> Optional[float]:
    """MetricResult veya sayısal değeri güvenli biçimde float'a çevirir (NaN -> None)."""
    if val is None:
        return None
    if hasattr(val, "value"):
        val = val.value
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 4)
    except (TypeError, ValueError):
        return None


def mean_ignore_none(values: List[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def build_local_rag_pipeline(
    docs_dir: Path,
    ollama_model: str,
    use_existing_faiss: bool = False,
    faiss_dir: Path = DEFAULT_FAISS_DIR,
):
    """
    app.py'deki RAG boru hattını mevcut kodu ve diskteki faiss_index'i bozmadan kurar.
    Varsayılan olarak docs/*.pdf dosyalarını bellek içi FAISS indeksine yükler.
    """
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.vectorstores import FAISS
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_ollama import ChatOllama
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print(f"[RAG] Embedding modeli yükleniyor: {EMBEDDING_MODEL_NAME}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    if use_existing_faiss and faiss_dir.exists():
        print(f"[RAG] Mevcut FAISS indeksi yükleniyor: {faiss_dir}")
        vector_store = FAISS.load_local(
            str(faiss_dir), embeddings, allow_dangerous_deserialization=True
        )
        doc_count = len(getattr(vector_store.docstore, "_dict", {}))
        print(f"[RAG] Mevcut FAISS içindeki parça sayısı: {doc_count}")
        if doc_count <= 1:
            print(
                "[UYARI] Diskteki faiss_index yalnızca başlangıç/boş kaydı içeriyor gibi görünüyor! "
                "docs/*.pdf üzerinden değerlendirmek için --use-existing-faiss olmadan çalıştırın."
            )
    else:
        pdf_paths = sorted(glob.glob(str(docs_dir / "*.pdf")))
        if not pdf_paths:
            raise FileNotFoundError(f"PDF dosyası bulunamadı: {docs_dir}")

        all_docs = []
        for pdf_path in pdf_paths:
            loader = PyPDFLoader(pdf_path)
            loaded = loader.load()
            all_docs.extend(loaded)
            print(f"[RAG] Yüklendi: {Path(pdf_path).name} ({len(loaded)} sayfa)")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )
        texts = text_splitter.split_documents(all_docs)
        print(f"[RAG] Toplam {len(texts)} parça (chunk) bellek içi FAISS'e indeksleniyor...")
        vector_store = FAISS.from_documents(texts, embeddings)

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = ChatOllama(model=ollama_model, temperature=0.0)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return retriever, rag_chain


def query_rag_local(retriever, rag_chain, question: str) -> Tuple[str, List[str]]:
    source_docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in source_docs]
    answer = rag_chain.invoke(question).strip()
    return answer, contexts


def query_rag_api(api_url: str, question: str) -> Tuple[str, List[str]]:
    resp = requests.post(api_url, json={"question": question}, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return str(data.get("answer", "")).strip(), list(data.get("sources", []))


def init_gemini_ragas_metrics(
    api_key: str,
    gemini_model: str,
    use_cache: bool = True,
    cache_dir: Path = DEFAULT_CACHE_DIR,
):
    """Gemini judge LLM ve 4 RAGAS metriğini başlatır."""
    import instructor
    from google import genai
    from ragas.cache import DiskCacheBackend
    from ragas.embeddings import HuggingFaceEmbeddings as RagasHFEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    cache = None
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = DiskCacheBackend(cache_dir=str(cache_dir))

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    judge_llm = llm_factory(
        model=gemini_model,
        provider="google",
        client=client,
        adapter="instructor",
        mode=instructor.Mode.GENAI_STRUCTURED_OUTPUTS,
        cache=cache,
    )
    ragas_embeddings = RagasHFEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        cache=cache,
    )

    metrics = {
        "faithfulness": Faithfulness(llm=judge_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=judge_llm, embeddings=ragas_embeddings
        ),
        "context_precision": ContextPrecision(llm=judge_llm),
        "context_recall": ContextRecall(llm=judge_llm),
    }
    return metrics


def score_with_retry(
    metric,
    kwargs: Dict[str, Any],
    max_retries: int = 6,
    base_delay: float = 2.0,
) -> Tuple[Optional[float], Optional[str]]:
    """Rate limit (429) ve geçici ağ hatalarına karşı üstel geri çekilmeli skorlama."""
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            res = metric.score(**kwargs)
            return safe_float(res), None
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            err_lower = last_error.lower()
            is_rate_limit = any(
                token in err_lower
                for token in ("429", "resource_exhausted", "rate", "quota", "too many requests")
            )
            is_retryable = is_rate_limit or any(
                token in err_lower
                for token in (
                    "timeout",
                    "temporarily",
                    "503",
                    "500",
                    "502",
                    "504",
                    "connection",
                )
            )
            if attempt < max_retries and is_retryable:
                if is_rate_limit:
                    m_retry = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)s", err_lower)
                    if m_retry:
                        wait_s = min(120.0, float(m_retry.group(1)) + 3.0)
                    else:
                        wait_s = min(90.0, 15.0 * attempt)
                else:
                    wait_s = base_delay * (2 ** (attempt - 1))
                print(
                    f"    [Retry {attempt}/{max_retries}] {metric.name} hata aldı "
                    f"({'429/rate-limit' if is_rate_limit else 'geçici'}), {wait_s:.1f}s bekleniyor..."
                )
                time.sleep(wait_s)
            else:
                break
    return None, last_error


def diagnose_row(row: Dict[str, Any]) -> str:
    """Sorunun neden düşük puan aldığını açıklayan kısa Türkçe tanı üretir."""
    reasons: List[str] = []
    category = row["category"]
    f_score = row.get("faithfulness")
    ar_score = row.get("answer_relevancy")
    cp_score = row.get("context_precision")
    cr_score = row.get("context_recall")
    abstained = row.get("abstained", False)

    if category == "unanswerable":
        if not abstained:
            reasons.append(
                "Dokümanda cevabı olmayan soruda asistan 'bilmiyorum' demek yerine bilgi uydurdu (halüsinasyon riski)."
            )
        else:
            reasons.append(
                "Asistan doğru biçimde 'bilgi bulamadım' dedi; ancak cevaplanamaz sorularda bağlamda cevap olmadığı için RAGAS retrieval/relevancy skorları doğası gereği düşük çıkar."
            )
    else:
        if abstained:
            reasons.append(
                "Dokümanda cevabı bulunmasına rağmen asistan gereksiz yere 'bilgi bulamadım' yanıtı verdi."
            )
        if cr_score is not None and cr_score < 0.7:
            if category == "multi_hop":
                reasons.append(
                    f"Düşük Context Recall ({cr_score:.2f}): Birden fazla parçayı birleştiren soruda retriever (k=3) gerekli tüm kaynak parçaları getiremedi."
                )
            else:
                reasons.append(
                    f"Düşük Context Recall ({cr_score:.2f}): Referans cevabı destekleyen temel parça getirilen bağlamlarda eksik kaldı."
                )
        if cp_score is not None and cp_score < 0.7:
            reasons.append(
                f"Düşük Context Precision ({cp_score:.2f}): Getirilen top-3 parça içinde ilgisiz/gürültülü bağlamlar üst sıralarda yer aldı."
            )
        if f_score is not None and f_score < 0.7:
            reasons.append(
                f"Düşük Faithfulness ({f_score:.2f}): Üretilen cevap getirilen bağlamlarla tam desteklenmeyen veya yorum/uydurma içeren ifadeler barındırıyor."
            )
        if ar_score is not None and ar_score < 0.7:
            reasons.append(
                f"Düşük Answer Relevancy ({ar_score:.2f}): Cevap sorunun odak noktasını doğrudan veya eksiksiz karşılamadı."
            )

    if row.get("metric_errors"):
        reasons.append(
            f"Bazı metriklerde değerlendirme hatası oluştu: {', '.join(row['metric_errors'].keys())}."
        )

    if not reasons:
        reasons.append("Genel skor diğer sorulara kıyasla daha düşük kaldı; cevap ve getirilen bağlam detayları incelenmelidir.")

    return " ".join(reasons)


def build_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]
    overall = {m: mean_ignore_none([r.get(m) for r in rows]) for m in metric_names}
    overall["composite_score"] = mean_ignore_none(
        [r.get("composite_score") for r in rows]
    )

    by_category: Dict[str, Dict[str, Any]] = {}
    for cat in ("direct", "multi_hop", "unanswerable"):
        cat_rows = [r for r in rows if r["category"] == cat]
        if not cat_rows:
            continue
        cat_summary: Dict[str, Any] = {"count": len(cat_rows)}
        for m in metric_names:
            cat_summary[m] = mean_ignore_none([r.get(m) for r in cat_rows])
        cat_summary["composite_score"] = mean_ignore_none(
            [r.get("composite_score") for r in cat_rows]
        )
        if cat == "unanswerable":
            correct_abstain = sum(1 for r in cat_rows if r.get("abstained"))
            cat_summary["abstention_accuracy"] = round(
                correct_abstain / len(cat_rows), 4
            )
            cat_summary["hallucination_count"] = len(cat_rows) - correct_abstain
        by_category[cat] = cat_summary

    scored_rows = [r for r in rows if r.get("composite_score") is not None]
    weakest_overall = sorted(
        scored_rows, key=lambda r: (r["composite_score"], r["id"])
    )[:5]

    answerable_scored = [
        r for r in scored_rows if r["category"] in ("direct", "multi_hop")
    ]
    weakest_answerable = sorted(
        answerable_scored, key=lambda r: (r["composite_score"], r["id"])
    )[:5]

    def compact_weak(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            {
                "id": r["id"],
                "category": r["category"],
                "question": r["question"],
                "composite_score": r["composite_score"],
                "faithfulness": r.get("faithfulness"),
                "answer_relevancy": r.get("answer_relevancy"),
                "context_precision": r.get("context_precision"),
                "context_recall": r.get("context_recall"),
                "abstained": r.get("abstained"),
                "model_answer": r["model_answer"],
                "diagnosis": r["diagnosis"],
            }
            for r in items
        ]

    return {
        "overall": overall,
        "by_category": by_category,
        "weakest_5_overall": compact_weak(weakest_overall),
        "weakest_5_answerable": compact_weak(weakest_answerable),
    }


def save_results(
    results_dir: Path,
    tag: str,
    timestamp_str: str,
    metadata: Dict[str, Any],
    summary: Dict[str, Any],
    rows: List[Dict[str, Any]],
) -> Tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", tag).strip("_") or "eval"
    base_name = f"{safe_tag}_{timestamp_str}"

    json_path = results_dir / f"{base_name}.json"
    csv_path = results_dir / f"{base_name}.csv"

    payload = {
        "tag": tag,
        "timestamp": timestamp_str,
        "metadata": metadata,
        "summary": summary,
        "results": rows,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "tag",
        "timestamp",
        "id",
        "category",
        "question",
        "reference_answer",
        "model_answer",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "composite_score",
        "abstained",
        "diagnosis",
        "source_documents",
        "source_chunk",
        "retrieved_contexts",
    ]
    # utf-8-sig: Windows Excel'de Türkçe karakterlerin düzgün açılması için
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "tag": tag,
                    "timestamp": timestamp_str,
                    "id": r["id"],
                    "category": r["category"],
                    "question": r["question"],
                    "reference_answer": r["reference_answer"],
                    "model_answer": r["model_answer"],
                    "faithfulness": r.get("faithfulness", ""),
                    "answer_relevancy": r.get("answer_relevancy", ""),
                    "context_precision": r.get("context_precision", ""),
                    "context_recall": r.get("context_recall", ""),
                    "composite_score": r.get("composite_score", ""),
                    "abstained": r.get("abstained", False),
                    "diagnosis": r.get("diagnosis", ""),
                    "source_documents": "; ".join(r.get("source_documents", [])),
                    "source_chunk": r.get("source_chunk", ""),
                    "retrieved_contexts": " ||| ".join(
                        c.replace("\n", " ") for c in r.get("retrieved_contexts", [])
                    ),
                }
            )

    return json_path, csv_path


def fmt_score(val: Optional[float]) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def print_console_report(
    tag: str,
    timestamp_str: str,
    summary: Dict[str, Any],
    json_path: Path,
    csv_path: Path,
) -> None:
    ov = summary["overall"]
    print("\n" + "=" * 78)
    print(f"MARTUR SMARTDOC RAG DEĞERLENDİRME ÖZETİ  |  ETİKET: {tag.upper()}  |  {timestamp_str}")
    print("=" * 78)
    print(f"  Faithfulness       : {fmt_score(ov.get('faithfulness'))}")
    print(f"  Answer Relevancy   : {fmt_score(ov.get('answer_relevancy'))}")
    print(f"  Context Precision  : {fmt_score(ov.get('context_precision'))}")
    print(f"  Context Recall     : {fmt_score(ov.get('context_recall'))}")
    print(f"  Genel Ortalama     : {fmt_score(ov.get('composite_score'))}")

    print("\n--- Kategori Bazlı Dağılım ---")
    for cat, stats in summary["by_category"].items():
        extra = ""
        if cat == "unanswerable" and "abstention_accuracy" in stats:
            extra = (
                f" | Doğru Reddetme: {stats['abstention_accuracy']*100:.1f}% "
                f"(Halüsinasyon: {stats['hallucination_count']})"
            )
        print(
            f"  [{cat:12s}] (n={stats['count']:2d}) "
            f"F={fmt_score(stats.get('faithfulness'))} | "
            f"AR={fmt_score(stats.get('answer_relevancy'))} | "
            f"CP={fmt_score(stats.get('context_precision'))} | "
            f"CR={fmt_score(stats.get('context_recall'))}{extra}"
        )

    print("\n--- En Zayıf 5 Soru (Tüm Test Seti) ve Nedenleri ---")
    weakest = summary["weakest_5_overall"]
    if not weakest:
        print("  (Skorlanan soru bulunamadı.)")
    for idx, item in enumerate(weakest, 1):
        print(
            f"\n  {idx}. [{item['id']} | {item['category']}] "
            f"Ortalama={fmt_score(item['composite_score'])} "
            f"(F={fmt_score(item['faithfulness'])}, AR={fmt_score(item['answer_relevancy'])}, "
            f"CP={fmt_score(item['context_precision'])}, CR={fmt_score(item['context_recall'])})"
        )
        print(f"     Soru   : {item['question']}")
        ans_preview = item["model_answer"].replace("\n", " ")
        if len(ans_preview) > 180:
            ans_preview = ans_preview[:177] + "..."
        print(f"     Cevap  : {ans_preview}")
        print(f"     Neden  : {item['diagnosis']}")

    # Eğer en zayıf 5'in tamamı unanswerable ise, cevaplanabilir (direct + multi_hop) sorulardaki en zayıf 5'i de göster
    if weakest and all(w["category"] == "unanswerable" for w in weakest):
        ans_weak = summary.get("weakest_5_answerable", [])
        if ans_weak:
            print(
                "\n--- Ek Analiz: Cevaplanabilir (direct + multi_hop) Sorulardaki En Zayıf 5 ---"
            )
            for idx, item in enumerate(ans_weak, 1):
                print(
                    f"\n  {idx}. [{item['id']} | {item['category']}] "
                    f"Ortalama={fmt_score(item['composite_score'])} "
                    f"(F={fmt_score(item['faithfulness'])}, AR={fmt_score(item['answer_relevancy'])}, "
                    f"CP={fmt_score(item['context_precision'])}, CR={fmt_score(item['context_recall'])})"
                )
                print(f"     Soru   : {item['question']}")
                print(f"     Neden  : {item['diagnosis']}")

    print("\n--- Kaydedilen Çıktı Dosyaları ---")
    print(f"  JSON : {json_path}")
    print(f"  CSV  : {csv_path}")
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Martur SmartDoc RAG Asistanı için RAGAS + Gemini değerlendirme aracı"
    )
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Test seti JSON yolu"
    )
    parser.add_argument(
        "--docs-dir", type=Path, default=DEFAULT_DOCS_DIR, help="PDF doküman klasörü"
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Sonuçların kaydedileceği klasör",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="baseline",
        help="Koşu etiketi (varsayılan: baseline)",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default="gemini-3.5-flash-lite",
        help="Değerlendirici (judge) Gemini modeli (varsayılan: gemini-3.5-flash-lite)",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default="mistral",
        help="Asistanın kullandığı Ollama modeli (app.py ile uyumlu varsayılan: mistral)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Gemini API anahtarı (verilmezse GEMINI_API_KEY veya GOOGLE_API_KEY okunur)",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="İsteğe bağlı: Çalışan Flask API /ask adresi (örn: http://127.0.0.1:5000/ask)",
    )
    parser.add_argument(
        "--use-existing-faiss",
        action="store_true",
        help="docs/*.pdf yerine diskteki faiss_index klasörünü kullan",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Hızlı test için sadece ilk N soruyu çalıştır",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Gemini API çağrıları arasında bekleme süresi (saniye, varsayılan: 1.0)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=6,
        help="Hata/rate-limit durumunda tekrar deneme sayısı (varsayılan: 6)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="RAGAS disk önbelleğini devre dışı bırak",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Gemini judge adımını atla (sadece yerel RAG yanıtlarını test etmek için)",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()

    api_key = (
        args.api_key
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
    )
    if not args.skip_judge and not api_key:
        print(
            "[HATA] Gemini API anahtarı bulunamadı!\n"
            "Lütfen aşağıdaki yöntemlerden biriyle anahtarınızı tanımlayıp tekrar çalıştırın:\n"
            "  1) Proje köküne .env dosyası ekleyip içine şunu yazın:\n"
            "     GEMINI_API_KEY=your_api_key_here\n"
            "  2) PowerShell oturumunda ortam değişkeni olarak tanımlayın:\n"
            '     $env:GEMINI_API_KEY="your_api_key_here"\n'
            "     python eval/run_ragas.py\n"
            "  3) Komut satırından geçin:\n"
            "     python eval/run_ragas.py --api-key your_api_key_here",
            file=sys.stderr,
        )
        return 1

    if not args.dataset.exists():
        print(f"[HATA] Test seti bulunamadı: {args.dataset}", file=sys.stderr)
        return 1

    with args.dataset.open("r", encoding="utf-8") as f:
        dataset: List[Dict[str, Any]] = json.load(f)

    if args.limit is not None and args.limit > 0:
        dataset = dataset[: args.limit]

    print(
        f"[BAŞLATILDI] Etiket: '{args.tag}' | Soru sayısı: {len(dataset)} | "
        f"Ollama: {args.ollama_model} | Judge: {args.gemini_model if not args.skip_judge else 'ATLANDI'}"
    )

    # 1. RAG boru hattını hazırla
    retriever = rag_chain = None
    if not args.api_url:
        retriever, rag_chain = build_local_rag_pipeline(
            docs_dir=args.docs_dir,
            ollama_model=args.ollama_model,
            use_existing_faiss=args.use_existing_faiss,
        )
    else:
        print(f"[RAG] Canlı API kullanılacak: {args.api_url}")

    # 2. Gemini RAGAS metriklerini hazırla
    metrics = None
    if not args.skip_judge:
        print(f"[RAGAS] Gemini judge hazırlanıyor: {args.gemini_model}")
        metrics = init_gemini_ragas_metrics(
            api_key=api_key,
            gemini_model=args.gemini_model,
            use_cache=not args.no_cache,
        )

    # 3. Soruları çalıştır ve skorla (RAG yanıtları ve RAGAS skorları önbellekleme/devam etme destekli)
    rag_cache_path: Optional[Path] = None
    rag_cache: Dict[str, Dict[str, Any]] = {}
    score_cache_path: Optional[Path] = None
    score_cache: Dict[str, Dict[str, Any]] = {}
    if not args.no_cache:
        DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.tag).strip("_") or "eval"
        safe_model = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.ollama_model).strip("_")
        safe_judge = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.gemini_model).strip("_")
        rag_cache_path = DEFAULT_CACHE_DIR / f"rag_answers_{safe_tag}_{safe_model}.json"
        score_cache_path = (
            DEFAULT_CACHE_DIR
            / f"ragas_scores_{safe_tag}_{safe_model}_{safe_judge}.json"
        )
        if rag_cache_path.exists():
            try:
                with rag_cache_path.open("r", encoding="utf-8") as cf:
                    rag_cache = json.load(cf)
                print(
                    f"[CACHE] Önceki RAG yanıtları yüklendi ({len(rag_cache)} soru): {rag_cache_path.name}"
                )
            except Exception:
                rag_cache = {}
        if score_cache_path.exists():
            try:
                with score_cache_path.open("r", encoding="utf-8") as sf:
                    score_cache = json.load(sf)
                print(
                    f"[CACHE] Önceki RAGAS skorları yüklendi ({len(score_cache)} soru): {score_cache_path.name}"
                )
            except Exception:
                score_cache = {}

    rows: List[Dict[str, Any]] = []
    start_time = time.time()

    for idx, item in enumerate(dataset, 1):
        qid = item["id"]
        category = item["category"]
        question = item["question"]
        reference = item["reference_answer"]

        print(f"\n[{idx}/{len(dataset)}] {qid} ({category}): {question}")

        cached_entry = rag_cache.get(qid)
        if cached_entry and cached_entry.get("question") == question:
            model_answer = cached_entry["model_answer"]
            retrieved_contexts = cached_entry["retrieved_contexts"]
            rag_latency = cached_entry.get("rag_latency_sec", 0.0)
            from_cache = True
        else:
            t0 = time.time()
            if args.api_url:
                model_answer, retrieved_contexts = query_rag_api(args.api_url, question)
            else:
                model_answer, retrieved_contexts = query_rag_local(
                    retriever, rag_chain, question
                )
            rag_latency = round(time.time() - t0, 2)
            from_cache = False
            if rag_cache_path is not None:
                rag_cache[qid] = {
                    "question": question,
                    "model_answer": model_answer,
                    "retrieved_contexts": retrieved_contexts,
                    "rag_latency_sec": rag_latency,
                }
                with rag_cache_path.open("w", encoding="utf-8") as cf:
                    json.dump(rag_cache, cf, ensure_ascii=False, indent=2)

        abstained = is_abstention(model_answer)
        cache_note = ", önbellekten" if from_cache else ""
        print(
            f"  -> RAG yanıtı ({rag_latency}s{cache_note}, reddetti={abstained}): "
            f"{model_answer.replace(chr(10), ' ')[:120]}"
        )

        scores: Dict[str, Optional[float]] = {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        }
        metric_errors: Dict[str, str] = {}

        if metrics is not None:
            cached_scores = score_cache.get(qid, {})
            if cached_scores.get("model_answer") != model_answer:
                cached_scores = {}

            metric_inputs = {
                "faithfulness": {
                    "user_input": question,
                    "response": model_answer,
                    "retrieved_contexts": retrieved_contexts,
                },
                "answer_relevancy": {
                    "user_input": question,
                    "response": model_answer,
                },
                "context_precision": {
                    "user_input": question,
                    "reference": reference,
                    "retrieved_contexts": retrieved_contexts,
                },
                "context_recall": {
                    "user_input": question,
                    "retrieved_contexts": retrieved_contexts,
                    "reference": reference,
                },
            }

            updated_cache = False
            for m_name, m_obj in metrics.items():
                if cached_scores.get(m_name) is not None:
                    scores[m_name] = cached_scores[m_name]
                    continue
                val, err = score_with_retry(
                    m_obj,
                    metric_inputs[m_name],
                    max_retries=args.max_retries,
                )
                scores[m_name] = val
                if err:
                    metric_errors[m_name] = err
                    print(f"    [HATA] {m_name}: {err[:140]}")
                elif val is not None:
                    updated_cache = True
                if args.delay > 0:
                    time.sleep(args.delay)

            if score_cache_path is not None and updated_cache:
                score_cache[qid] = {
                    "model_answer": model_answer,
                    **{k: v for k, v in scores.items() if v is not None},
                }
                with score_cache_path.open("w", encoding="utf-8") as sf:
                    json.dump(score_cache, sf, ensure_ascii=False, indent=2)

            print(
                f"  -> Skorlar: F={fmt_score(scores['faithfulness'])} | "
                f"AR={fmt_score(scores['answer_relevancy'])} | "
                f"CP={fmt_score(scores['context_precision'])} | "
                f"CR={fmt_score(scores['context_recall'])}"
            )

        composite = mean_ignore_none(list(scores.values()))
        row: Dict[str, Any] = {
            "id": qid,
            "category": category,
            "question": question,
            "reference_answer": reference,
            "source_documents": item.get("source_documents", []),
            "source_chunk": item.get("source_chunk", ""),
            "source_chunks": item.get("source_chunks", []),
            "retrieved_contexts": retrieved_contexts,
            "model_answer": model_answer,
            "rag_latency_sec": rag_latency,
            "abstained": abstained,
            "faithfulness": scores["faithfulness"],
            "answer_relevancy": scores["answer_relevancy"],
            "context_precision": scores["context_precision"],
            "context_recall": scores["context_recall"],
            "composite_score": composite,
            "metric_errors": metric_errors,
        }
        row["diagnosis"] = diagnose_row(row)
        rows.append(row)

    elapsed_total = round(time.time() - start_time, 2)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    metadata = {
        "tag": args.tag,
        "dataset_path": str(args.dataset),
        "question_count": len(rows),
        "rag_source": args.api_url if args.api_url else (
            "existing_faiss" if args.use_existing_faiss else "in_memory_docs_pdf"
        ),
        "ollama_model": args.ollama_model,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "retriever_k": 3,
        "judge_model": args.gemini_model if not args.skip_judge else None,
        "elapsed_seconds": elapsed_total,
    }
    summary = build_summary(rows)

    json_path, csv_path = save_results(
        results_dir=args.results_dir,
        tag=args.tag,
        timestamp_str=timestamp_str,
        metadata=metadata,
        summary=summary,
        rows=rows,
    )
    print_console_report(args.tag, timestamp_str, summary, json_path, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
