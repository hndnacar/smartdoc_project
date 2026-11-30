"""
👎 (olumsuz) geri bildirim alan soruları listeler ve kullanıcının seçtiklerini
eval/dataset.json test setine yeni kayıt olarak ekler.

Eklenen kayıtların formatı:
  - id: otomatik ardışık ID (örn. Q46, Q47, ...)
  - category: "from_feedback"
  - question: geri bildirimdeki soru
  - reference_answer: "" (kullanıcı elle doldurur)
  - source_documents: []
  - source_chunk: ""
  - source_chunks: []

Kullanım:
  python feedback/export_to_eval.py
  python feedback/export_to_eval.py --db feedback/feedback.db --dataset eval/dataset.json
  python feedback/export_to_eval.py --select 1,2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from feedback.db import DEFAULT_DB_PATH, fetch_all_feedback  # noqa: E402

DEFAULT_DATASET_PATH = PROJECT_ROOT / "eval" / "dataset.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def next_question_number(dataset: List[Dict[str, Any]]) -> int:
    max_num = 0
    for item in dataset:
        match = re.match(r"^Q(\d+)$", str(item.get("id", "")).strip())
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max_num + 1


def parse_selection(raw: str, max_index: int) -> List[int]:
    """'1,3,5', '1-3' veya 'all'/'hepsi' seçimini 1-tabanlı sıralı indekslere çevirir."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned in ("q", "quit", "iptal", "hayir", "hayır", "0"):
        return []
    if cleaned in ("all", "hepsi", "tümü", "tumu", "*"):
        return list(range(1, max_index + 1))

    selected: List[int] = []
    seen: Set[int] = set()
    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start > end:
                start, end = end, start
            for idx in range(start, end + 1):
                if 1 <= idx <= max_index and idx not in seen:
                    selected.append(idx)
                    seen.add(idx)
        else:
            idx = int(part)
            if 1 <= idx <= max_index and idx not in seen:
                selected.append(idx)
                seen.add(idx)
    return selected


def truncate(text: str, limit: int = 100) -> str:
    single = " ".join((text or "").split())
    return single if len(single) <= limit else single[: limit - 3] + "..."


def main() -> int:
    parser = argparse.ArgumentParser(
        description="👎 alan soruları eval/dataset.json test setine aktarır."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="SQLite veritabanı yolu (varsayılan: feedback/feedback.db)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Hedef test seti JSON yolu (varsayılan: eval/dataset.json)",
    )
    parser.add_argument(
        "--select",
        type=str,
        default=None,
        help="Etkileşimsiz seçim (örn. '1,3', '1-2', 'all')",
    )
    args = parser.parse_args()

    if not args.db.exists():
        print(f"Geri bildirim veritabanı bulunamadı: {args.db}")
        return 0

    records = fetch_all_feedback(args.db)
    down_records = [r for r in records if r["rating"] == "down"]
    if not down_records:
        print("👎 (olumsuz) geri bildirim alan kayıt bulunamadı.")
        return 0

    if not args.dataset.exists():
        print(f"Hata: Test seti bulunamadı: {args.dataset}", file=sys.stderr)
        return 1

    with args.dataset.open("r", encoding="utf-8") as f:
        dataset: List[Dict[str, Any]] = json.load(f)

    existing_questions = {
        " ".join(str(item.get("question", "")).split()).lower() for item in dataset
    }

    print("=" * 72)
    print(f"👎 ALAN GERİ BİLDİRİM KAYITLARI ({len(down_records)} kayıt)")
    print("=" * 72)
    for idx, rec in enumerate(down_records, 1):
        norm_q = " ".join(rec["question"].split()).lower()
        dup_tag = " [dataset.json'da zaten var]" if norm_q in existing_questions else ""
        print(f"[{idx}] (DB #{rec['id']} | {rec['timestamp']} | model: {rec['model_name']}){dup_tag}")
        print(f"    Soru  : {rec['question']}")
        print(f"    Cevap : {truncate(rec['answer'], 110)}")
        if rec["comment"]:
            print(f"    Yorum : {rec['comment']}")
        print()

    if args.select is not None:
        raw_choice = args.select
    else:
        raw_choice = input(
            "eval/dataset.json dosyasına eklenecek kayıt numaralarını girin "
            "(örn. 1,3 veya 1-2 veya hepsi | iptal için Enter): "
        )

    try:
        chosen_indices = parse_selection(raw_choice, len(down_records))
    except ValueError:
        print("Geçersiz seçim formatı. İşlem iptal edildi.", file=sys.stderr)
        return 1

    if not chosen_indices:
        print("Hiçbir kayıt seçilmedi. Değişiklik yapılmadı.")
        return 0

    next_num = next_question_number(dataset)
    added_records: List[Dict[str, Any]] = []
    skipped_duplicates: List[str] = []

    for idx in chosen_indices:
        rec = down_records[idx - 1]
        norm_q = " ".join(rec["question"].split()).lower()
        if norm_q in existing_questions:
            skipped_duplicates.append(rec["question"])
            continue

        new_entry = {
            "id": f"Q{next_num:02d}",
            "category": "from_feedback",
            "question": rec["question"].strip(),
            "reference_answer": "",
            "source_documents": [],
            "source_chunk": "",
            "source_chunks": [],
        }
        dataset.append(new_entry)
        existing_questions.add(norm_q)
        added_records.append(new_entry)
        next_num += 1

    if added_records:
        with args.dataset.open("w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"\n{len(added_records)} yeni kayıt '{args.dataset}' dosyasına eklendi:")
        for entry in added_records:
            print(f"  - {entry['id']} ({entry['category']}): {entry['question']}")
        print("\nNot: Eklenen kayıtların 'reference_answer' alanını elle doldurmayı unutmayın.")
    else:
        print("\nYeni kayıt eklenmedi.")

    if skipped_duplicates:
        print(f"\nZaten test setinde olduğu için atlanan {len(skipped_duplicates)} soru:")
        for q in skipped_duplicates:
            print(f"  - {q}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
