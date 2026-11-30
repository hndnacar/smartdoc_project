"""
Kullanıcı geri bildirim raporu (feedback/feedback.db).

Gösterilenler:
  1. Memnuniyet oranı (👍 / toplam) ve genel dağılım
  2. En çok 👎 alan sorular (sıralı)
  3. Kullanıcı yorumları

Kullanım:
  python feedback/report.py
  python feedback/report.py --top 10
  python feedback/report.py --db feedback/feedback.db
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from feedback.db import DEFAULT_DB_PATH, fetch_all_feedback  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def generate_report(records: List[Dict[str, Any]], top_n: int = 10) -> str:
    total = len(records)
    if total == 0:
        return "Henüz kaydedilmiş kullanıcı geri bildirimi bulunmuyor."

    up_count = sum(1 for r in records if r["rating"] == "up")
    down_count = sum(1 for r in records if r["rating"] == "down")
    satisfaction = up_count / total

    lines: List[str] = []
    lines.append("=" * 68)
    lines.append("KULLANICI GERİ BİLDİRİMİ RAPORU")
    lines.append("=" * 68)
    lines.append(f"Toplam geri bildirim : {total}")
    lines.append(f"Olumlu (👍)          : {up_count}")
    lines.append(f"Olumsuz (👎)         : {down_count}")
    lines.append(f"Memnuniyet oranı     : {up_count}/{total} (%{satisfaction * 100:.2f} | {satisfaction:.4f})")

    # En çok 👎 alan sorular (soru metnine göre gruplanmış)
    down_by_question: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"down": 0, "up": 0, "models": set(), "last_ts": "", "comments": []}
    )
    for r in records:
        q = r["question"].strip()
        entry = down_by_question[q]
        if r["rating"] == "down":
            entry["down"] += 1
            if r["comment"]:
                entry["comments"].append(r["comment"])
        else:
            entry["up"] += 1
        entry["models"].add(r["model_name"])
        if r["timestamp"] > entry["last_ts"]:
            entry["last_ts"] = r["timestamp"]

    ranked_down = sorted(
        [(q, info) for q, info in down_by_question.items() if info["down"] > 0],
        key=lambda item: (-item[1]["down"], item[1]["up"], item[0]),
    )

    lines.append("")
    lines.append("-" * 68)
    lines.append(f"EN ÇOK 👎 ALAN SORULAR (İlk {min(top_n, len(ranked_down))} / {len(ranked_down)})")
    lines.append("-" * 68)
    if not ranked_down:
        lines.append("👎 alan soru bulunmuyor.")
    else:
        for idx, (question, info) in enumerate(ranked_down[:top_n], 1):
            models = ", ".join(sorted(info["models"]))
            lines.append(
                f"{idx}. [👎 {info['down']} | 👍 {info['up']} | model: {models} | son: {info['last_ts']}]"
            )
            lines.append(f"   Soru: {question}")
            if info["comments"]:
                for c in info["comments"]:
                    lines.append(f"   Yorum: {c}")

    # Tüm kullanıcı yorumları
    commented = [r for r in records if r["comment"].strip()]
    lines.append("")
    lines.append("-" * 68)
    lines.append(f"KULLANICI YORUMLARI ({len(commented)})")
    lines.append("-" * 68)
    if not commented:
        lines.append("Henüz yorum bırakılmamış.")
    else:
        for r in reversed(commented):
            icon = "👍" if r["rating"] == "up" else "👎"
            lines.append(
                f"#{r['id']} [{icon}] ({r['timestamp']} | {r['model_name']})"
            )
            lines.append(f"   Soru : {r['question']}")
            lines.append(f"   Yorum: {r['comment']}")

    lines.append("=" * 68)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="SmartDoc kullanıcı geri bildirimi özet raporu."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="SQLite veritabanı yolu (varsayılan: feedback/feedback.db)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="En çok 👎 alan kaç sorunun listeleneceği (varsayılan: 10)",
    )
    args = parser.parse_args()

    if not args.db.exists():
        print(f"Geri bildirim veritabanı henüz oluşturulmamış: {args.db}")
        return 0

    records = fetch_all_feedback(args.db)
    print(generate_report(records, top_n=args.top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
