"""Convert SROIE (task 2 key information) into our label format.

Expected input layout (adjust if your download differs):
    <src>/img/*.jpg
    <src>/entities/*.txt     (JSON per receipt: company, date, address, total)

Usage:  python scripts/prepare_sroie.py --src SROIE2019/train --out data --limit 100
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.extract import normalize_date  # noqa: E402
from src.schema import to_number  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--limit", type=int, default=100)
    a = ap.parse_args()

    src, raw, labels = Path(a.src), Path(a.out) / "raw", Path(a.out) / "labels"
    raw.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)

    n = 0
    for ent in sorted((src / "entities").glob("*.txt")):
        img = src / "img" / f"{ent.stem}.jpg"
        if not img.exists():
            continue
        try:
            e = json.loads(ent.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            continue
        label = {
            "vendor": e.get("company") or None,
            "date": normalize_date(e.get("date", "")) if e.get("date") else None,
            "total": to_number(e.get("total")),
            "currency": "MYR",
        }
        stem = f"sroie_{ent.stem}"
        shutil.copy(img, raw / f"{stem}.jpg")
        (labels / f"{stem}.json").write_text(json.dumps(label, indent=2))
        n += 1
        if n >= a.limit:
            break
    print(f"Prepared {n} SROIE receipts")


if __name__ == "__main__":
    main()
