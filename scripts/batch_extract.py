"""Process a whole folder of documents and write ONE Excel file (one sheet, one row per document).

Usage:
    python scripts/batch_extract.py --input path/to/folder --out results.xlsx
    python scripts/batch_extract.py --input data/raw --engine paddle --extractor regex --out results.xlsx
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.batch import build_tables, list_documents, run_batch, run_batch_parallel, to_excel_bytes  # noqa: E402
from src.pipeline import SmartDocPipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="folder with images / PDFs")
    ap.add_argument("--out", default="results.xlsx")
    ap.add_argument("--engine", default="paddle", choices=["paddle", "tesseract", "easyocr"])
    ap.add_argument("--extractor", default="regex", choices=["regex", "hybrid", "llm"])
    ap.add_argument("--no-preprocess", action="store_true")
    ap.add_argument("--doc-type", default="auto", choices=["auto", "receipt", "bill", "cnic"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="read this many documents at the same time (try 2 or 3)")
    ap.add_argument("--width", type=int, default=1100, help="image width for OCR: 800 fast, 1100 balanced, 1600 accurate")
    ap.add_argument("--extra-sheets", action="store_true", help="also add an Items sheet and a Needs review sheet")
    a = ap.parse_args()

    jobs = list_documents(a.input)
    if a.limit:
        jobs = jobs[: a.limit]
    if not jobs:
        sys.exit(f"No images/PDFs found in {a.input}")
    cfg = dict(engine=a.engine, extractor=a.extractor, use_preprocess=not a.no_preprocess, doc_type=a.doc_type,
               target_width=a.width)
    t0 = time.time()
    if a.workers > 1:
        print(f"Using {a.workers} workers (each loads its own OCR models first, so the start is slow)...")
        records = run_batch_parallel(jobs, cfg, a.workers,
                                     on_record=lambda rec, k, n: print(f"[{k}/{n}] {rec['file']}  ({time.time() - t0:.0f}s)"))
    else:
        pipe = SmartDocPipeline(**cfg)
        records = run_batch(jobs, pipe, progress=lambda i, n, name: print(f"[{i + 1}/{n}] {name}") if i < n else None)
    tables = build_tables(records)
    Path(a.out).write_bytes(to_excel_bytes(tables, sheets=tuple(tables) if a.extra_sheets else None))
    bad = sum(r["result"] is None for r in records)
    print(f"\nDone: {len(records)} files in {time.time() - t0:.0f}s ({bad} failed). Saved {a.out}")
    df = tables["Documents"]
    dups = int((df["Duplicate"] == "DUPLICATE").sum()) if "Duplicate" in df else 0
    print(f"Rows in the Documents sheet: {len(df)} | duplicates: {dups} | needs review: {int((df['Status'] == 'Review').sum())}")


if __name__ == "__main__":
    main()
