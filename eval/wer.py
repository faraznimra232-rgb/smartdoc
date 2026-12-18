"""Word error rate per OCR engine, to pick the best engine (Step 4).

Ground truth: data/labels/<stem>.txt  (the full text of the receipt, one line per text line).
SROIE already ships line-level text files you can reuse; for synthetic docs the generator
writes the .txt for you.

Usage:  python eval/wer.py --images data/raw --labels data/labels --limit 30
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import jiwer  # noqa: E402

from src.ocr import rebuild_lines, run_ocr  # noqa: E402
from src.preprocess import load_images, preprocess  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--engines", nargs="+", default=["tesseract", "paddle"])
    ap.add_argument("--preprocess", action="store_true")
    args = ap.parse_args()

    pairs = []
    for txt in sorted(Path(args.labels).glob("*.txt"))[: args.limit]:
        for ext in (".png", ".jpg", ".jpeg"):
            img = Path(args.images) / f"{txt.stem}{ext}"
            if img.exists():
                pairs.append((img, txt.read_text()))
                break
    if not pairs:
        sys.exit("No (image, .txt) pairs found.")

    tf = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip()])
    print("| Engine | WER | sec/doc |\n|---|---|---|")
    for engine in args.engines:
        refs, hyps, t0 = [], [], time.perf_counter()
        try:
            for img_path, ref in pairs:
                img = load_images(str(img_path))[0]
                if args.preprocess:
                    img = preprocess(img)
                hyps.append(rebuild_lines(run_ocr(img, engine)))
                refs.append(ref)
        except Exception as e:  # engine not installed -> skip row
            print(f"| {engine} | skipped ({type(e).__name__}) | - |")
            continue
        wer = jiwer.wer([tf(r) for r in refs], [tf(h) for h in hyps])
        print(f"| {engine} | {wer:.3f} | {(time.perf_counter() - t0) / len(pairs):.2f} |")


if __name__ == "__main__":
    main()
