"""Find the fastest PaddleOCR setting for YOUR computer, using one of your own photos.

Usage:  python scripts/benchmark.py "C:\\path\\to\\one_receipt.jpg"
Prints seconds per document for several settings. Then use the best one, e.g.
    $env:SMARTDOC_MKLDNN="1"; $env:SMARTDOC_CPU_THREADS="4"; streamlit run app/streamlit_app.py
"""
import os
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import ocr  # noqa: E402
from src.preprocess import load_images, preprocess  # noqa: E402


def bench(label, img, width, mkldnn, threads, engine):
    os.environ["SMARTDOC_MKLDNN"] = "1" if mkldnn else "0"
    if threads:
        os.environ["SMARTDOC_CPU_THREADS"] = str(threads)
    else:
        os.environ.pop("SMARTDOC_CPU_THREADS", None)
    ocr._ENGINES.pop("paddle", None)  # rebuild the engine with the new settings
    try:
        pre = preprocess(img, target_width=width)
        t = time.perf_counter(); ocr.run_ocr(pre, engine); first = time.perf_counter() - t  # includes model loading
        t = time.perf_counter(); boxes = ocr.run_ocr(pre, engine); second = time.perf_counter() - t
        print(f"{label:<38} {second:6.1f} s/doc   (first call {first:5.1f} s, {len(boxes)} text boxes)", flush=True)
        return second
    except Exception as e:
        print(f"{label:<38} FAILED: {type(e).__name__}: {str(e)[:90]}", flush=True)
        return None


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    img = load_images(sys.argv[1])[0]
    engine = sys.argv[2] if len(sys.argv) > 2 else "paddle"
    cpus = os.cpu_count() or 4
    print(f"Image {img.shape[1]}x{img.shape[0]}, {cpus} CPU threads, engine={engine}\n")
    runs = [
        ("Balanced 1100px (default)", 1100, False, None),
        ("Fast 800px", 800, False, None),
        ("Accurate 1600px", 1600, False, None),
        (f"1100px + {max(2, cpus // 2)} threads", 1100, False, max(2, cpus // 2)),
        ("1100px + MKL-DNN", 1100, True, None),
        (f"1100px + MKL-DNN + {max(2, cpus // 2)} threads", 1100, True, max(2, cpus // 2)),
    ]
    if engine != "paddle":
        runs = runs[:3]
    results = [(bench(l, img, w, m, t, engine), l) for l, w, m, t in runs]
    ok = [(s, l) for s, l in results if s is not None]
    if ok:
        best = min(ok)
        print(f"\nFastest: {best[1]} ({best[0]:.1f} s/doc)")


if __name__ == "__main__":
    main()
