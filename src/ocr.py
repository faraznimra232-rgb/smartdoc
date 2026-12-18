"""OCR engines (PaddleOCR, EasyOCR, Tesseract) with a common output format.

Every engine returns a list of boxes:
    {"text": str, "conf": float 0-1, "bbox": [x1, y1, x2, y2]}
"""
from __future__ import annotations
import os

import statistics
from typing import Any

import numpy as np

_ENGINES: dict[str, Any] = {}


def _box(text, conf, pts) -> dict:
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return {
        "text": str(text).strip(),
        "conf": float(conf),
        "bbox": [min(xs), min(ys), max(xs), max(ys)],
    }


# ---------------------------------------------------------------- PaddleOCR
def _get_paddle():
    if "paddle" not in _ENGINES:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        # CPU speed knobs (defaults keep the old behaviour). Try:  $env:SMARTDOC_MKLDNN="1"  /  $env:SMARTDOC_CPU_THREADS="4"
        mkldnn = os.getenv("SMARTDOC_MKLDNN", "0") == "1"
        threads = os.getenv("SMARTDOC_CPU_THREADS")
        fast = dict(text_det_limit_type="max", text_det_limit_side_len=1280)
        if threads:
            fast["cpu_threads"] = int(threads)
        kw = dict(
            lang="en",
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=mkldnn,
        )
        try:  # PaddleOCR 3.x, with the detector's long side capped (speed)
            _ENGINES["paddle"] = PaddleOCR(**kw, **fast)
        except Exception:
            try:  # PaddleOCR 3.x without the speed args
                _ENGINES["paddle"] = PaddleOCR(**kw)
            except (TypeError, ValueError):  # PaddleOCR 2.x
                _ENGINES["paddle"] = PaddleOCR(use_angle_cls=True, lang="en")
    return _ENGINES["paddle"]


def ocr_paddle(img: np.ndarray) -> list[dict]:
    engine = _get_paddle()
    if hasattr(engine, "predict"):
        res = engine.predict(img)  # PaddleOCR 3.x
    else:
        res = engine.ocr(img, cls=True)  # PaddleOCR 2.x
    if not res or res[0] is None:
        return []
    first = res[0]
    boxes: list[dict] = []
    if isinstance(first, dict):  # 3.x result format
        texts = first.get("rec_texts", [])
        scores = first.get("rec_scores", [])
        polys = first.get("rec_polys")
        if polys is None:
            polys = first.get("dt_polys", [])
        for t, s, p in zip(texts, scores, polys):
            boxes.append(_box(t, s, p))
    else:  # 2.x format: [[poly, (text, conf)], ...]
        for line in first:
            poly, (text, conf) = line
            boxes.append(_box(text, conf, poly))
    return [b for b in boxes if b["text"]]


# ------------------------------------------------------------------ EasyOCR
def ocr_easyocr(img: np.ndarray) -> list[dict]:
    if "easyocr" not in _ENGINES:
        import easyocr

        _ENGINES["easyocr"] = easyocr.Reader(["en"], gpu=False)
    res = _ENGINES["easyocr"].readtext(img)
    return [b for b in (_box(t, c, p) for p, t, c in res) if b["text"]]


# ---------------------------------------------------------------- Tesseract
def ocr_tesseract(img: np.ndarray) -> list[dict]:
    import shutil

    import pytesseract

    if not shutil.which("tesseract"):  # Windows default install location
        win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(win):
            pytesseract.pytesseract.tesseract_cmd = win

    d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config="--psm 6")
    boxes = []
    for i, text in enumerate(d["text"]):
        try:
            conf = float(d["conf"][i])
        except ValueError:
            continue
        if conf < 0 or not text.strip():
            continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        boxes.append(_box(text, conf / 100.0, [(x, y), (x + w, y + h)]))
    return boxes


ENGINES = {"paddle": ocr_paddle, "easyocr": ocr_easyocr, "tesseract": ocr_tesseract}


def run_ocr(img: np.ndarray, engine: str = "paddle") -> list[dict]:
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine '{engine}'. Choose from {list(ENGINES)}")
    return ENGINES[engine](img)


# -------------------------------------------------------------- line rebuild
def rebuild_lines(boxes: list[dict]) -> str:
    """Sort boxes top-to-bottom, left-to-right and join into readable lines."""
    if not boxes:
        return ""
    heights = [b["bbox"][3] - b["bbox"][1] for b in boxes]
    med_h = statistics.median(heights) or 1.0

    def cy(b):
        return (b["bbox"][1] + b["bbox"][3]) / 2

    ordered = sorted(boxes, key=cy)
    lines: list[list[dict]] = [[ordered[0]]]
    for b in ordered[1:]:
        mean_y = sum(cy(x) for x in lines[-1]) / len(lines[-1])
        if abs(cy(b) - mean_y) < 0.6 * med_h:
            lines[-1].append(b)
        else:
            lines.append([b])
    return "\n".join(
        " ".join(b["text"] for b in sorted(line, key=lambda b: b["bbox"][0])) for line in lines
    )
