"""OpenCV preprocessing. Every step is a flag so you can run the ablation study."""
from __future__ import annotations

import cv2
import numpy as np


def _pdf_to_images(path: str, dpi: int = 200) -> list[np.ndarray]:
    """pypdfium2 needs no system install; pdf2image (needs Poppler) is the fallback."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        from pdf2image import convert_from_path

        pages = convert_from_path(path, dpi=dpi)
        return [cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR) for p in pages]

    pdf = pdfium.PdfDocument(path)
    try:
        out = []
        for i in range(len(pdf)):
            pil = pdf[i].render(scale=dpi / 72).to_pil().convert("RGB")
            out.append(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))
        return out
    finally:
        pdf.close()


def load_images(path: str, dpi: int = 200) -> list[np.ndarray]:
    """Load an image or every page of a PDF as BGR numpy arrays."""
    if path.lower().endswith(".pdf"):
        return _pdf_to_images(path, dpi)
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return [img]


def resize_to_width(img: np.ndarray, target_width: int = 1600) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_width / w
    if h * scale > 6000:  # very tall receipts: don't explode memory
        scale = 6000 / h
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def estimate_skew(gray: np.ndarray, max_angle: float = 10.0, step: float = 0.5) -> float:
    """Projection-profile method: the angle that makes text rows sharpest wins."""
    h, w = gray.shape[:2]
    small = cv2.resize(gray, None, fx=600 / w, fy=600 / w, interpolation=cv2.INTER_AREA)
    bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    sh, sw = bw.shape
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + step, step):
        m = cv2.getRotationMatrix2D((sw / 2, sh / 2), float(angle), 1.0)
        rot = cv2.warpAffine(bw, m, (sw, sh), flags=cv2.INTER_NEAREST)
        score = float(np.var(rot.sum(axis=1)))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess(
    img: np.ndarray,
    *,
    resize: bool = True,
    denoise: bool = True,
    clahe: bool = True,
    deskew: bool = True,
    adaptive: bool = False,
    target_width: int = 1600,
) -> np.ndarray:
    """Returns a 3-channel BGR image (OCR engines expect 3 channels)."""
    out = resize_to_width(img, target_width) if resize else img
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    if clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if deskew:
        angle = estimate_skew(gray)
        if abs(angle) >= 0.3:
            gray = rotate(gray, angle)
    if adaptive:  # often hurts PaddleOCR; keep it as an ablation option
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)