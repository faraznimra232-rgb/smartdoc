import time
from src.preprocess import load_images, preprocess
from src.ocr import run_ocr

img = load_images("data/raw/synth_0001.png")[0]
print("image size:", img.shape)

t = time.time(); pre = preprocess(img, denoise=False); print("preprocess (no denoise):", round(time.time() - t, 1), "s")
t = time.time(); preprocess(img); print("preprocess (with denoise):", round(time.time() - t, 1), "s")

t = time.time(); run_ocr(pre, "paddle"); print("OCR first call (loads models):", round(time.time() - t, 1), "s")
t = time.time(); b = run_ocr(pre, "paddle"); print("OCR second call:", round(time.time() - t, 1), "s,", len(b), "boxes")