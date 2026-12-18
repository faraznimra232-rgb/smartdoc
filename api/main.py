"""FastAPI service.  Run:  uvicorn api.main:app --reload --port 8000

Test:  curl -F "file=@data/raw/synth_0001.png" "http://localhost:8000/extract?engine=paddle"
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402

from src.pipeline import SmartDocPipeline  # noqa: E402

app = FastAPI(title="SmartDoc OCR + Extractor", version="0.1.0")
_PIPES: dict[tuple, SmartDocPipeline] = {}


def get_pipe(engine: str, use_preprocess: bool, extractor: str) -> SmartDocPipeline:
    key = (engine, use_preprocess, extractor)
    if key not in _PIPES:
        _PIPES[key] = SmartDocPipeline(engine=engine, use_preprocess=use_preprocess, extractor=extractor)
    return _PIPES[key]


@app.get("/health")
def health():
    return {"status": "ok"}


# Plain `def` (not async): FastAPI runs it in a thread pool, so heavy OCR won't block the server.
@app.post("/extract")
def extract_endpoint(
    file: UploadFile = File(...),
    engine: str = "paddle",
    preprocess: bool = True,
    extractor: str = "hybrid",
):
    if engine not in ("paddle", "easyocr", "tesseract"):
        raise HTTPException(400, "engine must be paddle, easyocr or tesseract")
    if extractor not in ("llm", "regex", "hybrid"):
        raise HTTPException(400, "extractor must be llm, regex or hybrid")

    suffix = Path(file.filename or "upload.png").suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.file.read())
        path = tmp.name
    try:
        result = get_pipe(engine, preprocess, extractor).run(path)
    except Exception as e:
        raise HTTPException(422, f"Could not process document: {e}")
    finally:
        os.remove(path)
    return result.to_dict()
