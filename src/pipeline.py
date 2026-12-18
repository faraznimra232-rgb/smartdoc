"""End-to-end pipeline: file -> preprocess -> OCR -> extract -> validate."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .doctype import detect_doc_type
from .extract import extract
from .ocr import rebuild_lines, run_ocr
from .preprocess import load_images, preprocess
from .validate import validate


@dataclass
class PipelineResult:
    fields: dict
    validation: dict
    boxes: list
    text: str
    timings: dict
    error: Optional[str] = None
    image: Any = field(default=None, repr=False)  # processed first page (for the UI)

    def to_dict(self) -> dict:
        return {
            "fields": self.fields,
            "validation": self.validation,
            "boxes": self.boxes,
            "text": self.text,
            "timings": self.timings,
            "error": self.error,
        }


class SmartDocPipeline:
    def __init__(
        self,
        engine: str = "paddle",
        use_preprocess: bool = True,
        extractor: str = "hybrid",  # 'llm' | 'regex' | 'hybrid'
        conf_threshold: float = 0.75,
        target_width: int = 1100,  # image width fed to OCR: smaller = faster (800 fast, 1100 balanced, 1600 accurate)
        doc_type: str = "auto",  # 'auto' | 'receipt' | 'bill' | 'cnic'
    ):
        self.engine = engine
        self.use_preprocess = use_preprocess
        self.extractor = extractor
        self.conf_threshold = conf_threshold
        self.doc_type = doc_type
        self.target_width = target_width

    def run(self, path: str) -> PipelineResult:
        t0 = time.perf_counter()
        pages = load_images(path)

        texts, first_boxes, first_img = [], [], None
        t_pre = t_ocr = 0.0
        for i, page in enumerate(pages):
            t = time.perf_counter()
            img = preprocess(page, target_width=self.target_width) if self.use_preprocess else page
            t_pre += time.perf_counter() - t

            t = time.perf_counter()
            boxes = run_ocr(img, self.engine)
            t_ocr += time.perf_counter() - t

            texts.append(rebuild_lines(boxes))
            if i == 0:
                first_boxes, first_img = boxes, img  # UI shows page 1 only

        text = "\n--- page break ---\n".join(texts)

        t = time.perf_counter()
        dtype = detect_doc_type(text) if self.doc_type == "auto" else self.doc_type
        receipt, err = extract(text, self.extractor, dtype)
        t_ext = time.perf_counter() - t

        validation = validate(receipt, first_boxes, self.conf_threshold)
        return PipelineResult(
            fields=receipt.model_dump(),
            validation=validation,
            boxes=first_boxes,
            text=text,
            timings={
                "preprocess_s": round(t_pre, 3),
                "ocr_s": round(t_ocr, 3),
                "extract_s": round(t_ext, 3),
                "total_s": round(time.perf_counter() - t0, 3),
            },
            error=err,
            image=first_img,
        )
