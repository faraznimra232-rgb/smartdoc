"""Field-level F1 + time/doc for every setup in the ablation table.

Usage:
    python eval/evaluate.py --images data/raw --labels data/labels --extractor llm
    python eval/evaluate.py --limit 20            # quick run
Labels: data/labels/<image_stem>.json  ->  {"doc_type": "receipt|bill|cnic", "vendor": ..., "date": ..., "total": ..., "items": [...], "extra": {...}}
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from rapidfuzz import fuzz  # noqa: E402

from src.pipeline import SmartDocPipeline  # noqa: E402

CORE = ("vendor", "date", "total")
NAME_FIELDS = {"vendor", "customer_name", "name", "father_name", "patient_name"}
NUM_FIELDS = {"total", "units", "total_billed", "total_allowed", "total_patient_resp"}
SETUPS = {
    "Tesseract + LLM": dict(engine="tesseract", use_preprocess=False),
    "PaddleOCR + LLM": dict(engine="paddle", use_preprocess=False),
    "PaddleOCR + preprocessing + LLM": dict(engine="paddle", use_preprocess=True),
    # add more rows, e.g. EasyOCR:  "EasyOCR + LLM": dict(engine="easyocr", use_preprocess=False),
}


def _n(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def is_correct(field: str, pred, gt) -> bool:
    if field in NAME_FIELDS:
        return fuzz.ratio(_n(pred), _n(gt)) >= 85
    if field in NUM_FIELDS:
        try:
            return abs(float(pred) - float(gt)) <= 0.01
        except (TypeError, ValueError):
            return False
    return _n(pred) == _n(gt)  # dates, reference numbers, CNIC number, gender ...


def find_image(images_dir: Path, stem: str):
    for ext in (".png", ".jpg", ".jpeg", ".pdf"):
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def f1(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def items_counts(pred_items, gt_items):
    """Greedy match: an item is correct if name is fuzzy-equal (>=80) and unit price equal."""
    used, tp = set(), 0
    for g in gt_items:
        for j, p in enumerate(pred_items):
            if j in used or g.get("price") is None or p.get("price") is None:
                continue
            if fuzz.ratio(_n(p.get("name")), _n(g.get("name"))) >= 80 and abs(p["price"] - g["price"]) <= 0.01:
                used.add(j)
                tp += 1
                break
    return tp, len(pred_items), len(gt_items)


def evaluate_setup(cfg: dict, extractor: str, docs: list):
    pipe = SmartDocPipeline(extractor=extractor, **cfg)
    stats: dict = {}
    it = [0, 0, 0]
    type_ok = 0
    errors, times = [], []
    for img_path, gt in docs:
        res = pipe.run(str(img_path))
        times.append(res.timings["total_s"])
        type_ok += res.fields.get("doc_type", "receipt") == gt.get("doc_type", "receipt")
        pairs = [(f, res.fields.get(f), gt.get(f)) for f in CORE]
        pairs += [(f, res.fields.get("extra", {}).get(f), v) for f, v in gt.get("extra", {}).items()]
        for f, pred, truth in pairs:
            st = stats.setdefault(f, {"tp": 0, "pred": 0, "gt": 0})
            if pred is not None:
                st["pred"] += 1
            if truth is not None:
                st["gt"] += 1
            if pred is not None and truth is not None and is_correct(f, pred, truth):
                st["tp"] += 1
            elif truth is not None:
                errors.append({"doc": img_path.name, "field": f, "pred": pred, "gt": truth})
        if gt.get("items"):
            for k, v in enumerate(items_counts(res.fields.get("items", []), gt["items"])):
                it[k] += v
    per_field = {f: f1(s["tp"], s["pred"], s["gt"]) for f, s in stats.items()}
    micro = f1(sum(s["tp"] for s in stats.values()), sum(s["pred"] for s in stats.values()),
               sum(s["gt"] for s in stats.values()))
    return {
        "micro": micro, "per_field": per_field, "items_f1": f1(*it), "type_acc": type_ok / max(len(docs), 1),
        "time": sum(times) / max(len(times), 1),
    }, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw")
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--extractor", default="llm", choices=["llm", "regex", "hybrid"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    docs = []
    for lp in sorted(Path(args.labels).glob("*.json")):
        img = find_image(Path(args.images), lp.stem)
        if img:
            docs.append((img, json.loads(lp.read_text())))
    if args.limit:
        docs = docs[: args.limit]
    if not docs:
        sys.exit("No (image, label) pairs found. Check --images and --labels.")
    print(f"Evaluating {len(docs)} documents\n")

    rows, all_errors = [], {}
    for name, cfg in SETUPS.items():
        print(f"-> {name}")
        try:
            m, errs = evaluate_setup(cfg, args.extractor, docs)
        except Exception as e:  # e.g. Tesseract not installed -> skip this row, keep going
            print(f"   skipped ({type(e).__name__}: {str(e)[:120]})")
            continue
        rows.append((name, m))
        all_errors[name] = errs

    lines = ["| Setup | Field F1 | Items F1 | Doc-type acc | Time/doc (s) |", "|---|---|---|---|---|"]
    for name, m in rows:
        lines.append(f"| {name} | {m['micro']:.3f} | {m['items_f1']:.3f} | {m['type_acc']:.3f} | {m['time']:.2f} |")
    fields = sorted({f for _, m in rows for f in m["per_field"]})
    lines += ["", "Per-field F1:", "", "| Setup | " + " | ".join(fields) + " |", "|---|" + "---|" * len(fields)]
    for name, m in rows:
        lines.append(f"| {name} | " + " | ".join(f"{m['per_field'].get(f, float('nan')):.2f}" for f in fields) + " |")
    table = "\n".join(lines)
    print("\n" + table)

    out = Path("eval")
    (out / "results.md").write_text(table + "\n")
    (out / "errors.json").write_text(json.dumps(all_errors, indent=2, default=str))
    print("\nSaved eval/results.md and eval/errors.json (use errors.json for your error analysis).")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"Done in {time.time() - t:.0f}s")
