# SmartDoc: Document OCR + Data Extractor

Upload a receipt, utility bill or ID-card specimen (image or PDF) and get validated JSON back: vendor, date, total, currency, line items, and type-specific fields.
Pipeline: **OpenCV preprocessing → OCR (PaddleOCR / EasyOCR / Tesseract) → LLM + regex extraction → validation and confidence → human review UI**.

> Screenshots: add `docs/screenshot_ui.png` here after Step 7.

## Project layout

```
smartdoc/
  data/ (raw, processed, labels)
  src/        schema.py preprocess.py ocr.py extract.py doctype.py documents.py validate.py pipeline.py
  api/main.py                 FastAPI: POST /extract
  app/streamlit_app.py        upload | boxes | editable JSON
  eval/       evaluate.py (field F1 + time/doc)   wer.py (OCR word error rate)
  scripts/    make_synthetic.py   prepare_sroie.py
  Dockerfile  requirements.txt
```

## Supported documents

| Type | Fields | How |
|---|---|---|
| `receipt` | vendor, date, total, currency, **line items** | regex (items parsed without an LLM, with arithmetic repair of OCR slips) or LLM / hybrid |
| `bill` (electricity, gas, water) | vendor, issue date, amount payable, customer name, reference no, billing month, units, due date | rule-based |
| `cnic` (**fake SPECIMEN samples only**) | name, father name, gender, CNIC number, date of birth / issue / expiry | rule-based + cross-check (last CNIC digit odd = male, even = female) |

The document type is detected automatically from the OCR text (`doc_type="auto"`), or you can force it.
Every field gets a confidence score; low scores are flagged **needs review** in the UI.

## Medical billing documents (EOB and superbill)

SmartDoc also reads **EOBs** (Explanation of Benefits) and **superbills**: header fields (payer/provider, patient, claim, member ID, NPI, diagnosis codes) plus **one row per service line** (CPT, modifier, units, charge / billed / allowed / paid / patient responsibility).

- The batch Excel gets a second sheet, **Service lines**, with the document header repeated on every line.
- Checks: NPI Luhn, CPT and ICD-10 format, EOB arithmetic (allowed = paid + patient responsibility), totals vs line sums. Doubtful lines are flagged, never silently dropped.
- Duplicates: EOB = claim no + check no; superbill = patient + date of service + NPI.
- Generate samples: `python scripts/make_synthetic.py --eobs 10 --superbills 10`.

**Privacy:** use synthetic or de-identified documents only. This is a portfolio demo, not HIPAA-certified. Real payers use many layouts, so expect to adapt the extractors. Medical docs are rule-based (no LLM).

## Batch mode: 100 documents -> one Excel file

In the UI choose **Batch -> Excel**, select all files at once, press *Process*. You get ONE table: one row per document,
every detail in its own column (vendor, date, total, items, customer, reference no, CNIC number ...), a Status
(OK / Review / Error) and a **Duplicate** flag that tells you which earlier file it repeats and why
(same file, same bill reference no + month, same vendor + date + total, same CNIC number). Cells are editable before download.

While it runs you see a live progress bar with an estimated time left and a table that fills as each document finishes.
If you press **Stop**, the documents finished so far are kept. Use the sidebar **Speed** setting (Fast / Balanced / Accurate) to trade
speed against accuracy. Open `http://localhost:8501/?mode=batch` to start directly in batch mode.

Or from the command line, for a whole folder:

```bash
pip install openpyxl
python scripts/batch_extract.py --input path/to/folder --out results.xlsx --engine paddle --extractor regex
```

## Setup (Day 1)

```bash
git clone <your-repo-url> && cd smartdoc
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

System tools:
- **Poppler** (needed by pdf2image): Ubuntu `sudo apt install poppler-utils`, macOS `brew install poppler`, Windows: download poppler and add its `bin/` to PATH.
- **Tesseract** (for the baseline): Ubuntu `sudo apt install tesseract-ocr`, macOS `brew install tesseract`, Windows: UB-Mannheim installer, add to PATH.
- **LLM**: either local Ollama (`ollama pull llama3`, then it serves on `localhost:11434`) or any OpenAI-compatible API:

```bash
# Option A: Ollama (default, free)
export LLM_PROVIDER=ollama LLM_MODEL=llama3

# Option B: API model (better accuracy; also needed for deployment on Hugging Face)
export LLM_PROVIDER=openai LLM_BASE_URL=https://api.openai.com/v1 LLM_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
```

## Data (Days 2-3)

```bash
# 1. Synthetic Pakistani receipts + utility bills + FAKE CNIC specimens (fake names/numbers). Creates images + JSON labels + full-text labels
python scripts/make_synthetic.py --n 80 --bills 15 --cnics 10 --out data

# 2. SROIE (public receipts). Download it from the official ICDAR 2019 SROIE page / Kaggle mirrors,
#    then convert part of it to our label format:
python scripts/prepare_sroie.py --src path/to/SROIE2019/train --out data --limit 100

# 3. CORD: available on Hugging Face (naver-clova-ix/cord-v2). It has items and totals but no vendor/date,
#    so use it mainly for OCR + totals benchmarking.
```

Hand-label 30-50 real-looking samples in `data/labels/<image_stem>.json`, see `data/labels/example.json`.
**Never commit real CNICs or personal documents.**

## Run it

```bash
# quick CLI test of one file
python -c "from src.pipeline import SmartDocPipeline as P; import json; r=P(extractor='regex').run('data/raw/synth_0001.png'); print(json.dumps(r.to_dict()['fields'], indent=2))"

# API
uvicorn api.main:app --reload --port 8000
curl -F "file=@data/raw/synth_0001.png" "http://localhost:8000/extract?engine=paddle&preprocess=true&extractor=hybrid"

# UI
streamlit run app/streamlit_app.py
```

## Evaluation (Days 16-18)

```bash
python eval/wer.py --images data/raw --labels data/labels --limit 30      # pick the best OCR engine
python eval/evaluate.py --extractor llm                                   # ablation table -> eval/results.md
```

Fill the table below with your numbers and add an error analysis from `eval/errors.json`
(which fields fail and why: blurry totals, date formats, vendor logos, etc.).

`python eval/evaluate.py` writes the full table (field F1, items F1, document-type accuracy, time/doc, per-field F1) to `eval/results.md`. Paste yours here:

| Setup | Field F1 | Items F1 | Doc-type acc | Time/doc |
|---|---|---|---|---|
| Tesseract + regex | | | | |
| PaddleOCR + regex | | | | |
| PaddleOCR + preprocessing + regex | | | | |
| PaddleOCR + preprocessing + hybrid (LLM) | | | | |

## How confidence works

`field confidence = mean OCR confidence of the boxes containing the value × rule checks`
(date must be a real date, total must be a positive number, total ≈ sum of line items).
Fields under the threshold (default 0.75) are marked **needs review** in the UI.

## Docker and Hugging Face Spaces (Days 19-21)

```bash
docker build -t smartdoc .
docker run -p 7860:7860 -e LLM_PROVIDER=openai -e LLM_API_KEY=sk-... smartdoc
```

On Hugging Face: create a new Space with the **Docker** SDK and push this repo. Put this block at the very top of the
Space's `README.md` (not needed on GitHub):

```
---
title: SmartDoc
sdk: docker
app_port: 7860
---
```

Add `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` as Space **Secrets** (Ollama is not available there).
Free CPU Spaces are slow: PaddleOCR takes a few seconds per page, and the first request downloads the models.

## Roadmap checklist

- [ ] Day 1: repo, venv, structure
- [ ] Days 2-3: SROIE/CORD + synthetic data + hand labels
- [ ] Days 4-5: preprocessing (+ flag for ablation)
- [ ] Days 6-7: OCR comparison + WER
- [ ] Days 8-11: LLM extraction, regex rules, (optional) LayoutLMv3/Donut
- [ ] Day 12: validation and confidence
- [ ] Days 13-15: FastAPI + Streamlit
- [ ] Days 16-18: evaluation table + error analysis
- [ ] Days 19-21: Docker, screenshots, demo video, deployment
- [x] Utility bills and CNIC specimens (synthetic only)
- [ ] Later: Urdu OCR support
