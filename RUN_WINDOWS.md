# Run SmartDoc on Windows (PowerShell, from the project folder, venv active)

```powershell
# 1. quick test of one file (regex extractor, no LLM needed)
python try_one.py

# 2. speed test
python time_test.py

# 3. UI
streamlit run app/streamlit_app.py

# 4. API
uvicorn api.main:app --reload --port 8000

# 5. evaluation (regex needs no LLM)
python eval/wer.py --limit 20
python eval/evaluate.py --extractor regex
```

More synthetic data (receipts, bills, fake CNIC specimens): `python scripts/make_synthetic.py --n 80 --bills 15 --cnics 10 --out data`
Try a bill or CNIC in the UI: `data\raw\synth_bill_0001.png`, `data\raw\synth_cnic_0001.png`

Optional: Tesseract (UB-Mannheim installer) for the baseline row. PaddleOCR works without it.
For the LLM extractor: install Ollama, run `ollama pull llama3`, then use `--extractor llm` / "hybrid".

## Many documents -> one Excel file
```powershell
pip install openpyxl
python scripts/batch_extract.py --input C:\path\to\your\receipts --out results.xlsx
```
Or use the UI: choose **Batch -> Excel**, select all files (Ctrl+A), press Process, download the Excel.
Duplicates are marked in the Duplicate columns (orange rows).
