import json
from src.pipeline import SmartDocPipeline

r = SmartDocPipeline(engine="paddle", extractor="regex").run("data/raw/synth_0001.png")
print(r.text)
print(json.dumps(r.fields, indent=2))
print(r.validation["needs_review"], r.timings)