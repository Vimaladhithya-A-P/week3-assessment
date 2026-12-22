"""Tokeniser output and ready-made pipelines."""
from pathlib import Path
from transformers import AutoTokenizer, pipeline

REPORT = Path(__file__).parent / "report"; REPORT.mkdir(exist_ok=True)
out = []
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
for s in ["The delivery was surprisingly fast!", "I am not happy with the battery."]:
    enc = tok(s)
    out.append(f"Sentence: {s}\ntokens: {tok.convert_ids_to_tokens(enc['input_ids'])}\n"
               f"input_ids: {enc['input_ids']}\nattention_mask: {enc['attention_mask']}")

sentiment = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
for s in ["Great service, I loved it.", "The product broke in a day.", "It is okay, nothing special."]:
    out.append(f"sentiment | {s} -> {sentiment(s)}")

ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
for s in ["Priya ordered a phone from Amazon in Chennai.",
          "Sundar Pichai is the CEO of Google.",
          "Ravi visited the Samsung store in Bangalore."]:
    out.append(f"ner | {s} -> {ner(s)}")

print("\n\n".join(out))
(REPORT / "pipelines_output.txt").write_text("\n\n".join(out), encoding="utf-8")
