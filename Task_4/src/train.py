"""Fine-tune DistilBERT and compare it with a TF-IDF baseline on the same split."""
import os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

ROOT = Path(__file__).parent
REPORT, MODEL_DIR = ROOT / "report", ROOT / "model"
BASE_MODEL = os.getenv("BASE_MODEL", "distilbert-base-uncased")
LABELS = ["negative", "positive"]
set_seed(42); REPORT.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "input/feedback.csv")
train, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)

def row(name, pred, train_s, infer_s):
    return (f"| {name} | {accuracy_score(test.label, pred):.3f} | "
            f"{f1_score(test.label, pred, average='macro'):.3f} | {train_s:.2f} | "
            f"{infer_s / len(test) * 1000:.2f} |")

# --- TF-IDF baseline ---
tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000))
t = time.perf_counter(); tfidf.fit(train.text, train.label); tf_train = time.perf_counter() - t
t = time.perf_counter(); tf_pred = tfidf.predict(test.text); tf_infer = time.perf_counter() - t

# --- DistilBERT ---
tok = AutoTokenizer.from_pretrained(BASE_MODEL)

class TextDataset(torch.utils.data.Dataset):
    def __init__(self, frame):
        self.enc = tok(frame.text.tolist(), truncation=True, max_length=128)
        self.y = [LABELS.index(label) for label in frame.label]
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.enc.items()}, "labels": self.y[i]}

def metrics(p):
    pred = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, pred),
            "f1": f1_score(p.label_ids, pred, average="macro")}

model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL, num_labels=2, id2label=dict(enumerate(LABELS)),
    label2id={v: i for i, v in enumerate(LABELS)})
args = TrainingArguments(
    output_dir=str(ROOT / "checkpoints"), num_train_epochs=2, learning_rate=2e-5,
    per_device_train_batch_size=16, per_device_eval_batch_size=32, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="no", report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=TextDataset(train),
                  eval_dataset=TextDataset(test), processing_class=tok,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
t = time.perf_counter(); trainer.train(); bert_train = time.perf_counter() - t
trainer.save_model(str(MODEL_DIR)); tok.save_pretrained(str(MODEL_DIR))

test_ds = TextDataset(test)
t = time.perf_counter(); output = trainer.predict(test_ds); bert_infer = time.perf_counter() - t
bert_pred = [LABELS[i] for i in output.predictions.argmax(-1)]

device = "GPU" if torch.cuda.is_available() else "CPU"
table = "\n".join([
    "| Model | Accuracy | Macro F1 | Training time (s) | Inference (ms/text) |",
    "|---|---|---|---|---|",
    row("TF-IDF + LogisticRegression (CPU)", tf_pred, tf_train, tf_infer),
    row(f"DistilBERT fine-tuned ({device})", bert_pred, bert_train, bert_infer)])
print(table)
(REPORT / "comparison_table.md").write_text(table + "\n")
