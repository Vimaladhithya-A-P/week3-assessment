"""Task 3: TF-IDF baseline and GloVe embeddings."""
import re, string
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gensim.downloader as api
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).parent
REPORT = ROOT / "report"; REPORT.mkdir(exist_ok=True)

def tokenise(text):
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    return text.split()  # stop words are kept: "not" changes sentiment

df = pd.read_csv(ROOT / "input/feedback.csv")
df["clean"] = df.text.apply(lambda t: " ".join(tokenise(t)))
train, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)
out = [f"Rows: {len(df)} | train {len(train)} | test {len(test)}"]

def score(name, pred):
    out.append(f"{name}: accuracy {accuracy_score(test.label, pred):.3f}, "
               f"macro F1 {f1_score(test.label, pred, average='macro'):.3f}")

tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000))
tfidf.fit(train.clean, train.label)
pred = tfidf.predict(test.clean)
score("TF-IDF baseline", pred)
ConfusionMatrixDisplay.from_predictions(test.label, pred)
plt.tight_layout(); plt.savefig(REPORT / "confusion_matrix.png", dpi=120)

vec, clf = tfidf[0], tfidf[1]
words = vec.get_feature_names_out()
# binary case: coef_ has one row (for classes_[1]), so negate it for classes_[0]
coefs = [-clf.coef_[0], clf.coef_[0]] if len(clf.classes_) == 2 else clf.coef_
for label, coef in zip(clf.classes_, coefs):
    out.append(f"Top 10 for {label}: " + ", ".join(words[np.argsort(coef)[::-1][:10]]))

glove = api.load("glove-wiki-gigaword-50")  # downloads once (~66 MB)
for w in ["good", "delivery"]:
    out.append(f"Nearest to {w}: " + ", ".join(n for n, _ in glove.most_similar(w, topn=5)))
out.append("king - man + woman -> " + glove.most_similar(positive=["king", "woman"], negative=["man"])[0][0])

def sentence_vector(text):
    vectors = [glove[w] for w in text.split() if w in glove]
    return np.mean(vectors, axis=0) if vectors else np.zeros(glove.vector_size)

emb = LogisticRegression(max_iter=5000)
emb.fit(np.stack([sentence_vector(t) for t in train.clean]), train.label)
score("Averaged GloVe", emb.predict(np.stack([sentence_vector(t) for t in test.clean])))

print("\n".join(out))
(REPORT / "results.md").write_text("\n\n".join(out) + "\n")
