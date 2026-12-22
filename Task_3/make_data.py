"""Builds input/feedback.csv from the UCI Sentiment Labelled Sentences data (Amazon + Yelp).
Source: Kotzias et al., KDD 2015, UCI Machine Learning Repository (CC BY 4.0), via a GitHub mirror."""
import urllib.request
from pathlib import Path
import pandas as pd

BASE = "https://raw.githubusercontent.com/augustces/sentiment_labelled_sentences/HEAD/sentiment%20labelled%20sentences/"
rows = []
for name in ["amazon_cells_labelled.txt", "yelp_labelled.txt"]:
    for line in urllib.request.urlopen(BASE + name).read().decode("utf-8").split("\n"):
        if "\t" in line:
            text, label = line.rsplit("\t", 1)
            rows.append((text.strip(), "positive" if label.strip() == "1" else "negative"))
df = pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")
out = Path(__file__).parent / "input"; out.mkdir(exist_ok=True)
df.to_csv(out / "feedback.csv", index=False)
print(len(df), "rows", df.label.value_counts().to_dict())
