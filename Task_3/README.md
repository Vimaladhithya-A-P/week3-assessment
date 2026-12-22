# Task 3: Classical NLP Baseline and Embeddings
Run: `pip install -r requirements.txt && python baseline.py` (downloads GloVe, about 66 MB, on first run)

- `input/feedback.csv`: 1,986 Amazon and Yelp review sentences, positive/negative, balanced.
  Rebuild with `python make_data.py`. Source: UCI Sentiment Labelled Sentences (Kotzias et al., KDD 2015, CC BY 4.0).
- `report/`: metrics, top words, nearest words, confusion matrix.

## Decisions
- Lowercase, remove punctuation, split on spaces. Stop words are kept because "not" changes sentiment.
- Unigrams and bigrams, so phrases such as "not good" become features.
- Stratified 80/20 split with a fixed seed.

## Result
TF-IDF (0.832) beat averaged GloVe (0.776). Averaging loses word order and blurs strong sentiment words.
