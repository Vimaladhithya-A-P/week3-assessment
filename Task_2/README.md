# Task 2: PyTorch Training Pipeline
Run: `pip install -r requirements.txt && python train.py`

- `input/breast_cancer.csv`: the dataset (569 rows, 30 features).
- `report/`: results table, training curves, saved `model.pt`.

## Decisions
- 70/15/15 split. Validation drives early stopping (patience 10); test is used once, at the end.
- The scaler is fitted on the training data only, to avoid leakage.
- `BCEWithLogitsLoss` on raw logits is numerically more stable than Sigmoid + BCELoss.
- The model has 4,289 parameters. The best weights are restored before saving.

## Result
Logistic regression (test 0.988) beat the MLP (0.965). The dataset is small and close to linearly
separable, so the extra complexity does not help. The test set has only 86 rows, so the gap is 2 predictions.
