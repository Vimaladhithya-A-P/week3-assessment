"""Task 2: PyTorch training pipeline on the breast cancer data."""
import copy
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).parent
CSV, REPORT = ROOT / "input/breast_cancer.csv", ROOT / "report"
torch.manual_seed(42)
CSV.parent.mkdir(exist_ok=True); REPORT.mkdir(exist_ok=True)
if not CSV.exists():
    load_breast_cancer(as_frame=True).frame.to_csv(CSV, index=False)

class CsvDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.X[i], self.y[i]

class MLP(nn.Module):
    def __init__(self, n_in=30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 1))
    def forward(self, x):
        return self.net(x).squeeze(1)  # raw logits

@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    hits = sum(((model(X) > 0).float() == y).sum().item() for X, y in loader)
    return hits / len(loader.dataset)

df = pd.read_csv(CSV)
X, y = df.drop(columns="target").values, df["target"].values
# train for fitting, validation for early stopping, test untouched until the end
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)
scaler = StandardScaler().fit(X_tr)  # fit on train only, to avoid leakage
X_tr, X_va, X_te = map(scaler.transform, (X_tr, X_va, X_te))

train_dl = DataLoader(CsvDataset(X_tr, y_tr), batch_size=32, shuffle=True)
val_dl = DataLoader(CsvDataset(X_va, y_va), batch_size=32)
test_dl = DataLoader(CsvDataset(X_te, y_te), batch_size=32)

model = MLP()
n_params = sum(p.numel() for p in model.parameters())
print(f"Params: {n_params:,}")
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()

best, best_epoch, best_state, wait, patience = 0.0, 0, None, 0, 10
history = []
for epoch in range(1, 41):
    model.train()
    total = 0.0
    for xb, yb in train_dl:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total += loss.item() * len(yb)
    train_loss, val_acc = total / len(y_tr), accuracy(model, val_dl)
    history.append((epoch, train_loss, val_acc))
    print(f"epoch {epoch:2d}  loss {train_loss:.4f}  val_acc {val_acc:.4f}")
    if val_acc > best:
        best, best_epoch, wait = val_acc, epoch, 0
        best_state = copy.deepcopy(model.state_dict())
    else:
        wait += 1
        if wait >= patience:
            print("Early stopping"); break

model.load_state_dict(best_state)
torch.save(model.state_dict(), REPORT / "model.pt")
reloaded = MLP()
reloaded.load_state_dict(torch.load(REPORT / "model.pt", weights_only=True))
reloaded.eval()
acc, acc_re = accuracy(model, test_dl), accuracy(reloaded, test_dl)
assert acc == acc_re
logreg = LogisticRegression(max_iter=5000).fit(X_tr, y_tr)

summary = (f"Params: {n_params:,} | Best val accuracy {best:.4f} at epoch {best_epoch}\n"
           f"Test accuracy (original model): {acc:.4f}\n"
           f"Reloaded model accuracy: {acc_re:.4f} (identical)\n\n"
           "| Model | Val accuracy | Test accuracy |\n|---|---|---|\n"
           f"| PyTorch MLP | {best:.4f} | {acc:.4f} |\n"
           f"| Logistic regression | {logreg.score(X_va, y_va):.4f} | {logreg.score(X_te, y_te):.4f} |\n")
print(summary)
(REPORT / "results.md").write_text(summary)

e, l, a = zip(*history)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(e, l); axes[0].set_title("Training loss")
axes[1].plot(e, a); axes[1].set_title("Validation accuracy")
for ax in axes: ax.set_xlabel("epoch")
plt.tight_layout(); plt.savefig(REPORT / "training_curves.png", dpi=120)
