import joblib
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

# ── Paths ─────────────────────────────────────────────────────────────────────
EMB_FILE  = Path("embeddings/clip_vitb32.npz")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS    = 30
PATIENCE  = 5
BATCH     = 256
LR        = 1e-3

# ── Load embeddings ───────────────────────────────────────────────────────────
data      = np.load(EMB_FILE, allow_pickle=True)
emb       = data["embeddings"]
labels    = data["labels"]
splits    = data["splits"]

le = LabelEncoder()
y  = le.fit_transform(labels)
joblib.dump(le, MODELS_DIR / "label_encoder.joblib")
num_classes = len(le.classes_)
print(f"Classes : {num_classes}")
print(f"Device  : {DEVICE}\n")

def split(mask):
    return emb[mask].astype(np.float32), y[mask]

X_tr, y_tr = split(splits == "train")
X_va, y_va = split(splits == "val")
X_te, y_te = split(splits == "test")

def report(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro")
    print(f"  {name:<20}  acc={acc:.4f}  macro-F1={f1:.4f}")
    return acc, f1

# ── Logistic Regression ───────────────────────────────────────────────────────
print("── Logistic Regression ──────────────────────────────")
lr_clf = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)
lr_clf.fit(X_tr, y_tr)
lr_acc, lr_f1 = report("val", y_va, lr_clf.predict(X_va))
joblib.dump(lr_clf, MODELS_DIR / "logreg.joblib")

# ── LinearSVC ─────────────────────────────────────────────────────────────────
print("\n── LinearSVC ────────────────────────────────────────")
svc_clf = LinearSVC(class_weight="balanced", max_iter=2000)
svc_clf.fit(X_tr, y_tr)
svc_acc, svc_f1 = report("val", y_va, svc_clf.predict(X_va))
joblib.dump(svc_clf, MODELS_DIR / "linearsvc.joblib")

# ── MLP ───────────────────────────────────────────────────────────────────────
print("\n── MLP ──────────────────────────────────────────────")

class MLP(nn.Module):
    def __init__(self, in_dim, hidden, n_cls, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_cls),
        )
    def forward(self, x):
        return self.net(x)

# Class weights from training set
counts      = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
class_weights = torch.tensor(counts.sum() / (num_classes * counts)).to(DEVICE)

def to_loader(X, y, shuffle=False):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle)

train_loader = to_loader(X_tr, y_tr, shuffle=True)
val_loader   = to_loader(X_va, y_va)

model     = MLP(512, 256, num_classes, dropout=0.3).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss(weight=class_weights)

best_val_loss = float("inf")
patience_left = PATIENCE

for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        criterion(model(xb), yb).backward()
        optimizer.step()

    # Validate
    model.eval()
    val_loss, all_preds = 0.0, []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            val_loss += criterion(logits, yb).item() * len(yb)
            all_preds.append(logits.argmax(1).cpu().numpy())

    val_loss /= len(X_va)
    preds     = np.concatenate(all_preds)
    acc       = accuracy_score(y_va, preds)
    f1        = f1_score(y_va, preds, average="macro")
    print(f"  epoch {epoch:2d}/{EPOCHS}  val_loss={val_loss:.4f}  acc={acc:.4f}  macro-F1={f1:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_left = PATIENCE
        torch.save(model.state_dict(), MODELS_DIR / "mlp_best.pt")
    else:
        patience_left -= 1
        if patience_left == 0:
            print(f"  Early stop at epoch {epoch}")
            break

# Reload best weights and report
model.load_state_dict(torch.load(MODELS_DIR / "mlp_best.pt", map_location=DEVICE))
model.eval()
all_preds = []
with torch.no_grad():
    for xb, _ in val_loader:
        all_preds.append(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
mlp_acc, mlp_f1 = report("val (best ckpt)", y_va, np.concatenate(all_preds))

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n── Summary ──────────────────────────────────────────")
results = [
    ("LogisticRegression", lr_acc,  lr_f1,  "models/logreg.joblib"),
    ("LinearSVC",          svc_acc, svc_f1, "models/linearsvc.joblib"),
    ("MLP",                mlp_acc, mlp_f1, "models/mlp_best.pt"),
]
for name, acc, f1, path in sorted(results, key=lambda x: -x[1]):
    print(f"  {name:<20}  acc={acc:.4f}  macro-F1={f1:.4f}  → {path}")

best_name = max(results, key=lambda x: x[1])[0]
print(f"\nBest model on val: {best_name}")
