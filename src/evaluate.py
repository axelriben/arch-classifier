import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    classification_report, confusion_matrix,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
EMB_FILE   = Path("embeddings/clip_vitb32.npz")
MODEL_FILE = Path("models/linearsvc.joblib")
LE_FILE    = Path("models/label_encoder.joblib")
RESULTS    = Path("results"); RESULTS.mkdir(exist_ok=True)
FIGURES    = Path("figures"); FIGURES.mkdir(exist_ok=True)

# ── Load ──────────────────────────────────────────────────────────────────────
data      = np.load(EMB_FILE, allow_pickle=True)
emb       = data["embeddings"]
labels    = data["labels"]
splits    = data["splits"]

le    = joblib.load(LE_FILE)
clf   = joblib.load(MODEL_FILE)

mask  = splits == "test"
X_te  = emb[mask].astype(np.float32)
y_te  = le.transform(labels[mask])
class_names = list(le.classes_)

# ── Predictions ───────────────────────────────────────────────────────────────
y_pred    = clf.predict(X_te)
scores    = clf.decision_function(X_te)          # (N, num_classes)
top_k_idx = np.argsort(-scores, axis=1)          # descending

def topk_acc(k):
    return np.mean([y_te[i] in top_k_idx[i, :k] for i in range(len(y_te))])

# ── Metrics ───────────────────────────────────────────────────────────────────
acc      = accuracy_score(y_te, y_pred)
macro_f1 = f1_score(y_te, y_pred, average="macro")
wtd_f1   = f1_score(y_te, y_pred, average="weighted")
top3     = topk_acc(3)
top5     = topk_acc(5)

prec, rec, f1, support = precision_recall_fscore_support(
    y_te, y_pred, labels=list(range(len(class_names))), zero_division=0
)
per_class = {
    class_names[i]: {
        "precision": round(float(prec[i]), 4),
        "recall":    round(float(rec[i]),  4),
        "f1":        round(float(f1[i]),   4),
        "support":   int(support[i]),
    }
    for i in range(len(class_names))
}

metrics = {
    "model":       "LinearSVC",
    "model_file":  str(MODEL_FILE),
    "split":       "test",
    "n_samples":   int(len(y_te)),
    "accuracy":    round(acc,      4),
    "macro_f1":    round(macro_f1, 4),
    "weighted_f1": round(wtd_f1,   4),
    "top3_accuracy": round(top3,   4),
    "top5_accuracy": round(top5,   4),
    "per_class":   per_class,
}

metrics_path = RESULTS / "test_metrics.json"
metrics_path.write_text(json.dumps(metrics, indent=2))

# ── Classification report ─────────────────────────────────────────────────────
report = classification_report(y_te, y_pred, target_names=class_names, zero_division=0)
report_path = RESULTS / "classification_report.txt"
report_path.write_text(report)

# ── Confusion matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_te, y_pred, normalize="true")
short = [n.replace(" architecture", "") for n in class_names]

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    cm, ax=ax,
    xticklabels=short, yticklabels=short,
    cmap="cividis", vmin=0, vmax=1,
    linewidths=0.3, linecolor="white",
    annot=False, cbar_kws={"shrink": 0.8},
)
ax.set_xlabel("Predicted", fontsize=11)
ax.set_ylabel("True", fontsize=11)
ax.set_title("Normalized confusion matrix — LinearSVC (test split)", fontsize=12)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)
plt.tight_layout()

cm_path = FIGURES / "confusion_matrix.png"
fig.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.close()

# ── Stdout summary ────────────────────────────────────────────────────────────
print(f"── Test-set results (LinearSVC) ────────────────────")
print(f"  Accuracy        : {acc:.4f}")
print(f"  Macro-F1        : {macro_f1:.4f}")
print(f"  Weighted-F1     : {wtd_f1:.4f}")
print(f"  Top-3 accuracy  : {top3:.4f}")
print(f"  Top-5 accuracy  : {top5:.4f}")
print(f"\nSaved:")
print(f"  {metrics_path}")
print(f"  {report_path}")
print(f"  {cm_path}")
