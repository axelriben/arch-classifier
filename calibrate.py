"""
Fit Platt calibration on top of the trained LinearSVC using the val split.
Saves a LogisticRegression that maps SVC decision scores → calibrated probabilities.

Run from arch-classifier/:
    python3 calibrate.py
"""

import joblib
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

EMB_FILE      = Path("embeddings/clip_vitb32.npz")
SVC_FILE      = Path("models/linearsvc.joblib")
PLATT_FILE    = Path("models/platt_calibrator.joblib")

data   = np.load(EMB_FILE, allow_pickle=True)
emb    = data["embeddings"]
labels = data["labels"]
splits = data["splits"]

mask_val = splits == "val"
X_val    = emb[mask_val]
y_val    = labels[mask_val]

svc = joblib.load(SVC_FILE)

# Decision scores on the val set: shape (n_val, n_classes)
scores_val = svc.decision_function(X_val)

# Logistic regression maps those scores to calibrated probabilities
platt = LogisticRegression(max_iter=1000, C=1.0)
platt.fit(scores_val, y_val)

joblib.dump(platt, PLATT_FILE)
print(f"Saved Platt calibrator → {PLATT_FILE}")

# Sanity check: accuracy should be the same (calibration doesn't change argmax)
y_pred_raw  = svc.predict(X_val)
y_pred_cal  = platt.predict(scores_val)
print(f"Val accuracy — raw SVC:    {accuracy_score(y_val, y_pred_raw):.4f}")
print(f"Val accuracy — calibrated: {accuracy_score(y_val, y_pred_cal):.4f}")

# Show a sample probability distribution to confirm it's no longer flat
sample_scores = scores_val[:1]
probs = platt.predict_proba(sample_scores)[0]
top5  = np.argsort(probs)[::-1][:5]
print("\nSample top-5 calibrated probabilities:")
for i in top5:
    print(f"  {platt.classes_[i]:35s}  {probs[i]:.3f}")
