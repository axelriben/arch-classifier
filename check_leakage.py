import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pathlib import Path

SEED      = 42
N_TEST    = 20
N_NEIGHBORS = 5

# ── Load embeddings ───────────────────────────────────────────────────────────
data      = np.load("embeddings/clip_vitb32.npz", allow_pickle=True)
emb       = data["embeddings"]
labels    = data["labels"]
splits    = data["splits"]
filepaths = data["filepaths"]

te_mask = splits == "test"
tr_mask = splits == "train"

emb_te, fps_te, lbl_te = emb[te_mask], filepaths[te_mask], labels[te_mask]
emb_tr, fps_tr, lbl_tr = emb[tr_mask], filepaths[tr_mask], labels[tr_mask]

# ── Sample 20 test images ─────────────────────────────────────────────────────
rng  = np.random.default_rng(SEED)
idxs = rng.choice(len(emb_te), size=N_TEST, replace=False)

# ── Cosine similarity (embeddings already L2-normalised → dot product) ────────
sims = emb_te[idxs] @ emb_tr.T          # (20, n_train)
top5 = np.argsort(-sims, axis=1)[:, :N_NEIGHBORS]

# ── Plot ──────────────────────────────────────────────────────────────────────
COLS = N_NEIGHBORS + 1
fig, axes = plt.subplots(N_TEST, COLS, figsize=(COLS * 2, N_TEST * 2.2))
fig.suptitle("Leakage check — test image (red border) + 5 nearest train neighbours",
             fontsize=11, y=1.002)

def load(path):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return Image.new("RGB", (224, 224), color=(200, 200, 200))

def add_border(ax, color, lw=4):
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)

for row, (te_idx, nn_idxs) in enumerate(zip(idxs, top5)):
    # Test image
    ax = axes[row, 0]
    ax.imshow(load(fps_te[te_idx]))
    ax.set_xticks([]); ax.set_yticks([])
    add_border(ax, "red")
    short = lbl_te[te_idx].replace(" architecture", "")
    ax.set_xlabel(short, fontsize=6, labelpad=2)

    # Nearest train neighbours
    for col, tr_idx in enumerate(nn_idxs, start=1):
        ax = axes[row, col]
        ax.imshow(load(fps_tr[tr_idx]))
        ax.set_xticks([]); ax.set_yticks([])
        same_class = lbl_tr[tr_idx] == lbl_te[te_idx]
        add_border(ax, "green" if same_class else "orange")
        short = lbl_tr[tr_idx].replace(" architecture", "")
        ax.set_xlabel(f"{short}\n{sims[row, tr_idx]:.3f}", fontsize=5, labelpad=2)

# Column headers
for col, title in enumerate(["TEST"] + [f"NN {i+1}" for i in range(N_NEIGHBORS)]):
    axes[0, col].set_title(title, fontsize=8, fontweight="bold", pad=4)

plt.tight_layout()

out = Path("figures/umap_test.png").parent / "leakage_check.png"
fig.savefig(out, dpi=120, bbox_inches="tight")
print(f"Saved → {out}")
plt.show()
