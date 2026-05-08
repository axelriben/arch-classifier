import joblib
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix

# ── Paths ─────────────────────────────────────────────────────────────────────
EMB_FILE   = Path("embeddings/clip_vitb32.npz")
MODEL_FILE = Path("models/linearsvc.joblib")
LE_FILE    = Path("models/label_encoder.joblib")
OUT_DIR    = Path("figures/error_gallery")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_PAIRS    = 10
N_EXAMPLES = 4
THUMB      = 256   # px per image in the grid
CAPTION_H  = 36   # px for caption bar

# ── Load ──────────────────────────────────────────────────────────────────────
data      = np.load(EMB_FILE, allow_pickle=True)
emb       = data["embeddings"]
labels    = data["labels"]
splits    = data["splits"]
filepaths = data["filepaths"]

le  = joblib.load(LE_FILE)
clf = joblib.load(MODEL_FILE)

mask      = splits == "test"
X_te      = emb[mask].astype(np.float32)
y_te      = le.transform(labels[mask])
fps_te    = filepaths[mask]
class_names = list(le.classes_)

y_pred = clf.predict(X_te)

# ── Top-10 confused pairs (off-diagonal, row-normalised) ──────────────────────
cm = confusion_matrix(y_te, y_pred, normalize="true")
np.fill_diagonal(cm, 0.0)

flat_idx  = np.argsort(-cm.ravel())[:N_PAIRS]
pairs     = [(i // len(class_names), i % len(class_names)) for i in flat_idx]
rates     = [cm[r, c] for r, c in pairs]

# ── Helper: build 1×4 PIL grid with caption ───────────────────────────────────
def slug(name):
    return name.replace(" architecture", "").replace(" ", "_")

def open_thumb(path):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((THUMB, THUMB))
        # centre-crop to THUMB×THUMB
        w, h = img.size
        left = (w - THUMB) // 2; top = (h - THUMB) // 2
        return img.crop((max(left,0), max(top,0),
                         max(left,0)+min(w,THUMB), max(top,0)+min(h,THUMB)))
    except Exception:
        return Image.new("RGB", (THUMB, THUMB), (180, 180, 180))

def make_grid(image_paths, caption):
    n       = len(image_paths)
    grid_w  = THUMB * n
    grid_h  = THUMB + CAPTION_H
    canvas  = Image.new("RGB", (grid_w, grid_h), (30, 30, 30))
    draw    = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except Exception:
        font = ImageFont.load_default()

    # Caption
    bbox = draw.textbbox((0, 0), caption, font=font)
    tx   = (grid_w - (bbox[2] - bbox[0])) // 2
    ty   = (CAPTION_H - (bbox[3] - bbox[1])) // 2
    draw.text((tx, ty), caption, fill=(240, 240, 240), font=font)

    # Thumbnails
    for i, p in enumerate(image_paths):
        thumb = open_thumb(p)
        canvas.paste(thumb, (i * THUMB, CAPTION_H))

    return canvas

# ── Generate gallery ──────────────────────────────────────────────────────────
index_rows = []

for rank, ((true_idx, pred_idx), rate) in enumerate(zip(pairs, rates), start=1):
    true_cls = class_names[true_idx]
    pred_cls = class_names[pred_idx]

    # Find misclassified examples for this pair
    example_mask = (y_te == true_idx) & (y_pred == pred_idx)
    example_fps  = fps_te[example_mask][:N_EXAMPLES]

    if len(example_fps) == 0:
        continue

    # Pad with gray placeholders if fewer than N_EXAMPLES
    while len(example_fps) < N_EXAMPLES:
        example_fps = np.append(example_fps, "")

    caption  = f"True: {true_cls}  |  Predicted: {pred_cls}"
    grid     = make_grid(list(example_fps), caption)

    filename = f"pair_{rank:02d}_{slug(true_cls)}_to_{slug(pred_cls)}.png"
    out_path = OUT_DIR / filename
    grid.save(out_path)

    index_rows.append((rank, true_cls, pred_cls, rate, filename))
    print(f"  [{rank:2d}] {true_cls} → {pred_cls}  ({rate:.3f})  {filename}")

# ── index.md ──────────────────────────────────────────────────────────────────
md_lines = [
    "# Error Gallery — Top Confused Class Pairs\n",
    "Confusion rate = fraction of true-class test images predicted as the other class (row-normalised).\n",
    "| Rank | True class | Predicted as | Confusion rate | Gallery |",
    "|-----:|------------|--------------|---------------:|---------|",
]
for rank, true_cls, pred_cls, rate, filename in index_rows:
    md_lines.append(
        f"| {rank} | {true_cls} | {pred_cls} | {rate:.3f} | [{filename}]({filename}) |"
    )

(OUT_DIR / "index.md").write_text("\n".join(md_lines) + "\n")
print(f"\nSaved {len(index_rows)} pair grids + index.md → {OUT_DIR}/")
