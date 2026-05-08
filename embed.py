import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

SPLITS_CSV = Path("splits.csv")
OUT_DIR    = Path("embeddings")
OUT_FILE   = OUT_DIR / "clip_vitb32.npz"
MODEL_ID   = "openai/clip-vit-base-patch32"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64 if DEVICE == "cuda" else 32

print(f"Device: {DEVICE}  |  batch size: {BATCH_SIZE}")

# ── Load splits ───────────────────────────────────────────────────────────────
rows = []
with SPLITS_CSV.open() as f:
    for row in csv.DictReader(f):
        rows.append(row)

filepaths = [r["filepath"] for r in rows]
labels    = [r["class"]    for r in rows]
splits    = [r["split"]    for r in rows]
print(f"Images to embed: {len(filepaths)}")

# ── Load model ────────────────────────────────────────────────────────────────
print(f"Loading {MODEL_ID} ...")
processor = CLIPProcessor.from_pretrained(MODEL_ID)
model     = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE)
model.eval()

# ── Embed in batches ──────────────────────────────────────────────────────────
all_embeddings = []

for start in range(0, len(filepaths), BATCH_SIZE):
    batch_paths = filepaths[start : start + BATCH_SIZE]
    images = [Image.open(p).convert("RGB") for p in batch_paths]

    inputs = processor(images=images, return_tensors="pt", padding=True).to(DEVICE)

    with torch.no_grad():
        features = model.get_image_features(**inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        features = F.normalize(features, dim=-1)

    all_embeddings.append(features.cpu().float().numpy())

    done = min(start + BATCH_SIZE, len(filepaths))
    print(f"  {done}/{len(filepaths)}", end="\r")

print()

# ── Save ──────────────────────────────────────────────────────────────────────
OUT_DIR.mkdir(exist_ok=True)
embeddings = np.concatenate(all_embeddings, axis=0)

np.savez(
    OUT_FILE,
    embeddings=embeddings,
    labels=np.array(labels),
    splits=np.array(splits),
    filepaths=np.array(filepaths),
)

print(f"Saved {embeddings.shape} → {OUT_FILE}")
