import csv, random
from pathlib import Path

ROOT = Path("data/arcdataset_curated")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 42
SPLITS = [("train", 0.70), ("val", 0.15), ("test", 0.15)]

rows = []
classes = sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name != "_rejected")

for cls_dir in classes:
    images = sorted(
        p for p in cls_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    random.Random(SEED).shuffle(images)

    n = len(images)
    cut1 = int(n * 0.70)
    cut2 = cut1 + int(n * 0.15)

    for split, imgs in [("train", images[:cut1]), ("val", images[cut1:cut2]), ("test", images[cut2:])]:
        for p in imgs:
            rows.append((str(p), cls_dir.name, split))

out = Path("splits.csv")
with out.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filepath", "class", "split"])
    writer.writerows(rows)

# Summary
for split in ("train", "val", "test"):
    n = sum(1 for _, _, s in rows if s == split)
    print(f"  {split:5s}  {n:5d}")
print(f"  {'total':5s}  {len(rows):5d}  → splits.csv")
