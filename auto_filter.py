import shutil, csv
from pathlib import Path
from datetime import datetime
from PIL import Image
import imagehash

ROOT = Path("data/arcdataset_curated")
REJECTED_DIR = ROOT / "_rejected"
LOG = Path("rejection_log.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def log_and_move(img_path, original_class, reason):
    if not img_path.exists():
        return
    REJECTED_DIR.mkdir(parents=True, exist_ok=True)
    dest = REJECTED_DIR / img_path.name
    if dest.exists():
        dest = REJECTED_DIR / f"{img_path.stem}__{original_class}{img_path.suffix}"
    shutil.move(str(img_path), dest)
    write_header = not LOG.exists()
    with LOG.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["filename", "original_class", "reason", "timestamp"])
        writer.writerow([img_path.name, original_class, reason, datetime.utcnow().isoformat()])


def main():
    images = [
        p for p in ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "_rejected" not in p.parts
    ]
    print(f"Scanning {len(images)} images...\n")

    hashes = []
    flagged_aspect = []

    for img_path in images:
        cls = img_path.parent.name

        try:
            img = Image.open(img_path)
            img.load()
        except Exception:
            print(f"  [corrupt]       {img_path}")
            log_and_move(img_path, cls, "corrupt")
            continue

        w, h = img.size

        if min(w, h) < 224:
            print(f"  [low_res]       {img_path}  ({w}x{h})")
            log_and_move(img_path, cls, "low_res")
            continue

        ratio = max(w, h) / min(w, h)
        if ratio > 4:
            print(f"  [extreme_aspect {ratio:.1f}:1]  {img_path}")
            flagged_aspect.append(img_path)

        hashes.append((img_path, cls, imagehash.phash(img), w * h))

    # Duplicate detection — O(n²) Hamming distance scan
    print(f"\nChecking {len(hashes)} images for duplicates...")
    rejected = set()
    for i in range(len(hashes)):
        if hashes[i][0] in rejected:
            continue
        for j in range(i + 1, len(hashes)):
            if hashes[j][0] in rejected:
                continue
            if hashes[i][2] - hashes[j][2] < 5:
                keep, drop = (hashes[i], hashes[j]) if hashes[i][3] >= hashes[j][3] else (hashes[j], hashes[i])
                print(f"  [duplicate]     {drop[0].name}  (kept {keep[0].name})")
                log_and_move(drop[0], drop[1], "duplicate")
                rejected.add(drop[0])

    print(f"\nDone.")
    print(f"  {len(flagged_aspect)} image(s) flagged for human review (extreme aspect ratio)")
    if flagged_aspect:
        for p in flagged_aspect:
            print(f"    {p}")


if __name__ == "__main__":
    main()
