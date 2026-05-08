import sys, shutil, csv, os
from pathlib import Path
from datetime import datetime

VALID_REASONS = {"mislabel", "low_res", "obstructed", "not_a_building",
                 "duplicate", "floor_plan", "construction", "interior_uninformative", "other", "corrupt"}

if len(sys.argv) != 3:
    sys.exit("Usage: reject.py <image_path> <reason>")

image_path, reason = Path(sys.argv[1]), sys.argv[2]

if reason not in VALID_REASONS:
    sys.exit(f"Invalid reason '{reason}'. Must be one of: {', '.join(sorted(VALID_REASONS))}")
if not image_path.exists():
    sys.exit(f"File not found: {image_path}")

rejected_dir = Path("data/arcdataset_curated/_rejected")
rejected_dir.mkdir(parents=True, exist_ok=True)

original_class = image_path.parent.name
dest = rejected_dir / image_path.name
shutil.move(str(image_path), dest)

log = Path("rejection_log.csv")
write_header = not log.exists()
with log.open("a", newline="") as f:
    writer = csv.writer(f)
    if write_header:
        writer.writerow(["filename", "original_class", "reason", "timestamp"])
    writer.writerow([image_path.name, original_class, reason, datetime.utcnow().isoformat()])

print(f"Moved {image_path.name} → data/arcdataset_curated/_rejected/  [{reason}]")
