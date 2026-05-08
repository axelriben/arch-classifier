import csv, sys
from pathlib import Path
from collections import defaultdict

save = "--save" in sys.argv
output = Path("curation_report.txt") if save else None


def emit(line=""):
    print(line)
    if output:
        with output.open("a") as f:
            f.write(line + "\n")

ROOT = Path("data/arcdataset_curated")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
LOG = Path("rejection_log.csv")

# ── Load rejection log ────────────────────────────────────────────────────────
rejections = []
with LOG.open() as f:
    for row in csv.DictReader(f):
        rejections.append(row)

rejected_by_class = defaultdict(list)
for r in rejections:
    rejected_by_class[r["original_class"]].append(r["reason"])

reason_counts = defaultdict(int)
for r in rejections:
    reason_counts[r["reason"]] += 1

# ── Count kept images ─────────────────────────────────────────────────────────
kept_by_class = {}
for cls_dir in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name != "_rejected"):
    kept_by_class[cls_dir.name] = sum(
        1 for p in cls_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

all_classes = sorted(set(kept_by_class) | set(rejected_by_class))
before_by_class = {cls: kept_by_class.get(cls, 0) + len(rejected_by_class.get(cls, [])) for cls in all_classes}

total_before = sum(before_by_class.values())
total_after  = sum(kept_by_class.values())
total_rejected = total_before - total_after

# ── Report ────────────────────────────────────────────────────────────────────
W = 36  # class name column width

if save:
    output.unlink(missing_ok=True)  # start fresh

emit("=" * 70)
emit("CURATION REPORT")
emit("=" * 70)
emit(f"  Total before curation : {total_before:>6}")
emit(f"  Total after curation  : {total_after:>6}")
emit(f"  Total rejected        : {total_rejected:>6}  ({100*total_rejected/total_before:.1f}%)")

emit()
emit("─" * 70)
emit(f"{'CLASS':<{W}} {'BEFORE':>7} {'AFTER':>7} {'REMOVED':>8} {'RATE':>7}")
emit("─" * 70)

# Sort by rejection rate descending
sorted_classes = sorted(
    all_classes,
    key=lambda c: len(rejected_by_class.get(c, [])) / before_by_class[c],
    reverse=True,
)
for cls in sorted_classes:
    before   = before_by_class[cls]
    kept     = kept_by_class.get(cls, 0)
    removed  = before - kept
    rate     = 100 * removed / before if before else 0
    bar      = "█" * int(rate / 5)
    emit(f"{cls:<{W}} {before:>7} {kept:>7} {removed:>8}   {rate:>4.1f}%  {bar}")

emit()
emit("─" * 70)
emit("REJECTION REASONS")
emit("─" * 70)
for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
    pct = 100 * count / total_rejected
    bar = "█" * int(pct / 2)
    emit(f"  {reason:<28} {count:>5}  {pct:>5.1f}%  {bar}")

emit()
emit("─" * 70)
emit("NOTES — classes with highest rejection rates")
emit("─" * 70)
top5 = sorted_classes[:5]
for cls in top5:
    before  = before_by_class[cls]
    removed = before - kept_by_class.get(cls, 0)
    reasons = defaultdict(int)
    for r in rejected_by_class.get(cls, []):
        reasons[r] += 1
    top_reasons = ", ".join(f"{r} ({n})" for r, n in sorted(reasons.items(), key=lambda x: -x[1]))
    emit(f"\n  {cls}")
    emit(f"    {removed}/{before} removed — {top_reasons}")

if save:
    print(f"\n  → saved to {output}")
