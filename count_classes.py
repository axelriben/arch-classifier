from pathlib import Path

root = Path("data/arcdataset_raw")
counts = {cls.name: len(list(cls.iterdir())) for cls in sorted(root.iterdir()) if cls.is_dir()}
for name, n in counts.items():
    print(f"{n:4d}  {name}")
print(f"\nTotal: {sum(counts.values())} images across {len(counts)} classes")
