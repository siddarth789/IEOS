from collections import Counter, defaultdict

from eo.data import scan_classification, split_rows
from eo import config as C

print("\nROMEO SPLIT AUDIT")
print("=" * 55)

rows, stats = scan_classification()
rows = split_rows(rows)

split_counts = Counter()
class_counts = Counter()
group_splits = defaultdict(set)

for row in rows:
    split = row["split"]
    cls = C.CLASSES[row["label"]]

    split_counts[split] += 1
    class_counts[(cls, split)] += 1
    group_splits[row["group"]].add(split)

print("\n1. Overall split distribution")

for split in ["train", "val", "test"]:
    print(f"{split:8s}: {split_counts[split]}")

print("\n2. Class distribution")

for cls in C.CLASSES:
    print(f"\n{cls.upper()}")

    for split in ["train", "val", "test"]:
        print(f"  {split:8s}: {class_counts[(cls, split)]}")

leaks = {
    group: splits
    for group, splits in group_splits.items()
    if len(splits) > 1
}

print("\n3. Group leakage check")
print("Groups crossing multiple splits:", len(leaks))

if leaks:
    print("WARNING: Group leakage detected.")
else:
    print("PASS: No group appears in multiple splits.")

print("\n4. Duplicate and conflict statistics")

for cls in C.CLASSES:
    print(
        f"{cls:8s} | "
        f"duplicates: {stats[cls]['duplicate']} | "
        f"conflicts: {stats[cls]['conflict']} | "
        f"unreadable: {stats[cls]['unreadable']}"
    )

print("\nAudit completed.")