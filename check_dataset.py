
from pathlib import Path
from eo import config as C

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

print("\nROMEO DATASET CHECK")
print("=" * 50)

for cls, folders in C.CLASS_SOURCES.items():
    total = 0

    print(f"\nClass: {cls}")

    for folder in folders:
        path = Path(folder)

        if not path.exists():
            print(f"  MISSING: {folder}")
            continue

        count = sum(
            1 for f in path.rglob("*")
            if f.is_file() and f.suffix.lower() in extensions
        )

        total += count
        print(f"  {folder}: {count} images")

    print(f"  TOTAL: {total}")

print("\nDataset check completed.")
