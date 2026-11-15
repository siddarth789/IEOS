from pathlib import Path
from PIL import Image
from collections import Counter

root = Path("dataset/SatFire/Classification")

for split in ["train", "test"]:
    print(f"\n--- {split.upper()} ---")

    counts = Counter()
    invalid = []

    for file in (root / split).glob("*.png"):
        name = file.stem.lower()

        if "nofire" in name or "no_fire" in name:
            counts["nofire"] += 1
        elif "fire" in name:
            counts["fire"] += 1
        else:
            counts["unknown"] += 1

        try:
            with Image.open(file) as img:
                img.verify()
        except Exception:
            invalid.append(file.name)

    print("Labels:", counts)
    print("Invalid images:", len(invalid))
    print("Invalid filenames:", invalid[:10])