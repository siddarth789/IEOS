from collections import defaultdict
from PIL import Image
import numpy as np
import os

import train_seg as T
import eo.data as D

pairs = D.find_seg_pairs()
pairs = T.limit_source_groups(pairs, max_groups=60, seed=42)

tr, va, te = D.split_pairs(pairs)

def source_id(pair):
    return os.path.basename(pair[0]).split("__r")[0].lower()

def inspect_split(name, split):
    groups = defaultdict(list)

    for image_path, mask_path in split:
        mask = np.array(Image.open(mask_path).convert("L"))
        flood_fraction = float(np.mean(mask >= 127))
        groups[source_id((image_path, mask_path))].append(flood_fraction)

    print(f"\n{'=' * 65}")
    print(name)
    print(f"{'=' * 65}")

    for source, values in sorted(groups.items()):
        values = np.array(values)
        empty = int(np.sum(values == 0))

        print(
            f"{source:25} "
            f"tiles={len(values):4} "
            f"empty={empty:4} "
            f"flood_tiles={len(values)-empty:4} "
            f"mean_flood_area={values.mean():.3f} "
            f"max_flood_area={values.max():.3f}"
        )

    print(
        f"\nTOTAL: {len(split)} tiles | "
        f"Empty masks: {sum(v == 0 for values in groups.values() for v in values)} | "
        f"Sources: {len(groups)}"
    )

inspect_split("TRAINING", tr)
inspect_split("VALIDATION", va)
inspect_split("TESTING", te)

print("\nDiagnostic completed.")