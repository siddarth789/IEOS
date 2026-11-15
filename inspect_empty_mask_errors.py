import os
import pandas as pd

import train_seg as T
import eo.data as D

# Recreate exact test split
pairs = D.find_seg_pairs()
pairs = T.limit_source_groups(
    pairs,
    max_groups=60,
    seed=42
)

tr, va, te = D.split_pairs(pairs)

df = pd.read_csv("outputs/seg_per_image_metrics.csv")

# Match evaluation rows with source names and image paths
df["image_path"] = [
    te[int(i)][0] for i in df["image_index"]
]

df["source"] = df["image_path"].apply(
    lambda p: os.path.basename(p).split("__r")[0]
)

# Keep only empty ground-truth masks
empty = df[df["is_empty_ground_truth"] == True].copy()

print("\nEMPTY MASK PREDICTION ERRORS\n")

print(
    empty[
        [
            "source",
            "image_index",
            "predicted_water_fraction",
            "false_positive_pixels"
        ]
    ].to_string(index=False)
)

print("\nSUMMARY")
print("Empty-mask images:", len(empty))
print(
    "Mean predicted water:",
    round(empty["predicted_water_fraction"].mean(), 4)
)
print(
    "Images with >50% predicted water:",
    int((empty["predicted_water_fraction"] > 0.5).sum())
)

empty.to_csv(
    "outputs/empty_mask_errors.csv",
    index=False
)

print("\nSaved: outputs/empty_mask_errors.csv")