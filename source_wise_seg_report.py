import os
import pandas as pd
import numpy as np

import train_seg as T
import eo.data as D

# Recreate exact test split
pairs = D.find_seg_pairs()
pairs = T.limit_source_groups(pairs, max_groups=60, seed=42)
tr, va, te = D.split_pairs(pairs)

# Load existing evaluation results
df = pd.read_csv("outputs/seg_per_image_metrics.csv")

# Match every evaluation row to its original source
df["source"] = [
    os.path.basename(te[int(i)][0]).split("__r")[0]
    for i in df["image_index"]
]

# Source-wise evaluation
report = df.groupby("source").agg(
    tiles=("iou", "count"),
    mean_iou=("iou", "mean"),
    mean_dice=("dice", "mean"),
    empty_tiles=("is_empty_ground_truth", "sum"),
    mean_predicted_water=("predicted_water_fraction", "mean"),
    mean_actual_water=("actual_water_fraction", "mean"),
    total_false_positives=("false_positive_pixels", "sum")
).reset_index()

print("\nSOURCE-WISE SEGMENTATION RESULTS\n")
print(report.to_string(index=False))

print("\nOVERALL SUMMARY")
print("Test sources:", df["source"].nunique())
print("Test tiles:", len(df))
print("Empty-mask tiles:", int(df["is_empty_ground_truth"].sum()))

report.to_csv(
    "outputs/source_wise_seg_report.csv",
    index=False
)

print("\nSaved: outputs/source_wise_seg_report.csv")
