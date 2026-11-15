
import os
import csv
import numpy as np
from collections import Counter

from eo import data as D


# =====================================================
# CONFIGURATION
# =====================================================

OUTPUT_DIR = "outputs"
REPORT_FILE = os.path.join(
    OUTPUT_DIR, "dataset_quality_report.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================
# LOAD DATASET AND EXISTING SPLIT
# =====================================================

print("\n========== DATASET QUALITY AUDIT ==========\n")

pairs = D.find_seg_pairs()

if not pairs:
    raise RuntimeError("No image-mask pairs found.")

train_pairs, val_pairs, test_pairs = D.split_pairs(pairs)

print("Total pairs:", len(pairs))
print("Training pairs:", len(train_pairs))
print("Validation pairs:", len(val_pairs))
print("Test pairs:", len(test_pairs))


# =====================================================
# AUDIT ALL PAIRS
# =====================================================

records = []

missing_files = 0
dimension_mismatches = 0
invalid_masks = 0
load_errors = 0

empty_masks = 0
nonempty_masks = 0

coverages = []

splits = {
    "train": train_pairs,
    "validation": val_pairs,
    "test": test_pairs
}


for split_name, split_pairs in splits.items():

    print(f"\nChecking {split_name}: {len(split_pairs)} pairs")

    for index, (image_path, mask_path) in enumerate(split_pairs):

        status = "OK"
        coverage = None
        mask_values = ""
        image_shape = ""
        mask_shape = ""

        # Check files
        if not os.path.isfile(image_path) or not os.path.isfile(mask_path):

            missing_files += 1
            status = "MISSING_FILE"

        else:

            try:

                image = np.asarray(D.load_image(image_path))
                mask = np.asarray(D.load_image(mask_path))

                image_shape = str(image.shape)
                mask_shape = str(mask.shape)

                # Check dimensions
                if image.shape[:2] != mask.shape[:2]:

                    dimension_mismatches += 1
                    status = "DIMENSION_MISMATCH"

                # Read first mask channel
                mask_single = (
                    mask[..., 0] if mask.ndim == 3 else mask
                )

                unique_values = np.unique(mask_single)

                mask_values = ",".join(
                    map(str, unique_values[:20])
                )

                # Binary mask validation
                if not np.all(np.isin(unique_values, [0, 255])):

                    invalid_masks += 1
                    status = "INVALID_MASK_VALUES"

                else:

                    binary_mask = mask_single > 127

                    coverage = float(
                        np.mean(binary_mask) * 100
                    )

                    coverages.append(coverage)

                    if coverage == 0:
                        empty_masks += 1
                    else:
                        nonempty_masks += 1

            except Exception as error:

                load_errors += 1
                status = "LOAD_ERROR"

                print(
                    f"Load error: {image_path} | {error}"
                )

        records.append({
            "split": split_name,
            "image": image_path,
            "mask": mask_path,
            "image_shape": image_shape,
            "mask_shape": mask_shape,
            "mask_values": mask_values,
            "water_coverage_percent": coverage,
            "status": status
        })

        if (index + 1) % 500 == 0:
            print(f"  Checked {index + 1} pairs")


# =====================================================
# SAVE CSV REPORT
# =====================================================

fieldnames = [
    "split",
    "image",
    "mask",
    "image_shape",
    "mask_shape",
    "mask_values",
    "water_coverage_percent",
    "status"
]

with open(REPORT_FILE, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(records)


# =====================================================
# FINAL SUMMARY
# =====================================================

total_checked = len(records)

print("\n========== AUDIT SUMMARY ==========\n")

print("Total checked:", total_checked)
print("Missing files:", missing_files)
print("Dimension mismatches:", dimension_mismatches)
print("Invalid masks:", invalid_masks)
print("Load errors:", load_errors)

print("\nMASK DISTRIBUTION")

print("Empty masks:", empty_masks)
print("Non-empty masks:", nonempty_masks)

if total_checked:
    print(
        "Empty mask percentage:",
        round(empty_masks / total_checked * 100, 2),
        "%"
    )

if coverages:

    values = np.asarray(coverages)

    print("\nWATER COVERAGE STATISTICS")

    print("Minimum:", round(float(values.min()), 2), "%")
    print("Maximum:", round(float(values.max()), 2), "%")
    print("Mean:", round(float(values.mean()), 2), "%")
    print("Median:", round(float(np.median(values)), 2), "%")

    print("\nCOVERAGE DISTRIBUTION")

    bins = [
        (0, 0, "Empty"),
        (0, 10, "0-10%"),
        (10, 25, "10-25%"),
        (25, 50, "25-50%"),
        (50, 75, "50-75%"),
        (75, 100, "75-100%")
    ]

    for lower, upper, label in bins:

        if label == "Empty":
            count = int(np.sum(values == 0))
        else:
            count = int(
                np.sum((values > lower) & (values <= upper))
            )

        print(f"{label}: {count}")


# =====================================================
# COMPLETION
# =====================================================

print("\nCSV report saved at:")
print(REPORT_FILE)

if (
    missing_files == 0
    and dimension_mismatches == 0
    and invalid_masks == 0
    and load_errors == 0
):
    print("\nSTRUCTURAL AUDIT: PASSED")
    print("Manual semantic label verification is still required.")
else:
    print("\nSTRUCTURAL AUDIT: ISSUES FOUND")
    print("Inspect the CSV report before proceeding.")

print("\nNo dataset files or trained models were modified.")
