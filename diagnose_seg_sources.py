
import os
import numpy as np

from eo import config as C
from eo import data as D
from eo import models as M
from train_seg import limit_source_groups


# ==================================================
# 1. LOAD EXISTING TRAINED MODEL
# ==================================================

model_path = os.path.join(
    C.OUT_DIR,
    "water_unet.keras"
)

if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"Model not found: {model_path}"
    )

model = M.load_unet(model_path)

print("Existing segmentation model loaded.")


# ==================================================
# 2. RECREATE EXACT DATASET SPLIT
# ==================================================

pairs = D.find_seg_pairs()

pairs = limit_source_groups(
    pairs,
    max_groups=60,
    seed=C.SEED
)

train_pairs, validation_pairs, test_pairs = (
    D.split_pairs(pairs)
)

print("\nDataset split:")
print("Training tiles:", len(train_pairs))
print("Validation tiles:", len(validation_pairs))
print("Testing tiles:", len(test_pairs))


# ==================================================
# 3. GROUP VALIDATION TILES BY SOURCE IMAGE
# ==================================================

groups = {}

for pair in validation_pairs:

    source = D._source(pair[0])

    groups.setdefault(source, []).append(pair)


print("\n========== VALIDATION SOURCE-LEVEL EVALUATION ==========")

print("Validation source images:", len(groups))


# ==================================================
# 4. EVALUATE EACH VALIDATION SOURCE
# ==================================================

thresholds = [0.50, 0.75]

for source, source_pairs in sorted(groups.items()):

    ds = D.make_seg_ds(
        source_pairs,
        training=False,
        batch=4
    )

    results = {
        threshold: {
            "intersection": 0,
            "union": 0,
            "tile_ious": []
        }
        for threshold in thresholds
    }

    for x, y in ds:

        predictions = model.predict(
            x,
            verbose=0
        )

        true_masks = y.numpy() > 0.5

        for threshold in thresholds:

            pred_masks = predictions > threshold

            for pred, true in zip(
                pred_masks,
                true_masks
            ):

                pred = pred[..., 0]
                true = true[..., 0]

                intersection = np.logical_and(
                    pred,
                    true
                ).sum()

                union = np.logical_or(
                    pred,
                    true
                ).sum()

                iou = (
                    intersection / union
                    if union > 0
                    else 1.0
                )

                results[threshold]["intersection"] += int(intersection)

                results[threshold]["union"] += int(union)

                results[threshold]["tile_ious"].append(
                    float(iou)
                )


    # --------------------------------------------------
    # PRINT SOURCE RESULTS
    # --------------------------------------------------

    print(f"\nSource: {source}")

    print("Number of tiles:", len(source_pairs))

    for threshold in thresholds:

        values = results[threshold]

        total_iou = (
            values["intersection"] / values["union"]
            if values["union"] > 0
            else 1.0
        )

        mean_tile_iou = np.mean(
            values["tile_ious"]
        )

        print(f"\nThreshold: {threshold:.2f}")

        print(
            f"Pixel-level IoU: {total_iou * 100:.2f}%"
        )

        print(
            f"Mean tile IoU:   {mean_tile_iou * 100:.2f}%"
        )


# ==================================================
# 5. COMPLETE
# ==================================================

print("\n========== VALIDATION EVALUATION COMPLETE ==========")

print("Model was not retrained.")
print("No model files were modified.")
