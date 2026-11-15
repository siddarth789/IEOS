
import os
import numpy as np
import tensorflow as tf

import train_seg as T
import eo.data as D
from eo.models import load_unet


# Recreate the exact dataset split
pairs = D.find_seg_pairs()

pairs = T.limit_source_groups(
    pairs,
    max_groups=60,
    seed=42
)

tr, va, te = D.split_pairs(pairs)

# Load existing model. No training.
model = load_unet("outputs/water_unet.keras")


def inspect_split(name, split_pairs):

    print(f"\n{'=' * 60}")
    print(name)
    print(f"{'=' * 60}")

    ds = D.make_seg_ds(
        split_pairs,
        training=False,
        batch=4
    )

    empty_predictions = []
    empty_sources = []

    image_index = 0

    for images, masks in ds:

        predictions = model.predict(
            images,
            verbose=0
        )

        true_masks = masks.numpy() > 0.5
        pred_masks = predictions > 0.5

        for i in range(len(images)):

            true = true_masks[i, ..., 0]
            pred = pred_masks[i, ..., 0]

            # Only inspect empty ground-truth masks
            if true.sum() == 0:

                predicted_fraction = float(pred.mean())

                empty_predictions.append(
                    predicted_fraction
                )

                source = os.path.basename(
                    split_pairs[image_index][0]
                ).split("__r")[0]

                empty_sources.append(source)

            image_index += 1

    if not empty_predictions:
        print("No empty-mask images found.")
        return

    values = np.array(empty_predictions)

    print("Empty-mask images:", len(values))
    print("Mean predicted flood area:", round(float(values.mean()), 4))
    print("Median predicted flood area:", round(float(np.median(values)), 4))
    print("Maximum predicted flood area:", round(float(values.max()), 4))

    print(
        "Images with >50% predicted flood:",
        int((values > 0.5).sum())
    )

    print(
        "Images with >90% predicted flood:",
        int((values > 0.9).sum())
    )

    print("\nPer-source results:")

    for source in sorted(set(empty_sources)):

        source_values = [
            values[i]
            for i in range(len(values))
            if empty_sources[i] == source
        ]

        print(
            f"{source:25s} "
            f"empty={len(source_values):3d} "
            f"mean_prediction={np.mean(source_values):.4f}"
        )


# Evaluate all splits without augmentation
inspect_split("TRAINING", tr)
inspect_split("VALIDATION", va)
inspect_split("TESTING", te)

print("\nDiagnostic completed. Model weights were not modified.")
