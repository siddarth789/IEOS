"""
train_seg.py - ROMEO flood/water segmentation training and diagnostics.

Architecture: U-Net with MobileNetV2 encoder.

Default:
    python train_seg.py

Explicit training:
    python train_seg.py --train --head-epochs 2 --fine-epochs 2 --batch 4

Outputs:
    outputs/seg_meta.json
    outputs/seg_examples.png
    outputs/seg_per_image_metrics.csv
"""

import os
import sys
import json
import csv
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras

from eo import config as C
from eo import data as D
from eo import models as M


# ==================================================
# 1. LIMIT SOURCE GROUPS
# ==================================================

def limit_source_groups(pairs, max_groups, seed):
    """Keep all tiles from selected original source images."""

    groups = {}

    for pair in pairs:
        filename = os.path.basename(pair[0])
        source_id = filename.split("__r")[0]
        groups.setdefault(source_id, []).append(pair)

    source_ids = sorted(groups)

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        source_ids,
        size=min(max_groups, len(source_ids)),
        replace=False
    )

    selected_pairs = []

    for source_id in selected:
        selected_pairs.extend(groups[source_id])

    return selected_pairs


# ==================================================
# 2. METRIC HELPERS
# ==================================================

def safe_mean(values):
    return float(np.mean(values)) if len(values) else None


def safe_corr(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None

    value = float(np.corrcoef(a, b)[0, 1])

    return value if np.isfinite(value) else None


def calculate_mask_metrics(pred, true):
    """Calculate metrics for one binary prediction/ground-truth mask."""

    pred = np.asarray(pred, dtype=bool)
    true = np.asarray(true, dtype=bool)

    intersection = int(
        np.logical_and(pred, true).sum()
    )

    union = int(
        np.logical_or(pred, true).sum()
    )

    pred_sum = int(pred.sum())
    true_sum = int(true.sum())

    iou = intersection / union if union else 1.0

    denominator = pred_sum + true_sum

    dice = (
        2.0 * intersection / denominator
        if denominator else 1.0
    )

    return {
        "iou": float(iou),
        "dice": float(dice),
        "intersection": intersection,
        "union": union,
        "predicted_water_pixels": pred_sum,
        "actual_water_pixels": true_sum,
        "predicted_water_fraction": float(pred.mean()),
        "actual_water_fraction": float(true.mean()),
        "is_empty_ground_truth": bool(true_sum == 0),
        "false_positive_pixels": int(
            np.logical_and(pred, ~true).sum()
        ),
        "false_negative_pixels": int(
            np.logical_and(~pred, true).sum()
        )
    }


# ==================================================
# 3. EVALUATION
# ==================================================

def evaluate(model, ds, threshold=0.5, csv_path=None):
    """
    Evaluate masks using:
    - Mean per-image IoU and Dice
    - Global pixel IoU and Dice
    - Water-only metrics
    - Empty-mask false-positive statistics
    - Water-area error and correlation
    """

    per_image = []

    total_intersection = 0
    total_union = 0
    total_predicted_pixels = 0
    total_actual_pixels = 0
    total_pixels = 0

    for batch_x, batch_y in ds:

        probabilities = model.predict(
            batch_x,
            verbose=0
        )

        truth_batch = (
            batch_y.numpy()
            if hasattr(batch_y, "numpy")
            else np.asarray(batch_y)
        )

        if probabilities.ndim != 4 or truth_batch.ndim != 4:
            raise ValueError(
                "Expected prediction and mask shapes "
                "(batch, height, width, channels)."
            )

        if probabilities.shape != truth_batch.shape:
            raise ValueError(
                f"Prediction/mask shape mismatch: "
                f"{probabilities.shape} vs {truth_batch.shape}"
            )

        predicted_batch = (
            probabilities[..., 0] >= threshold
        )

        true_batch = (
            truth_batch[..., 0] >= 0.5
        )

        for pred, true in zip(
            predicted_batch,
            true_batch
        ):

            item = calculate_mask_metrics(
                pred,
                true
            )

            item["image_index"] = len(per_image)
            item["threshold"] = float(threshold)

            per_image.append(item)

            total_intersection += item["intersection"]
            total_union += item["union"]

            total_predicted_pixels += (
                item["predicted_water_pixels"]
            )

            total_actual_pixels += (
                item["actual_water_pixels"]
            )

            total_pixels += int(true.size)

    if not per_image:
        raise ValueError(
            "Evaluation dataset is empty."
        )

    all_ious = [
        x["iou"] for x in per_image
    ]

    all_dices = [
        x["dice"] for x in per_image
    ]

    water_items = [
        x for x in per_image
        if not x["is_empty_ground_truth"]
    ]

    empty_items = [
        x for x in per_image
        if x["is_empty_ground_truth"]
    ]

    predicted_areas = [
        x["predicted_water_fraction"]
        for x in per_image
    ]

    actual_areas = [
        x["actual_water_fraction"]
        for x in per_image
    ]

    global_iou = (
        total_intersection / total_union
        if total_union > 0 else 1.0
    )

    global_dice_denominator = (
        total_predicted_pixels + total_actual_pixels
    )

    global_dice = (
        2.0 * total_intersection / global_dice_denominator
        if global_dice_denominator > 0 else 1.0
    )

    empty_false_positive_rates = [
        x["predicted_water_fraction"]
        for x in empty_items
    ]

    empty_any_false_positive = [
        x["predicted_water_pixels"] > 0
        for x in empty_items
    ]

    results = {

        "threshold": float(threshold),

        "aggregation_note": (
            "Mean per-image metrics average each tile equally. "
            "Global pixel metrics pool all pixels."
        ),

        "mean_per_image_iou": safe_mean(all_ious),

        "mean_per_image_dice": safe_mean(all_dices),

        "global_pixel_iou": float(global_iou),

        "global_pixel_dice": float(global_dice),

        "water_only_mean_iou": safe_mean([
            x["iou"] for x in water_items
        ]),

        "water_only_mean_dice": safe_mean([
            x["dice"] for x in water_items
        ]),

        "area_mae_fraction": float(
            np.mean(
                np.abs(
                    np.asarray(predicted_areas)
                    - np.asarray(actual_areas)
                )
            )
        ),

        "area_correlation": safe_corr(
            predicted_areas,
            actual_areas
        ),

        "mean_predicted_water_fraction": float(
            np.mean(predicted_areas)
        ),

        "mean_actual_water_fraction": float(
            np.mean(actual_areas)
        ),

        "test_images": len(per_image),

        "images_with_water": len(water_items),

        "empty_mask_images": len(empty_items),

        "empty_mask_false_positive_image_rate": (
            float(np.mean(empty_any_false_positive))
            if empty_items else None
        ),

        "empty_mask_mean_predicted_water_fraction": (
            safe_mean(empty_false_positive_rates)
            if empty_items else None
        ),

        "total_pixels_evaluated": int(total_pixels)
    }

    if csv_path:

        os.makedirs(
            os.path.dirname(csv_path),
            exist_ok=True
        )

        fieldnames = list(per_image[0].keys())

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(per_image)

    return results


# ==================================================
# 4. VISUALIZATION
# ==================================================

def to_display_rgb(image):

    image = (
        image.numpy()
        if hasattr(image, "numpy")
        else np.asarray(image)
    )

    image = image.astype(np.float32)

    if image.max() > 1.5:
        image = image / 255.0

    return np.clip(
        image,
        0.0,
        1.0
    )


def save_grid(model, ds, path, n=6, threshold=0.5):

    x, y = next(iter(ds))

    probabilities = model.predict(
        x,
        verbose=0
    )

    n = min(n, len(x))

    print("\n========== SEGMENTATION DIAGNOSTICS ==========")
    print(f"Threshold: {threshold:.2f}")

    fig, axes = plt.subplots(
        5,
        n,
        figsize=(3.0 * n, 13),
        squeeze=False
    )

    for i in range(n):

        image = to_display_rgb(x[i])

        truth = (
            y[i, ..., 0].numpy() >= 0.5
        )

        probability = probabilities[i, ..., 0]

        predicted = probability >= threshold

        item = calculate_mask_metrics(
            predicted,
            truth
        )

        print(
            f"Tile {i + 1}: "
            f"actual={item['actual_water_fraction'] * 100:.2f}% | "
            f"predicted={item['predicted_water_fraction'] * 100:.2f}% | "
            f"IoU={item['iou'] * 100:.2f}% | "
            f"false-positive-pixels={item['false_positive_pixels']}"
        )

        # Cyan overlay for predicted water.

        overlay = image.copy()

        cyan = np.zeros_like(overlay)

        cyan[..., 1] = 1.0
        cyan[..., 2] = 1.0

        alpha = 0.42

        overlay[predicted] = (
            (1.0 - alpha) * overlay[predicted]
            + alpha * cyan[predicted]
        )

        axes[0, i].imshow(image)

        axes[1, i].imshow(
            truth,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[2, i].imshow(
            predicted,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[3, i].imshow(
            probability,
            cmap="viridis",
            vmin=0,
            vmax=1
        )

        axes[4, i].imshow(overlay)

        axes[0, i].set_title("Input", fontsize=9)

        axes[1, i].set_title(
            "Ground truth",
            fontsize=9
        )

        axes[2, i].set_title(
            f"Prediction >= {threshold:.2f}",
            fontsize=9
        )

        axes[3, i].set_title(
            "Probability map",
            fontsize=9
        )

        axes[4, i].set_title(
            "Predicted overlay",
            fontsize=9
        )

        for row in range(5):
            axes[row, i].axis("off")

    row_labels = [
        "Input image",
        "Ground truth mask",
        "Predicted binary mask",
        "Prediction probability",
        "Overlay"
    ]

    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(
            label,
            fontsize=9
        )

    plt.tight_layout()

    os.makedirs(
        os.path.dirname(path),
        exist_ok=True
    )

    plt.savefig(
        path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Visualization saved:", path)


# ==================================================
# 5. DATASET PREPARATION
# ==================================================

def prepare_datasets(batch_size):

    pairs = D.find_seg_pairs()

    if len(pairs) < 20:
        raise RuntimeError(
            f"Found only {len(pairs)} image-mask pairs. "
            "Check SEG_SOURCES in eo/config.py"
        )

    print(
        "Available image-mask pairs:",
        len(pairs)
    )

    pairs = limit_source_groups(
        pairs,
        max_groups=60,
        seed=C.SEED
    )

    print(
        "Selected pairs:",
        len(pairs)
    )

    train_pairs, val_pairs, test_pairs = (
        D.split_pairs(pairs)
    )

    print(
        f"Train: {len(train_pairs)} | "
        f"Validation: {len(val_pairs)} | "
        f"Test: {len(test_pairs)}"
    )

    if min(
        len(train_pairs),
        len(val_pairs),
        len(test_pairs)
    ) == 0:

        raise RuntimeError(
            "One of the dataset splits is empty."
        )

    train_ds = D.make_seg_ds(
        train_pairs,
        True,
        batch_size
    )

    val_ds = D.make_seg_ds(
        val_pairs,
        False,
        batch_size
    )

    test_ds = D.make_seg_ds(
        test_pairs,
        False,
        batch_size
    )

    return (
        train_pairs,
        val_pairs,
        test_pairs,
        train_ds,
        val_ds,
        test_ds
    )


# ==================================================
# 6. TRAINING
# ==================================================

def train_model(
    train_ds,
    val_ds,
    head_epochs,
    fine_epochs
):

    print("\nBuilding U-Net...")

    model, encoder = M.build_unet()

    def callbacks(tag):

        return [

            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True
            ),

            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-7
            ),

            keras.callbacks.CSVLogger(
                os.path.join(
                    C.OUT_DIR,
                    f"log_seg_{tag}.csv"
                )
            )
        ]

    print("\n=== PHASE 1: DECODER TRAINING ===")

    encoder.trainable = not C.PRETRAINED

    M.compile_unet(
        model,
        1e-3
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        callbacks=callbacks("phase1"),
        verbose=2
    )

    print("\n=== PHASE 2: FINE-TUNING ===")

    encoder.trainable = True

    if C.PRETRAINED:

        for layer in encoder.layers:

            if isinstance(
                layer,
                keras.layers.BatchNormalization
            ):

                layer.trainable = False

    M.compile_unet(
        model,
        1e-4
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=fine_epochs,
        callbacks=callbacks("phase2"),
        verbose=2
    )

    return model


# ==================================================
# 7. MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="ROMEO segmentation training and diagnostics"
    )

    parser.add_argument(
        "--train",
        action="store_true",
        help="Explicitly train and overwrite the segmentation model"
    )

    parser.add_argument(
        "--head-epochs",
        type=int,
        default=2
    )

    parser.add_argument(
        "--fine-epochs",
        type=int,
        default=2
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=4
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--visual-count",
        type=int,
        default=6
    )

    args = parser.parse_args()

    if not 0.0 < args.threshold < 1.0:
        parser.error(
            "--threshold must be between 0 and 1"
        )

    os.makedirs(
        C.OUT_DIR,
        exist_ok=True
    )

    tf.keras.utils.set_random_seed(C.SEED)

    (
        train_pairs,
        val_pairs,
        test_pairs,
        train_ds,
        val_ds,
        test_ds
    ) = prepare_datasets(args.batch)

    model_path = os.path.join(
        C.OUT_DIR,
        "water_unet.keras"
    )

    if args.train:

        # Preserve the existing model before retraining.

        if os.path.exists(model_path):

            backup_path = os.path.join(
                C.OUT_DIR,
                "water_unet_before_retrain.keras"
            )

            if not os.path.exists(backup_path):

                import shutil

                shutil.copy2(
                    model_path,
                    backup_path
                )

                print(
                    "Previous model backup:",
                    backup_path
                )

        model = train_model(
            train_ds,
            val_ds,
            args.head_epochs,
            args.fine_epochs
        )

        model.save(model_path)

        print(
            "\nNew model saved:",
            model_path
        )

    else:

        # Default: diagnostics only.

        if not os.path.exists(model_path):

            sys.exit(
                f"Existing model not found: {model_path}\n"
                "Use --train only if you explicitly intend to train."
            )

        print(
            "\nDIAGNOSTICS ONLY: loading existing segmentation model."
        )

        print(
            "No training will be performed."
        )

        model = M.load_unet(model_path)

    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------

    print("\n=== SEGMENTATION TEST RESULTS ===")

    metrics_csv = os.path.join(
        C.OUT_DIR,
        "seg_per_image_metrics.csv"
    )

    results = evaluate(
        model,
        test_ds,
        threshold=args.threshold,
        csv_path=metrics_csv
    )

    results.update({

        "train_pairs": len(train_pairs),

        "validation_pairs": len(val_pairs),

        "test_pairs": len(test_pairs),

        "source_groups_limit": 60,

        "model_path": model_path,

        "training_performed_this_run": bool(args.train)

    })

    print(
        json.dumps(
            results,
            indent=2
        )
    )

    # --------------------------------------------------
    # VISUALIZATION
    # --------------------------------------------------

    grid_path = os.path.join(
        C.OUT_DIR,
        "seg_examples.png"
    )

    save_grid(
        model,
        test_ds,
        grid_path,
        n=args.visual_count,
        threshold=args.threshold
    )

    # --------------------------------------------------
    # SAVE METADATA
    # --------------------------------------------------

    metadata_path = os.path.join(
        C.OUT_DIR,
        "seg_meta.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=2
        )

    print("\nGenerated diagnostic files:")

    print(metadata_path)
    print(grid_path)
    print(metrics_csv)

    print(
        "\nExisting model preserved:",
        model_path
    )


# ==================================================
# 8. ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()