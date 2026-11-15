
import os
import numpy as np
import matplotlib.pyplot as plt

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
# 2. RECREATE EXACT VALIDATION SPLIT
# ==================================================

pairs = D.find_seg_pairs()

pairs = limit_source_groups(
    pairs,
    max_groups=60,
    seed=C.SEED
)

_, validation_pairs, _ = D.split_pairs(pairs)

print("\nValidation tiles:", len(validation_pairs))


# ==================================================
# 3. SELECT WEAK VALIDATION SOURCES
# ==================================================

weak_sources = [
    "kaggle_flood1017",
    "kaggle_flood1028"
]

selected = [
    p for p in validation_pairs
    if D._source(p[0]) in weak_sources
]

if not selected:
    raise RuntimeError(
        "No matching validation tiles found."
    )

print("Selected diagnostic tiles:", len(selected))


# ==================================================
# 4. CREATE SIX-COLUMN VISUALIZATION
# ==================================================

os.makedirs(C.OUT_DIR, exist_ok=True)

fig, axes = plt.subplots(
    len(selected),
    6,
    figsize=(20, 3.8 * len(selected))
)

axes = np.asarray(axes).reshape(
    len(selected),
    6
)


# ==================================================
# 5. GENERATE PREDICTIONS AND DIAGNOSTICS
# ==================================================

for i, (image_path, mask_path) in enumerate(selected):

    image = D.load_image(image_path).numpy()

    # Display normalization only
    display_image = np.clip(
        image / 255.0,
        0.0,
        1.0
    )

    # Load ground truth
    true_mask = D.load_image(mask_path).numpy()

    if true_mask.ndim == 3:
        true_mask = true_mask[..., 0]

    true_mask = true_mask > 0.5

    # Model prediction
    prediction = model.predict(
        np.expand_dims(image, axis=0),
        verbose=0
    )[0, ..., 0]

    # Binary predictions
    pred_050 = prediction >= 0.50
    pred_075 = prediction >= 0.75

    # Water coverage
    actual_water = np.mean(true_mask) * 100
    predicted_050 = np.mean(pred_050) * 100
    predicted_075 = np.mean(pred_075) * 100

    # ----------------------------------------------
    # COLUMN 1: INPUT IMAGE
    # ----------------------------------------------

    axes[i, 0].imshow(display_image)

    axes[i, 0].set_title("Input image")

    # ----------------------------------------------
    # COLUMN 2: GROUND TRUTH
    # ----------------------------------------------

    axes[i, 1].imshow(
        true_mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 1].set_title(
        f"Ground truth\nWater: {actual_water:.2f}%"
    )

    # ----------------------------------------------
    # COLUMN 3: PREDICTION 0.50
    # ----------------------------------------------

    axes[i, 2].imshow(
        pred_050,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 2].set_title(
        f"Prediction 0.50\nWater: {predicted_050:.2f}%"
    )

    # ----------------------------------------------
    # COLUMN 4: PREDICTION 0.75
    # ----------------------------------------------

    axes[i, 3].imshow(
        pred_075,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 3].set_title(
        f"Prediction 0.75\nWater: {predicted_075:.2f}%"
    )

    # ----------------------------------------------
    # COLUMN 5: PROBABILITY HEATMAP
    # ----------------------------------------------

    axes[i, 4].imshow(
        prediction,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[i, 4].set_title(
        "Probability heatmap"
    )

    # ----------------------------------------------
    # COLUMN 6: PREDICTION OVERLAY
    # ----------------------------------------------

    axes[i, 5].imshow(display_image)

    axes[i, 5].imshow(
        prediction,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )

    axes[i, 5].set_title(
        "Prediction overlay"
    )

    # Remove axes
    for ax in axes[i]:
        ax.axis("off")

    # ----------------------------------------------
    # PRINT DIAGNOSTIC INFORMATION
    # ----------------------------------------------

    print("\nSource:", D._source(image_path))
    print("Tile:", os.path.basename(image_path))

    print(f"Actual water:      {actual_water:.2f}%")
    print(f"Predicted at 0.50: {predicted_050:.2f}%")
    print(f"Predicted at 0.75: {predicted_075:.2f}%")

    print(
        f"Mean probability:  {np.mean(prediction):.4f}"
    )

    print(
        f"Max probability:   {np.max(prediction):.4f}"
    )


# ==================================================
# 6. SAVE DIAGNOSTIC IMAGE
# ==================================================

plt.tight_layout()

output_path = os.path.join(
    C.OUT_DIR,
    "validation_probability_diagnostics.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\n========== DIAGNOSTICS COMPLETE ==========")

print("Saved:", output_path)

print("Model retrained: NO")
print("Model files modified: NO")
