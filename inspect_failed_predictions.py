import os
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
import train_seg as T
import eo.data as D
from eo.models import load_unet

# Load existing trained model. No training.
model = load_unet("outputs/water_unet.keras")

# Recreate exact test split
pairs = D.find_seg_pairs()
pairs = T.limit_source_groups(
    pairs,
    max_groups=60,
    seed=42
)

tr, va, te = D.split_pairs(pairs)

indices = [0, 32, 34, 35, 36, 37, 38, 39, 40, 41, 158, 159]

fig, axes = plt.subplots(
    len(indices), 3,
    figsize=(12, len(indices) * 3)
)

for row, idx in enumerate(indices):

    image_path, mask_path = te[idx]

    # Load original image
    image = np.array(
        Image.open(image_path).convert("RGB")
    )

    # Load ground truth
    mask = np.array(
        Image.open(mask_path).convert("L")
    )

    # Apply the same dataset preprocessing
    ds = D.make_seg_ds([te[idx]], False, 1)
    x, y = next(iter(ds))

    # Predict using existing model
    pred = model.predict(x, verbose=0)[0, :, :, 0]

    binary_pred = pred >= 0.5

    print(
        f"Test {idx}: "
        f"GT={np.mean(mask >= 127):.3f}, "
        f"Prediction={np.mean(binary_pred):.3f}, "
        f"Mean probability={np.mean(pred):.3f}"
    )

    # Display
    axes[row, 0].imshow(image)
    axes[row, 0].set_title(f"Test {idx} - Original")

    axes[row, 1].imshow(mask, cmap="gray")
    axes[row, 1].set_title("Ground Truth")

    axes[row, 2].imshow(image)
    axes[row, 2].imshow(
        binary_pred,
        cmap="Reds",
        alpha=0.5,
        interpolation="nearest"
    )
    axes[row, 2].set_title("Model Prediction")

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()

os.makedirs("outputs", exist_ok=True)

plt.savefig(
    "outputs/failed_prediction_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

print("\nSaved: outputs/failed_prediction_comparison.png")