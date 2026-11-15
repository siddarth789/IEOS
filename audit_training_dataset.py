
import os
import random
import numpy as np
import matplotlib.pyplot as plt

from eo import data as D


# Configuration
RANDOM_SEED = 42
MAX_EXAMPLES = 12
OUTPUT_DIR = "outputs"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "training_dataset_alignment.png"
)

random.seed(RANDOM_SEED)


# Load dataset
pairs = D.find_seg_pairs()

if not pairs:
    raise RuntimeError("No segmentation pairs found.")

train_pairs, val_pairs, test_pairs = D.split_pairs(pairs)

print("Training pairs:", len(train_pairs))
print("Validation pairs:", len(val_pairs))
print("Test pairs:", len(test_pairs))


# Select examples from different source images
groups = {}

for image_path, mask_path in train_pairs:
    source = os.path.basename(image_path).split("__r")[0]
    groups.setdefault(source, []).append((image_path, mask_path))

selected = []

for source in sorted(groups):
    selected.append((source, random.choice(groups[source])))

    if len(selected) >= MAX_EXAMPLES:
        break


# Create 12 rows and 3 columns
fig, axes = plt.subplots(
    len(selected),
    3,
    figsize=(15, 4 * len(selected))
)

for i, (source, pair) in enumerate(selected):

    image_path, mask_path = pair

    image = np.asarray(D.load_image(image_path)).astype(np.float32)
    mask = np.asarray(D.load_image(mask_path)).astype(np.float32)

    # Normalize image
    if image.max() > 1:
        image /= 255.0

    image = np.clip(image, 0, 1)

    # Use first channel of mask
    if mask.ndim == 3:
        mask = mask[..., 0]

    binary_mask = (mask > 127).astype(np.uint8)

    coverage = binary_mask.mean() * 100

    # Create cyan overlay
    overlay = image.copy()

    cyan = np.zeros_like(overlay)
    cyan[..., 0] = 0
    cyan[..., 1] = 1
    cyan[..., 2] = 1

    alpha = 0.45

    overlay[binary_mask == 1] = (
        (1 - alpha) * image[binary_mask == 1]
        + alpha * cyan[binary_mask == 1]
    )

    print(
        f"{source}: "
        f"water coverage = {coverage:.2f}%"
    )

    # Column 1: Original image
    axes[i, 0].imshow(image)
    axes[i, 0].set_title(f"{source} - Original")

    # Column 2: Ground truth
    axes[i, 1].imshow(binary_mask, cmap="gray", vmin=0, vmax=1)
    axes[i, 1].set_title(f"Ground Truth - {coverage:.2f}%")

    # Column 3: Overlay
    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Ground Truth Overlay")

    for j in range(3):
        axes[i, j].axis("off")


# Save result
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches="tight")
plt.show()
plt.close(fig)

print("\nAlignment inspection saved to:", OUTPUT_FILE)
