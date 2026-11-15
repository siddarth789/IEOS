import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import train_seg as T
import eo.data as D

# Recreate the exact test split
pairs = D.find_seg_pairs()
pairs = T.limit_source_groups(
    pairs,
    max_groups=60,
    seed=42
)

tr, va, te = D.split_pairs(pairs)

# Failed test image indices
indices = [0, 32, 34, 35, 36, 37, 38, 39, 40, 41, 158, 159]

fig, axes = plt.subplots(
    len(indices), 3,
    figsize=(12, len(indices) * 3)
)

for row, idx in enumerate(indices):

    if idx >= len(te):
        continue

    image_path, mask_path = te[idx]

    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))

    axes[row, 0].imshow(image)
    axes[row, 0].set_title(f"Test {idx} - Original Image")

    axes[row, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[row, 1].set_title("Ground Truth Mask")

    axes[row, 2].imshow(image)
    axes[row, 2].imshow(mask, cmap="jet", alpha=0.4)
    axes[row, 2].set_title("Ground Truth Overlay")

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()

os.makedirs("outputs", exist_ok=True)

plt.savefig(
    "outputs/failed_pair_inspection.png",
    dpi=150,
    bbox_inches="tight"
)

print("Saved: outputs/failed_pair_inspection.png")