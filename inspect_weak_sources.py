import os
import numpy as np
import matplotlib.pyplot as plt

from eo import config as C
from eo import data as D
from eo import models as M
from train_seg import limit_source_groups


# Load existing model
model = M.load_unet(
    os.path.join(C.OUT_DIR, "water_unet.keras")
)

# Recreate test split
pairs = limit_source_groups(
    D.find_seg_pairs(),
    max_groups=60,
    seed=C.SEED
)

_, _, test_pairs = D.split_pairs(pairs)

weak_sources = [
    "kaggle_flood1071",
    "kaggle_flood3082"
]

selected = [
    p for p in test_pairs
    if D._source(p[0]) in weak_sources
]

# Create visualization
fig, axes = plt.subplots(
    len(selected), 4,
    figsize=(14, 3 * len(selected))
)

for i, pair in enumerate(selected):

    ds = D.make_seg_ds(
        [pair],
        training=False,
        batch=1
    )

    x, y = next(iter(ds))

    prediction = model.predict(x, verbose=0)[0, ..., 0]

    image = np.clip(x[0].numpy() / 255.0, 0, 1)
    actual = y[0, ..., 0].numpy()
    pred_50 = prediction >= 0.50
    pred_75 = prediction >= 0.75

    axes[i, 0].imshow(image)
    axes[i, 1].imshow(actual, cmap="gray", vmin=0, vmax=1)
    axes[i, 2].imshow(pred_50, cmap="gray", vmin=0, vmax=1)
    axes[i, 3].imshow(pred_75, cmap="gray", vmin=0, vmax=1)

    source = D._source(pair[0])
    tile = os.path.basename(pair[0])

    axes[i, 0].set_ylabel(
        f"{source}\n{tile}",
        fontsize=8
    )

    for j in range(4):
        axes[i, j].axis("off")

axes[0, 0].set_title("Input Image")
axes[0, 1].set_title("Ground Truth")
axes[0, 2].set_title("Prediction 0.50")
axes[0, 3].set_title("Prediction 0.75")

plt.tight_layout()

output = os.path.join(
    C.OUT_DIR,
    "weak_source_diagnostics.png"
)

plt.savefig(output, dpi=150)
plt.close()

print("Diagnostic image saved:", output)