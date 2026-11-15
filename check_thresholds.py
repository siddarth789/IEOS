
import numpy as np
import tensorflow as tf

from eo import config as C
from eo import data as D
from eo import models as M
import train_seg

# Load the same limited dataset used for segmentation training
pairs = train_seg.limit_source_groups(
    D.find_seg_pairs(), 60, C.SEED
)

train_pairs, val_pairs, test_pairs = D.split_pairs(pairs)

print("Validation images:", len(val_pairs))

# Load validation dataset
val_ds = D.make_seg_ds(val_pairs, False, 4)

# Load trained model
model = M.keras.models.load_model(
    C.OUT_DIR + "/water_unet.keras",
    compile=False
)

# Collect actual masks and predicted probabilities
actual_masks = []
predicted_probs = []

for images, masks in val_ds:
    predictions = model.predict(images, verbose=0)

    actual_masks.append(masks.numpy())
    predicted_probs.append(predictions)

y_true = np.concatenate(actual_masks, axis=0) > 0.5
y_prob = np.concatenate(predicted_probs, axis=0)

print("\nTHRESHOLD COMPARISON")
print("-" * 65)
print(f"{'Threshold':<12}{'Precision':<12}{'Recall':<12}{'IoU':<12}{'Dice':<12}")

for threshold in [0.65, 0.68, 0.70, 0.72, 0.75, 0.78, 0.80, 0.82, 0.85]:

    y_pred = y_prob >= threshold

    tp = np.sum(y_true & y_pred)
    fp = np.sum(~y_true & y_pred)
    fn = np.sum(y_true & ~y_pred)

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    iou = tp / (tp + fp + fn + 1e-7)
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)

    print(
        f"{threshold:<12.2f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{iou:<12.4f}"
        f"{dice:<12.4f}"
    )

print("\nThreshold evaluation completed.")
