
import numpy as np

from eo import data as D

pairs = D.find_seg_pairs()

# Inspect the first five mask files
for image_path, mask_path in pairs[:5]:

    mask = D.load_image(mask_path).numpy()

    if mask.ndim == 3:
        mask = mask[..., 0]

    print("\nMask:", mask_path)
    print("Unique values:", np.unique(mask)[:20])
    print("Minimum:", mask.min())
    print("Maximum:", mask.max())

    print("Pixels > 0.5 (%):",
          np.mean(mask > 0.5) * 100)

    print("Pixels <= 0.5 (%):",
          np.mean(mask <= 0.5) * 100)
