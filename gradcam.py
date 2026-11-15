"""
gradcam.py - explain one prediction: calibrated probabilities, onboard
decision, Grad-CAM heatmap and (if available) the flood mask.

    python gradcam.py image.jpg            # saves gradcam_results/<name>_explain.png
    python gradcam.py                      # opens a file dialog

Grad-CAM is computed on the raw logit of the predicted class (cleaner
gradients than the softmax output) from the last conv block of MobileNetV2.
"""
import os
import sys
import json

import cv2
import numpy as np
import matplotlib
if len(sys.argv) > 1:
    matplotlib.use("Agg")                 # headless when an image path is given
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

from eo import config as C
from eo.decision import decide
from eo.models import load_cls, load_unet, softmax


def make_gradcam(model, batch, class_idx):
    base = next(l for l in model.layers if isinstance(l, keras.Model))
    pre, gap, head = model.get_layer("preprocess"), model.get_layer("gap"), model.get_layer("logits")
    conv_layer = base.get_layer("out_relu")
    sub = keras.Model(base.inputs, [conv_layer.output, base.output])
    z = pre(tf.convert_to_tensor(batch))
    with tf.GradientTape() as tape:
        conv, feat = sub(z, training=False)
        score = head(gap(feat))[:, class_idx]
    grads = tape.gradient(score, conv)
    if grads is None:
        raise RuntimeError("Gradients could not be computed.")
    w = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * w, axis=-1))
    return (cam / (tf.reduce_max(cam) + 1e-8)).numpy()


def pick_image():
    if len(sys.argv) > 1:
        return sys.argv[1]
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    p = filedialog.askopenfilename(title="Select a satellite image",
                                   filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")])
    root.destroy()
    return p


def main():
    cls_path = os.path.join(C.OUT_DIR, "satellite_cls.keras")
    meta_path = os.path.join(C.OUT_DIR, "cls_meta.json")
    if not (os.path.exists(cls_path) and os.path.exists(meta_path)):
        sys.exit("Run train_cls.py first.")
    meta = json.load(open(meta_path))
    classes, size, T = meta["classes"], meta["img_size"], meta["temperature"]
    model = load_cls(cls_path)

    path = pick_image()
    if not path:
        sys.exit("No image selected.")
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit("Could not read the image.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    batch = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)[None]

    probs = softmax(model.predict(batch, verbose=0)[0], T)
    top = int(np.argmax(probs))
    action, reason = decide(probs, classes=classes)
    print("\n".join(f"{c:8s}: {p*100:6.2f}%" for c, p in zip(classes, probs)))
    print(f"\nPredicted: {classes[top]} ({probs[top]*100:.1f}%)\nDecision : {action}\nReason   : {reason}")

    cam = make_gradcam(model, batch, top)
    cam_big = cv2.resize(np.uint8(255 * cam), (rgb.shape[1], rgb.shape[0]))
    heat = cv2.cvtColor(cv2.applyColorMap(cam_big, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb, 0.6, heat, 0.4, 0)

    seg_path = os.path.join(C.OUT_DIR, "water_unet.keras")
    mask = None
    if os.path.exists(seg_path):
        m = load_unet(seg_path).predict(batch, verbose=0)[0, ..., 0] > 0.5
        mask = cv2.resize(m.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    n = 4 if mask is not None else 3
    fig, ax = plt.subplots(1, n, figsize=(4.6 * n, 4.6))
    ax[0].imshow(rgb); ax[0].set_title("Input"); ax[0].axis("off")
    ax[1].imshow(overlay); ax[1].set_title(f"Grad-CAM: '{classes[top]}'"); ax[1].axis("off")
    k = 2
    if mask is not None:
        ax[2].imshow(rgb); ax[2].imshow(np.ma.masked_where(mask == 0, mask), cmap="cool", alpha=.65)
        ax[2].set_title(f"Water mask ({mask.mean()*100:.1f}% of image)"); ax[2].axis("off")
        k = 3
    ax[k].barh(classes, probs * 100, color=["#d62728" if c in C.DISASTER_CLASSES else "#7f7f7f" for c in classes])
    ax[k].set_xlim(0, 100); ax[k].invert_yaxis(); ax[k].set_xlabel("Calibrated probability (%)")
    ax[k].set_title(action)
    plt.tight_layout()
    os.makedirs("gradcam_results", exist_ok=True)
    out = os.path.join("gradcam_results", os.path.splitext(os.path.basename(path))[0] + "_explain.png")
    plt.savefig(out, dpi=130)
    print("Saved", out)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
