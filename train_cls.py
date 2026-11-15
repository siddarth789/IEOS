
"""
train_cls.py - train the 5-class scene classifier.

    python train_cls.py [--head-epochs 10] [--fine-epochs 25]

Outputs (in outputs/): manifest.csv, satellite_cls.keras, cls_meta.json,
training_curves.png, confusion_matrix.png, reliability.png, errors/...
"""

import os
import sys
import json
import time
import shutil
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from eo import config as C
from eo import data as D
from eo import models as M


# ============================================================
# CALLBACKS: EARLY STOPPING, LEARNING RATE, LOGGING, RECOVERY
# ============================================================

def cb(tag):
    backup_dir = os.path.join(C.OUT_DIR, f"backup_{tag}")

    return [
        keras.callbacks.BackupAndRestore(
            backup_dir=backup_dir
        ),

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
            os.path.join(C.OUT_DIR, f"log_cls_{tag}.csv"),
            append=True
        ),
    ]


# ============================================================
# TRAINING CURVES
# ============================================================

def plot_curves(h, n_head):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    for a, k, t in (
        (ax[0], "loss", "Loss"),
        (ax[1], "accuracy", "Accuracy")
    ):
        a.plot(h[k], label="train")
        a.plot(h["val_" + k], label="val")
        a.axvline(n_head - 0.5, ls="--", c="gray")
        a.set_title(t + " (dashed = start of fine-tuning)")
        a.legend()

    plt.tight_layout()
    plt.savefig(
        os.path.join(C.OUT_DIR, "training_curves.png"),
        dpi=140
    )
    plt.close()


# ============================================================
# CONFUSION MATRIX
# ============================================================

def plot_confusion(cm, path):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(C.NUM_CLASSES))
    ax.set_xticklabels(C.CLASSES)

    ax.set_yticks(range(C.NUM_CLASSES))
    ax.set_yticklabels(C.CLASSES)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(C.NUM_CLASSES):
        for j in range(C.NUM_CLASSES):
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n{cmn[i, j] * 100:.0f}%",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cmn[i, j] > 0.5 else "black"
            )

    ax.set_title("Confusion matrix (test set)")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


# ============================================================
# RELIABILITY DIAGRAM
# ============================================================

def plot_reliability(probs, y, path, bins=10):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)

    edges = np.linspace(0, 1, bins + 1)
    xs, ys = [], []

    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)

        if m.sum() >= 3:
            xs.append(conf[m].mean())
            ys.append(acc[m].mean())

    plt.figure(figsize=(4.8, 4.5))
    plt.plot([0, 1], [0, 1], "--", c="gray", label="perfect")
    plt.plot(xs, ys, "o-", label="model")

    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Reliability diagram (after calibration)")

    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


# ============================================================
# SAVE MISCLASSIFIED IMAGES
# ============================================================

def dump_errors(paths, y, pred, conf):
    out = os.path.join(C.OUT_DIR, "errors")
    shutil.rmtree(out, ignore_errors=True)

    n = 0

    for p, t, q, c in zip(paths, y, pred, conf):
        if t != q:
            d = os.path.join(
                out,
                f"{C.CLASSES[t]}_as_{C.CLASSES[q]}"
            )

            os.makedirs(d, exist_ok=True)

            shutil.copy2(
                p,
                os.path.join(
                    d,
                    f"{c * 100:.0f}pct_{os.path.basename(p)}"
                )
            )

            n += 1

    print(f"{n} misclassified test images copied to {out}/")


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def main():

    # Command-line arguments
    ap = argparse.ArgumentParser()

    ap.add_argument("--head-epochs", type=int, default=10)
    ap.add_argument("--fine-epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--fine-layers", type=int, default=40)

    a = ap.parse_args()

    # Create output directory
    os.makedirs(C.OUT_DIR, exist_ok=True)

    # Reproducibility
    tf.keras.utils.set_random_seed(C.SEED)

    # --------------------------------------------------------
    # 1. SCAN DATASET
    # --------------------------------------------------------

    rows, stats = D.scan_classification()

    if not rows:
        sys.exit(
            "No images found - check CLASS_SOURCES in eo/config.py"
        )

    D.print_scan(stats, rows)

    counts = np.bincount(
        [r["label"] for r in rows],
        minlength=C.NUM_CLASSES
    )

    if (counts < 20).any():
        sys.exit(
            f"Every class needs >= 20 images, "
            f"got {dict(zip(C.CLASSES, counts.tolist()))}"
        )

    # --------------------------------------------------------
    # 2. SPLIT DATASET
    # --------------------------------------------------------

    rows = D.split_rows(rows)
    D.save_manifest(rows)

    trp, trl = D.subset(rows, "train")
    vap, val = D.subset(rows, "val")
    tep, tel = D.subset(rows, "test")

    print(
        f"\ntrain {len(trp)} | "
        f"val {len(vap)} | "
        f"test {len(tep)}"
    )

    # --------------------------------------------------------
    # 3. CLASS WEIGHTS
    # --------------------------------------------------------

    cw = compute_class_weight(
        "balanced",
        classes=np.arange(C.NUM_CLASSES),
        y=trl
    )

    cwd = {
        i: float(w)
        for i, w in enumerate(cw)
    }

    print(
        "class weights:",
        {
            C.CLASSES[i]: round(w, 2)
            for i, w in cwd.items()
        }
    )

    # --------------------------------------------------------
    # 4. CREATE DATASETS
    # --------------------------------------------------------

    train_ds = D.make_cls_ds(
        trp, trl, True, a.batch, cwd
    )

    val_ds = D.make_cls_ds(
        vap, val, False, a.batch
    )

    test_ds = D.make_cls_ds(
        tep, tel, False, a.batch
    )

    # --------------------------------------------------------
    # 5. BUILD CLASSIFIER
    # --------------------------------------------------------

    model, base = M.build_classifier()

    t0 = time.time()

    # --------------------------------------------------------
    # 6. PHASE 1: TRAIN CLASSIFICATION HEAD
    # --------------------------------------------------------

    print(
        "\n=== PHASE 1: classifier head "
        "(backbone frozen) ==="
    )

    base.trainable = not C.PRETRAINED

    M.compile_classifier(model, 1e-3)

    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=a.head_epochs,
        callbacks=cb("phase1"),
        verbose=2
    )

    # --------------------------------------------------------
    # 7. PHASE 2: FINE-TUNE BACKBONE
    # --------------------------------------------------------

    print(
        "\n=== PHASE 2: fine-tune top of backbone ==="
    )

    M.unfreeze_top(base, a.fine_layers)

    M.compile_classifier(model, 3e-5)

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=a.fine_epochs,
        callbacks=cb("phase2"),
        verbose=2
    )

    train_min = (time.time() - t0) / 60

    # --------------------------------------------------------
    # 8. COMBINE TRAINING HISTORY
    # --------------------------------------------------------

    hist = {
        k: h1.history[k] + h2.history[k]
        for k in (
            "loss",
            "val_loss",
            "accuracy",
            "val_accuracy"
        )
    }

    plot_curves(
        hist,
        len(h1.history["loss"])
    )

    # --------------------------------------------------------
    # 9. SAVE TRAINED MODEL
    # --------------------------------------------------------

    path = os.path.join(
        C.OUT_DIR,
        "satellite_cls.keras"
    )

    model.save(path)

    # --------------------------------------------------------
    # 10. CALIBRATE ON VALIDATION SET
    # --------------------------------------------------------

    T = M.fit_temperature(
        model.predict(val_ds, verbose=0),
        val
    )

    # --------------------------------------------------------
    # 11. TEST MODEL
    # --------------------------------------------------------

    logits = model.predict(
        test_ds,
        verbose=0
    )

    p_raw = M.softmax(logits)
    p_cal = M.softmax(logits, T)

    pred = p_cal.argmax(1)
    conf = p_cal.max(1)

    e_raw = M.ece(p_raw, tel)
    e_cal = M.ece(p_cal, tel)

    print(
        f"\nTemperature {T:.2f} | "
        f"ECE {e_raw:.4f} -> {e_cal:.4f}"
    )

    # --------------------------------------------------------
    # 12. CLASSIFICATION REPORT
    # --------------------------------------------------------

    rep = classification_report(
        tel,
        pred,
        target_names=C.CLASSES,
        digits=3,
        zero_division=0
    )

    repd = classification_report(
        tel,
        pred,
        target_names=C.CLASSES,
        output_dict=True,
        zero_division=0
    )

    print("\n" + rep)

    # --------------------------------------------------------
    # 13. CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        tel,
        pred,
        labels=range(C.NUM_CLASSES)
    )

    print(cm)

    plot_confusion(
        cm,
        os.path.join(
            C.OUT_DIR,
            "confusion_matrix.png"
        )
    )

    # --------------------------------------------------------
    # 14. RELIABILITY DIAGRAM
    # --------------------------------------------------------

    plot_reliability(
        p_cal,
        tel,
        os.path.join(
            C.OUT_DIR,
            "reliability.png"
        )
    )

    # --------------------------------------------------------
    # 15. SAVE MISCLASSIFIED IMAGES
    # --------------------------------------------------------

    dump_errors(
        tep,
        tel,
        pred,
        conf
    )

    # --------------------------------------------------------
    # 16. SAVE MODEL METADATA
    # --------------------------------------------------------

    meta = dict(
        classes=C.CLASSES,
        img_size=C.IMG_SIZE,
        temperature=T,
        ece_before=e_raw,
        ece_after=e_cal,
        test_accuracy=float((pred == tel).mean()),
        macro_f1=repd["macro avg"]["f1-score"],

        per_class={
            c: {
                k: repd[c][k]
                for k in (
                    "precision",
                    "recall",
                    "f1-score",
                    "support"
                )
            }
            for c in C.CLASSES
        },

        counts=dict(
            train=len(trp),
            val=len(vap),
            test=len(tep)
        ),

        class_counts=dict(
            zip(C.CLASSES, counts.tolist())
        ),

        train_minutes=train_min,
        pretrained=C.PRETRAINED
    )

    with open(
        os.path.join(C.OUT_DIR, "cls_meta.json"),
        "w"
    ) as f:
        json.dump(meta, f, indent=2)

    print(
        f"\nSaved {path} "
        f"(train time {train_min:.1f} min)"
    )


if __name__ == "__main__":
    main()
