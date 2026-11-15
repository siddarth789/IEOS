"""
evaluate.py - Complete ROMEO evaluation suite.

1. Model comparison:
   MobileNetV2 vs Colour Histogram + RandomForest
   Optional CNN from scratch

2. Robustness:
   Noise, blur, brightness, haze and JPEG compression

3. Classification:
   Accuracy, Precision, Recall, F1-score and Confusion Matrix

4. Calibration:
   Expected Calibration Error (ECE)

5. Policy sweep:
   Bandwidth vs missed disasters

6. Scene simulation:
   100%, 40% and 20% downlink budgets

Run:
python evaluate.py --small-cnn-epochs 0 --scenes 5 --robust-n 200
"""

import os
import sys
import json
import argparse

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix
)

from eo import config as C
from eo import data as D
from eo.decision import Policy, decide
from eo.models import load_cls, load_unet, softmax, ece
from eo.pipeline import OnboardPipeline, jpeg_bytes


RES = "results"

FI = C.CLASSES.index("flood")

DIS = [
    C.CLASSES.index(c)
    for c in C.DISASTER_CLASSES
]


# ============================================================
# 1. IMAGE LOADING
# ============================================================

def load_rgb(paths, size):

    out = []

    for p in paths:

        im = cv2.imdecode(
            np.fromfile(p, np.uint8),
            cv2.IMREAD_COLOR
        )

        if im is None:
            raise ValueError(f"Could not load image: {p}")

        im = cv2.cvtColor(
            im,
            cv2.COLOR_BGR2RGB
        )

        im = cv2.resize(
            im,
            (size, size),
            interpolation=cv2.INTER_AREA
        )

        out.append(im)

    return np.stack(out)


# ============================================================
# 2. CLASSIFICATION METRICS
# ============================================================

def metrics(y, pred):

    labels = range(C.NUM_CLASSES)

    prec = precision_score(
        y,
        pred,
        labels=labels,
        average=None,
        zero_division=0
    )

    rec = recall_score(
        y,
        pred,
        labels=labels,
        average=None,
        zero_division=0
    )

    f1 = f1_score(
        y,
        pred,
        labels=labels,
        average=None,
        zero_division=0
    )

    return {

        "accuracy": float(
            (y == pred).mean()
        ),

        "macro_precision": float(
            precision_score(
                y,
                pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y,
                pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y,
                pred,
                average="macro",
                zero_division=0
            )
        ),

        "precision_per_class": prec.tolist(),

        "recall_per_class": rec.tolist(),

        "f1_per_class": f1.tolist(),

        "flood_recall": float(
            rec[FI]
        ),

        "disaster_recall": (
            float(
                np.mean(
                    np.isin(
                        pred[np.isin(y, DIS)],
                        DIS
                    )
                )
            )
            if np.isin(y, DIS).any()
            else float("nan")
        )
    }


# ============================================================
# 3. COLOUR HISTOGRAM FEATURES
# ============================================================

def hist_features(imgs):

    feats = []

    for im in imgs:

        im = cv2.resize(
            im,
            (64, 64),
            interpolation=cv2.INTER_AREA
        )

        hsv = cv2.cvtColor(
            im,
            cv2.COLOR_RGB2HSV
        )

        h = cv2.calcHist(
            [hsv],
            [0, 1, 2],
            None,
            [8, 4, 4],
            [0, 180, 0, 256, 0, 256]
        ).flatten()

        h /= h.sum() + 1e-9

        g = cv2.cvtColor(
            im,
            cv2.COLOR_RGB2GRAY
        ).astype(np.float32)

        gx = cv2.Sobel(
            g,
            cv2.CV_32F,
            1,
            0
        )

        gy = cv2.Sobel(
            g,
            cv2.CV_32F,
            0,
            1
        )

        stats = np.concatenate([
            im.reshape(-1, 3).mean(0) / 255,
            im.reshape(-1, 3).std(0) / 255,
            [
                np.abs(gx).mean() / 255,
                np.abs(gy).mean() / 255
            ]
        ])

        feats.append(
            np.concatenate([h, stats])
        )

    return np.array(feats)


# ============================================================
# 4. SMALL CNN BASELINE
# ============================================================

def small_cnn(size):

    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([

        keras.Input(
            (size, size, 3)
        ),

        layers.Rescaling(1 / 255.),

        layers.Conv2D(
            32,
            3,
            activation="relu"
        ),

        layers.MaxPooling2D(),

        layers.Conv2D(
            64,
            3,
            activation="relu"
        ),

        layers.MaxPooling2D(),

        layers.Flatten(),

        layers.Dense(
            64,
            activation="relu"
        ),

        layers.Dropout(0.3),

        layers.Dense(
            C.NUM_CLASSES
        )

    ])


# ============================================================
# 5. IMAGE DEGRADATION FUNCTIONS
# ============================================================

def _noise(s):

    return lambda x: np.clip(
        x + np.random.RandomState(1).randn(*x.shape) * s,
        0,
        255
    ).astype(np.uint8)


PERTURB = {

    "clean": lambda x: x,

    "gaussian noise s=10": _noise(10),

    "gaussian noise s=25": _noise(25),

    "blur 7x7": lambda x: cv2.GaussianBlur(
        x,
        (7, 7),
        0
    ),

    "brightness -30%": lambda x: np.clip(
        x * 0.7,
        0,
        255
    ).astype(np.uint8),

    "brightness +30%": lambda x: np.clip(
        x * 1.3,
        0,
        255
    ).astype(np.uint8),

    "haze 30%": lambda x: (
        0.7 * x + 0.3 * 255
    ).astype(np.uint8),

    "JPEG q=15": lambda x: cv2.cvtColor(
        cv2.imdecode(
            cv2.imencode(
                ".jpg",
                cv2.cvtColor(
                    x,
                    cv2.COLOR_RGB2BGR
                ),
                [cv2.IMWRITE_JPEG_QUALITY, 15]
            )[1],
            cv2.IMREAD_COLOR
        ),
        cv2.COLOR_BGR2RGB
    )
}


# ============================================================
# 6. CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(y, pred):

    labels = list(range(C.NUM_CLASSES))

    cm = confusion_matrix(
        y,
        pred,
        labels=labels
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    im = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    fig.colorbar(
        im,
        ax=ax
    )

    ax.set(
        xticks=np.arange(C.NUM_CLASSES),
        yticks=np.arange(C.NUM_CLASSES),
        xticklabels=C.CLASSES,
        yticklabels=C.CLASSES,
        xlabel="Predicted label",
        ylabel="Actual label",
        title="MobileNetV2 Confusion Matrix"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=35,
        ha="right",
        rotation_mode="anchor"
    )

    threshold = (
        cm.max() / 2.0
        if cm.max() > 0
        else 0
    )

    for i in range(cm.shape[0]):

        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > threshold
                    else "black"
                )
            )

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            RES,
            "confusion_matrix.png"
        ),
        dpi=150
    )

    plt.close(fig)

    print("\nConfusion Matrix:")
    print(cm)

    return cm


# ============================================================
# 7. MAIN EVALUATION
# ============================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--small-cnn-epochs",
        type=int,
        default=6
    )

    ap.add_argument(
        "--scenes",
        type=int,
        default=20
    )

    ap.add_argument(
        "--robust-n",
        type=int,
        default=400
    )

    a = ap.parse_args()

    os.makedirs(
        RES,
        exist_ok=True
    )

    rng = np.random.RandomState(
        C.SEED
    )

    # --------------------------------------------------------
    # LOAD TRAINED MODELS
    # --------------------------------------------------------

    cls_path = os.path.join(
        C.OUT_DIR,
        "satellite_cls.keras"
    )

    if not os.path.exists(cls_path):

        sys.exit(
            "Run train_cls.py first."
        )

    with open(
        os.path.join(
            C.OUT_DIR,
            "cls_meta.json"
        ),
        encoding="utf-8"
    ) as f:

        meta = json.load(f)

    T = meta["temperature"]

    size = meta["img_size"]

    model = load_cls(
        cls_path
    )

    seg_path = os.path.join(
        C.OUT_DIR,
        "water_unet.keras"
    )

    seg = (
        load_unet(seg_path)
        if os.path.exists(seg_path)
        else None
    )

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    rows = D.load_manifest()

    trp, trl = D.subset(
        rows,
        "train"
    )

    tep, tel = D.subset(
        rows,
        "test"
    )

    Xte = load_rgb(
        tep,
        size
    )

    out = dict(
        n_test=len(tel),
        classes=C.CLASSES
    )

    def predict(X):

        return softmax(
            model.predict(
                X.astype("float32"),
                verbose=0,
                batch_size=64
            ),
            T
        )

    P = predict(Xte)

    pred = P.argmax(1)

    # --------------------------------------------------------
    # CLASSIFICATION METRICS AND CONFUSION MATRIX
    # --------------------------------------------------------

    print("\nClassification evaluation")

    cm = save_confusion_matrix(
        tel,
        pred
    )

    out["proposed_model_classification"] = {

        "precision_per_class": precision_score(
            tel,
            pred,
            labels=list(range(C.NUM_CLASSES)),
            average=None,
            zero_division=0
        ).tolist(),

        "recall_per_class": recall_score(
            tel,
            pred,
            labels=list(range(C.NUM_CLASSES)),
            average=None,
            zero_division=0
        ).tolist(),

        "f1_per_class": f1_score(
            tel,
            pred,
            labels=list(range(C.NUM_CLASSES)),
            average=None,
            zero_division=0
        ).tolist(),

        "confusion_matrix": cm.tolist()
    }

    # --------------------------------------------------------
    # 1. BASELINE COMPARISON
    # --------------------------------------------------------

    print("\n[1/5] Baselines")

    base = {

        "MobileNetV2 + calibration (proposed)":
            metrics(tel, pred)

    }

    rf_n = min(
        len(trp),
        2500
    )

    sel = rng.choice(
        len(trp),
        rf_n,
        replace=False
    )

    Xtr_rf = load_rgb(
        [trp[i] for i in sel],
        64
    )

    rf = RandomForestClassifier(
        300,
        n_jobs=-1,
        random_state=C.SEED
    ).fit(
        hist_features(Xtr_rf),
        trl[sel]
    )

    base["Colour-histogram + RandomForest"] = metrics(
        tel,
        rf.predict(
            hist_features(Xte)
        )
    )

    if a.small_cnn_epochs > 0:

        s = 96

        Xs_tr = load_rgb(
            trp,
            s
        )

        Xs_te = np.stack([
            cv2.resize(
                x,
                (s, s),
                interpolation=cv2.INTER_AREA
            )
            for x in Xte
        ])

        net = small_cnn(s)

        net.compile(
            "adam",
            __import__("tensorflow").keras.losses.SparseCategoricalCrossentropy(
                from_logits=True
            )
        )

        net.fit(
            Xs_tr.astype("float32"),
            trl,
            epochs=a.small_cnn_epochs,
            batch_size=32,
            verbose=0
        )

        base["Small CNN from scratch (mini-project model)"] = metrics(
            tel,
            net.predict(
                Xs_te.astype("float32"),
                verbose=0
            ).argmax(1)
        )

    out["baselines"] = base

    for k, v in base.items():

        print(
            f"  {k:46s} "
            f"acc {v['accuracy']:.3f} "
            f"F1 {v['macro_f1']:.3f} "
            f"flood recall {v['flood_recall']:.3f}"
        )

    # --------------------------------------------------------
    # 2. ROBUSTNESS TESTING
    # --------------------------------------------------------

    print("\n[2/5] Robustness")

    m = min(
        a.robust_n,
        len(Xte)
    )

    ridx = rng.choice(
        len(Xte),
        m,
        replace=False
    )

    rob = {}

    for name, fn in PERTURB.items():

        Xp = np.stack([
            fn(x)
            for x in Xte[ridx]
        ])

        rob[name] = metrics(
            tel[ridx],
            predict(Xp).argmax(1)
        )

        print(
            f"  {name:22s} "
            f"acc {rob[name]['accuracy']:.3f} "
            f"flood recall {rob[name]['flood_recall']:.3f}"
        )

    out["robustness"] = rob

    names = list(rob)

    fig, ax = plt.subplots(
        figsize=(8, 4)
    )

    xs = np.arange(
        len(names)
    )

    ax.bar(
        xs - .2,
        [rob[n]["accuracy"] for n in names],
        .4,
        label="accuracy"
    )

    ax.bar(
        xs + .2,
        [
            np.nan_to_num(
                rob[n]["flood_recall"]
            )
            for n in names
        ],
        .4,
        label="flood recall"
    )

    ax.set_xticks(xs)

    ax.set_xticklabels(
        names,
        rotation=35,
        ha="right",
        fontsize=8
    )

    ax.set_ylim(
        0,
        1.05
    )

    ax.legend()

    ax.set_title(
        "Robustness to onboard image degradations"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RES,
            "robustness.png"
        ),
        dpi=140
    )

    plt.close()

    # --------------------------------------------------------
    # 3. CALIBRATION AND SELECTIVE PREDICTION
    # --------------------------------------------------------

    print("\n[3/5] Calibration")

    Praw = softmax(
        model.predict(
            Xte.astype("float32"),
            verbose=0,
            batch_size=64
        ),
        1.0
    )

    out["calibration"] = dict(

        temperature=T,

        ece_raw=ece(
            Praw,
            tel
        ),

        ece_calibrated=ece(
            P,
            tel
        )
    )

    print(
        f"  ECE {out['calibration']['ece_raw']:.4f} "
        f"-> {out['calibration']['ece_calibrated']:.4f}"
    )

    conf = P.max(1)

    cov = []
    accs = []

    for q in np.linspace(
        0.0,
        0.9,
        19
    ):

        keep = conf >= np.quantile(
            conf,
            q
        )

        cov.append(
            keep.mean()
        )

        accs.append(
            (pred[keep] == tel[keep]).mean()
        )

    plt.figure(
        figsize=(5, 4)
    )

    plt.plot(
        cov,
        accs,
        "o-"
    )

    plt.xlabel(
        "Coverage (fraction answered)"
    )

    plt.ylabel(
        "Accuracy on answered"
    )

    plt.title(
        "Selective prediction"
    )

    plt.grid(
        alpha=.3
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RES,
            "selective_prediction.png"
        ),
        dpi=140
    )

    plt.close()

    # --------------------------------------------------------
    # 4. POLICY SWEEP
    # --------------------------------------------------------

    print("\n[4/5] Policy sweep")

    sweep = []

    cost = {

        "SEND_PRIORITY": 1,
        "SEND": 1,
        "COMPRESS": .25,
        "IGNORE": 0

    }

    is_dis = np.isin(
        tel,
        DIS
    )

    for thr in (
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7
    ):

        acts = [
            decide(
                p,
                Policy(disaster_prob=thr)
            )[0]
            for p in P
        ]

        bw = float(
            np.mean([
                cost[x]
                for x in acts
            ])
        )

        missed = (
            float(np.mean([
                x == "IGNORE"
                for x, d in zip(acts, is_dis)
                if d
            ]))
            if is_dis.any()
            else 0
        )

        prio = (
            float(np.mean([
                x == "SEND_PRIORITY"
                for x, d in zip(acts, is_dis)
                if d
            ]))
            if is_dis.any()
            else 0
        )

        false_alarm = float(
            np.mean([
                x == "SEND_PRIORITY"
                for x, d in zip(acts, is_dis)
                if not d
            ])
        )

        sweep.append({

            "threshold": thr,
            "bandwidth_used": bw,
            "missed_disaster": missed,
            "disaster_priority_recall": prio,
            "false_priority_rate": false_alarm

        })

        print(
            f"  thr {thr:.2f}: "
            f"bandwidth {bw*100:5.1f}% "
            f"missed {missed*100:5.2f}% "
            f"priority-recall {prio*100:5.1f}% "
            f"false-alarm {false_alarm*100:5.1f}%"
        )

    out["policy_sweep"] = sweep

    fig, ax = plt.subplots(
        1,
        2,
        figsize=(10, 4)
    )

    ax[0].plot(
        [s["threshold"] for s in sweep],
        [s["disaster_priority_recall"] for s in sweep],
        "o-",
        label="disaster sent as priority"
    )

    ax[0].plot(
        [s["threshold"] for s in sweep],
        [s["false_priority_rate"] for s in sweep],
        "s-",
        label="false priority alarms"
    )

    ax[0].set_xlabel(
        "disaster threshold"
    )

    ax[0].legend()

    ax[0].grid(
        alpha=.3
    )

    ax[1].plot(
        [s["bandwidth_used"] * 100 for s in sweep],
        [s["missed_disaster"] * 100 for s in sweep],
        "o-"
    )

    ax[1].set_xlabel(
        "bandwidth used (%)"
    )

    ax[1].set_ylabel(
        "disasters dropped (%)"
    )

    ax[1].grid(
        alpha=.3
    )

    ax[1].set_title(
        "Bandwidth vs missed disasters"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RES,
            "policy_sweep.png"
        ),
        dpi=140
    )

    plt.close()

    # --------------------------------------------------------
    # 5. SCENE-LEVEL SIMULATION
    # --------------------------------------------------------

    print("\n[5/5] Scene simulation (full pipeline)")

    pipe = OnboardPipeline(
        model,
        seg,
        T,
        Policy(),
        C.CLASSES,
        size
    )

    side = 4

    scenes = []

    for _ in range(a.scenes):

        idx = rng.choice(
            len(Xte),
            side * side,
            replace=len(Xte) < side * side
        )

        grid = np.vstack([
            np.hstack([
                Xte[idx[r * side + c]]
                for c in range(side)
            ])
            for r in range(side)
        ])

        scenes.append(
            (grid, tel[idx])
        )

    scene_res = {}

    for label, frac in (
        ("100% budget", None),
        ("40% budget", .4),
        ("20% budget", .2)
    ):

        tot = dict(
            dis=0,
            dis_full=0,
            dis_any=0,
            dis_drop=0,
            sent=0,
            raw=0,
            false_full=0,
            non=0
        )

        for grid, truth in scenes:

            raw_total = sum(
                jpeg_bytes(
                    grid[
                        r * size:(r + 1) * size,
                        c * size:(c + 1) * size
                    ],
                    C.JPEG_FULL_Q
                )
                for r in range(side)
                for c in range(side)
            )

            rep = pipe.process(
                grid,
                None if frac is None else frac * raw_total
            )

            for t in rep.tiles:

                y = truth[
                    t.row * side + t.col
                ]

                if y in DIS:

                    tot["dis"] += 1

                    tot["dis_full"] += (
                        t.delivered == "full"
                    )

                    tot["dis_any"] += (
                        t.delivered in ("full", "small")
                    )

                    tot["dis_drop"] += (
                        t.delivered in (
                            "ignored",
                            "dropped_budget"
                        )
                    )

                else:

                    tot["non"] += 1

                    tot["false_full"] += (
                        t.action == "SEND_PRIORITY"
                    )

            tot["sent"] += rep.summary["sent_bytes"]

            tot["raw"] += rep.summary["raw_bytes"]

        scene_res[label] = dict(

            bandwidth_used=(
                tot["sent"] / max(tot["raw"], 1)
            ),

            disaster_delivered_full=(
                tot["dis_full"] / max(tot["dis"], 1)
            ),

            disaster_delivered_any=(
                tot["dis_any"] / max(tot["dis"], 1)
            ),

            disaster_lost=(
                tot["dis_drop"] / max(tot["dis"], 1)
            ),

            false_priority_rate=(
                tot["false_full"] / max(tot["non"], 1)
            )
        )

        r = scene_res[label]

        print(
            f"  {label:12s} "
            f"bandwidth {r['bandwidth_used']*100:5.1f}% "
            f"| disasters full {r['disaster_delivered_full']*100:5.1f}% "
            f"| any {r['disaster_delivered_any']*100:5.1f}% "
            f"| lost {r['disaster_lost']*100:5.1f}%"
        )

    out["scene_simulation"] = scene_res

    out["pipeline_timing_ms_last_scene"] = pipe.last_timing

    if seg is not None:

        g, _ = scenes[0]

        rep = pipe.process(g)

        from eo.pipeline import render_overlay

        cv2.imwrite(
            os.path.join(
                RES,
                "example_scene.png"
            ),
            cv2.cvtColor(
                render_overlay(rep, size),
                cv2.COLOR_RGB2BGR
            )
        )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    with open(
        os.path.join(
            RES,
            "results.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            out,
            f,
            indent=2
        )

    write_report(
        out,
        meta
    )

    print(
        "\nEvaluation completed."
    )

    print(
        "Results saved in the results folder."
    )


# ============================================================
# 8. GENERATE FINAL REPORT
# ============================================================

def write_report(o, meta):

    L = [

        "# Evaluation report (auto-generated)\n",

        f"Evaluation images: **{o['n_test']}** from the manifest test split.\n",

        "## 1. Model comparison\n",

        "| Model | Accuracy | Macro-precision | Macro-recall | Macro-F1 | Flood recall | Disaster recall |",

        "|---|---:|---:|---:|---:|---:|---:|"

    ]

    for k, v in o["baselines"].items():

        L.append(
            f"| {k} | "
            f"{v['accuracy']:.3f} | "
            f"{v['macro_precision']:.3f} | "
            f"{v['macro_recall']:.3f} | "
            f"{v['macro_f1']:.3f} | "
            f"{v['flood_recall']:.3f} | "
            f"{v['disaster_recall']:.3f} |"
        )

    # Per-class metrics

    pc = o["proposed_model_classification"]

    L += [

        "\n## 1A. Proposed model: per-class metrics\n",

        "| Class | Precision | Recall | F1-score |",

        "|---|---:|---:|---:|"

    ]

    for i, name in enumerate(o["classes"]):

        L.append(
            f"| {name} | "
            f"{pc['precision_per_class'][i]:.3f} | "
            f"{pc['recall_per_class'][i]:.3f} | "
            f"{pc['f1_per_class'][i]:.3f} |"
        )

    # Confusion matrix

    L += [

        "\n## 1B. Proposed model: confusion matrix\n",

        "Rows are actual classes; columns are predicted classes.\n",

        "![confusion matrix](confusion_matrix.png)\n"

    ]

    # Robustness

    L += [

        "\n## 2. Robustness (proposed model)\n",

        "| Degradation | Accuracy | Flood recall |",

        "|---|---:|---:|"

    ]

    for k, v in o["robustness"].items():

        L.append(
            f"| {k} | "
            f"{v['accuracy']:.3f} | "
            f"{v['flood_recall']:.3f} |"
        )

    L.append(
        "\n![robustness](robustness.png)\n"
    )

    # Calibration

    c = o["calibration"]

    L += [

        "## 3. Calibration\n",

        f"Temperature {c['temperature']:.2f}; "
        f"expected calibration error "
        f"{c['ece_raw']:.4f} -> "
        f"{c['ece_calibrated']:.4f}.\n",

        "![selective](selective_prediction.png)\n"

    ]

    # Policy sweep

    L += [

        "## 4. Decision-policy sweep\n",

        "| Threshold | Bandwidth used | Disasters dropped | Disasters sent as priority | False priority alarms |",

        "|---:|---:|---:|---:|---:|"

    ]

    for item in o["policy_sweep"]:

        L.append(
            f"| {item['threshold']:.2f} | "
            f"{item['bandwidth_used']*100:.1f}% | "
            f"{item['missed_disaster']*100:.2f}% | "
            f"{item['disaster_priority_recall']*100:.1f}% | "
            f"{item['false_priority_rate']*100:.1f}% |"
        )

    L.append(
        "\n![sweep](policy_sweep.png)\n"
    )

    # Scene simulation

    L += [

        "## 5. Scene-level simulation (full pipeline, measured bytes)\n",

        "| Downlink budget | Bandwidth used | Disaster tiles delivered full-quality | Delivered in any form | Lost | False priority alarms |",

        "|---|---:|---:|---:|---:|---:|"

    ]

    for k, v in o["scene_simulation"].items():

        L.append(
            f"| {k} | "
            f"{v['bandwidth_used']*100:.1f}% | "
            f"{v['disaster_delivered_full']*100:.1f}% | "
            f"{v['disaster_delivered_any']*100:.1f}% | "
            f"{v['disaster_lost']*100:.1f}% | "
            f"{v['false_priority_rate']*100:.1f}% |"
        )

    L.append(
        "\n![scene](example_scene.png)\n"
    )

    with open(
        os.path.join(
            RES,
            "REPORT.md"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "\n".join(L)
        )


# ============================================================
# 9. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()