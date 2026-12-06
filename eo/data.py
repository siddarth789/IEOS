"""
eo/data.py - dataset scanning, de-duplication, leak-free splitting and
tf.data pipelines for both the classifier and the segmenter.

Leakage control:
  * exact duplicates removed with md5
  * flood tiles grouped by source image
  * cloud tiles grouped by original satellite scene
  * unrelated images kept in independent groups
  * a group never straddles train/val/test
"""

import os
import csv
import hashlib
from collections import Counter

import cv2
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C

TF_EXT = (".jpg", ".jpeg", ".png", ".bmp")
OTHER_EXT = (".tif", ".tiff", ".webp")


def dhash(img_bgr, size=8):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(
        g, (size + 1, size),
        interpolation=cv2.INTER_AREA
    )
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return "".join("1" if b else "0" for b in bits)


def _read(path):
    raw = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    return raw, img


def _cache_png(path, img):
    cdir = os.path.join(C.OUT_DIR, "cache")
    os.makedirs(cdir, exist_ok=True)

    key = hashlib.md5(path.encode()).hexdigest()[:12]
    out = os.path.join(cdir, key + ".png")

    if not os.path.exists(out):
        cv2.imwrite(out, img)

    return out


def scan_classification():
    """Return rows and stats. Rows contain path, label and group."""

    rows, seen = [], {}
    stats = {c: Counter() for c in C.CLASSES}

    for idx, cls in enumerate(C.CLASSES):
        for folder in C.CLASS_SOURCES[cls]:

            if not os.path.isdir(folder):
                print(f"[warn] folder not found: {folder}")
                continue

            for root, _, files in os.walk(folder):
                for name in sorted(files):

                    ext = os.path.splitext(name)[1].lower()

                    if ext not in TF_EXT + OTHER_EXT:
                        continue

                    full = os.path.join(root, name)
                    raw, img = _read(full)

                    if img is None:
                        stats[cls]["unreadable"] += 1
                        continue

                    md5 = hashlib.md5(raw.tobytes()).hexdigest()

                    if md5 in seen:
                        stats[cls][
                            "conflict" if seen[md5] != idx else "duplicate"
                        ] += 1
                        continue

                    seen[md5] = idx

                    use = full

                    if ext in OTHER_EXT:
                        use = _cache_png(full, img)
                        stats[cls]["converted"] += 1

                    stem = os.path.splitext(name)[0]

                    if "__r" in stem:
                        # Flood tiles: preserve existing source-image grouping
                        group = "src:" + stem.split("__r")[0]

                    elif "-visual-" in stem:
                        # Cloud tiles: group by original satellite scene ID
                        source_id, tile_info = stem.rsplit("-visual-", 1)
                        tile_parts = tile_info.split("-")

                        if len(tile_parts) == 2 and all(
                            part.isdigit() for part in tile_parts
                        ):
                            group = "cloud-scene:" + source_id
                        else:
                            group = "img:" + os.path.abspath(full)

                    else:
                        # Other datasets: keep each image independent
                        group = "img:" + os.path.abspath(full)

                    rows.append({
                        "path": use,
                        "label": idx,
                        "group": group
                    })

                    stats[cls]["kept"] += 1

    return rows, stats


def split_rows(rows, n_splits=7):
    """Approximately 71/14/14 grouped stratified split."""

    y = np.array([r["label"] for r in rows])
    groups = np.array([r["group"] for r in rows])

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=C.SEED
    )

    fold = np.zeros(len(rows), dtype=int)

    for k, (_, te) in enumerate(
        sgkf.split(np.zeros(len(y)), y, groups)
    ):
        fold[te] = k

    for r, f in zip(rows, fold):
        r["split"] = (
            "test" if f == 0
            else "val" if f == 1
            else "train"
        )

    return rows


def save_manifest(rows, path=None):
    path = path or os.path.join(C.OUT_DIR, "manifest.csv")

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="") as f:
        w = csv.writer(f)

        w.writerow([
            "path", "label", "class", "group", "split"
        ])

        for r in rows:
            w.writerow([
                r["path"],
                r["label"],
                C.CLASSES[r["label"]],
                r["group"],
                r["split"]
            ])

    return path


def load_manifest(path=None):
    path = path or os.path.join(C.OUT_DIR, "manifest.csv")

    with open(path) as f:
        rd = csv.DictReader(f)

        return [
            dict(
                path=r["path"],
                label=int(r["label"]),
                group=r["group"],
                split=r["split"]
            )
            for r in rd
        ]


def subset(rows, split):
    sel = [r for r in rows if r["split"] == split]

    return (
        [r["path"] for r in sel],
        np.array(
            [r["label"] for r in sel],
            dtype=np.int32
        )
    )


def print_scan(stats, rows):
    print("\n" + "=" * 70)

    print(
        f"{'class':8s}{'kept':>8s}{'dupes':>8s}"
        f"{'conflict':>10s}{'unreadable':>12s}"
        f"{'converted':>11s}"
    )

    print("=" * 70)

    for c in C.CLASSES:
        s = stats[c]

        print(
            f"{c:8s}{s['kept']:8d}"
            f"{s['duplicate']:8d}"
            f"{s['conflict']:10d}"
            f"{s['unreadable']:12d}"
            f"{s['converted']:11d}"
        )

    n_groups = len({r["group"] for r in rows})

    print(
        f"TOTAL kept {len(rows)} | "
        f"near-duplicate groups {n_groups}"
    )


# ---------------------------------------------------------
# TensorFlow data pipelines
# ---------------------------------------------------------

def _tf():
    import tensorflow as tf
    return tf


def load_image(path):
    tf = _tf()

    raw = tf.io.read_file(path)

    img = tf.io.decode_image(
        raw,
        channels=3,
        expand_animations=False
    )

    img.set_shape([None, None, 3])

    img = tf.image.resize(
        img,
        (C.IMG_SIZE, C.IMG_SIZE)
    )

    return tf.cast(img, tf.float32)


def _color_aug(img):
    """Light colour augmentation; preserve important colour signals."""

    tf = _tf()

    img = tf.image.random_brightness(img, 25.0)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.85, 1.15)

    return img


def _geo_aug(stack, has_mask=False):
    """
    Apply identical geometric transformations to image and mask.

    Image resizing: bilinear interpolation.
    Mask resizing: nearest-neighbour interpolation.
    """

    tf = _tf()

    stack = tf.image.random_flip_left_right(stack)
    stack = tf.image.random_flip_up_down(stack)

    stack = tf.image.rot90(
        stack,
        k=tf.random.uniform(
            [],
            0,
            4,
            dtype=tf.int32
        )
    )

    scale = tf.random.uniform([], 0.75, 1.0)
    crop = tf.cast(scale * C.IMG_SIZE, tf.int32)

    stack = tf.image.random_crop(
        stack,
        [crop, crop, stack.shape[-1]]
    )

    if has_mask:

        img = stack[..., :3]
        mask = stack[..., 3:]

        img = tf.image.resize(
            img,
            (C.IMG_SIZE, C.IMG_SIZE),
            method="bilinear"
        )

        mask = tf.image.resize(
            mask,
            (C.IMG_SIZE, C.IMG_SIZE),
            method="nearest"
        )

        return tf.concat([img, mask], axis=-1)

    return tf.image.resize(
        stack,
        (C.IMG_SIZE, C.IMG_SIZE),
        method="bilinear"
    )


# ---------------------------------------------------------
# Classification dataset
# ---------------------------------------------------------

def make_cls_ds(
    paths,
    labels,
    training,
    batch=32,
    class_weight=None
):
    tf = _tf()

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        ds = ds.shuffle(
            len(paths),
            seed=C.SEED,
            reshuffle_each_iteration=True
        )

    cw = None if class_weight is None else tf.constant(
        [class_weight[i] for i in range(C.NUM_CLASSES)],
        tf.float32
    )

    def _map(p, y):

        img = load_image(p)

        if training:
            img = tf.clip_by_value(
                _color_aug(_geo_aug(img)),
                0.0,
                255.0
            )

        oh = tf.one_hot(y, C.NUM_CLASSES)

        if cw is not None and training:
            return img, oh, tf.gather(cw, y)

        return img, oh

    ds = ds.map(
        _map,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------
# Segmentation dataset
# ---------------------------------------------------------

def find_seg_pairs():
    pairs = []

    for img_dir, mask_dir in C.SEG_SOURCES:

        if not (
            os.path.isdir(img_dir)
            and os.path.isdir(mask_dir)
        ):
            print(
                f"[warn] segmentation pair missing: "
                f"{img_dir} / {mask_dir}"
            )
            continue

        masks = {}

        for root, _, files in os.walk(mask_dir):
            for n in files:

                stem, ext = os.path.splitext(n)

                if ext.lower() in TF_EXT:
                    masks[
                        stem.lower().replace("_mask", "")
                    ] = os.path.join(root, n)

        for root, _, files in os.walk(img_dir):
            for n in sorted(files):

                stem, ext = os.path.splitext(n)

                if (
                    ext.lower() in TF_EXT
                    and stem.lower() in masks
                ):
                    pairs.append((
                        os.path.join(root, n),
                        masks[stem.lower()]
                    ))

    return pairs


def _source(path):
    return (
        os.path.splitext(os.path.basename(path))[0]
        .split("__r")[0]
    )


def split_pairs(pairs):
    """Split by source image so related tiles stay together."""

    rng = np.random.RandomState(C.SEED)

    groups = sorted({
        _source(p[0]) for p in pairs
    })

    rng.shuffle(groups)

    n = (
        max(1, int(0.15 * len(groups)))
        if len(groups) >= 3
        else 0
    )

    te_g = set(groups[:n])
    va_g = set(groups[n:2 * n])

    te = [
        p for p in pairs
        if _source(p[0]) in te_g
    ]

    va = [
        p for p in pairs
        if _source(p[0]) in va_g
    ]

    tr = [
        p for p in pairs
        if _source(p[0]) not in te_g | va_g
    ]

    return tr, va, te


def make_seg_ds(pairs, training, batch=16):
    tf = _tf()

    imgs = [p[0] for p in pairs]
    msks = [p[1] for p in pairs]

    ds = tf.data.Dataset.from_tensor_slices(
        (imgs, msks)
    )

    if training:
        ds = ds.shuffle(
            len(pairs),
            seed=C.SEED,
            reshuffle_each_iteration=True
        )

    def _map(ip, mp):

        img = load_image(ip)

        raw = tf.io.read_file(mp)

        m = tf.io.decode_image(
            raw,
            channels=1,
            expand_animations=False
        )

        m.set_shape([None, None, 1])

        m = tf.image.resize(
            tf.cast(m, tf.float32),
            (C.IMG_SIZE, C.IMG_SIZE),
            method="nearest"
        )

        m = tf.cast(m > 127.0, tf.float32) * 255.0

        if training:

            st = _geo_aug(
                tf.concat([img, m], axis=-1),
                has_mask=True
            )

            img = st[..., :3]
            m = st[..., 3:]

            img = tf.clip_by_value(
                _color_aug(img),
                0.0,
                255.0
            )

        m = tf.cast(m > 127.0, tf.float32)

        return img, m

    ds = ds.map(
        _map,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)