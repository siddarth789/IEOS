"""
prepare_flood_data.py - turn a flood dataset (large images + masks) into the
folders this project trains on.

    python prepare_flood_data.py --images PATH/to/images --masks PATH/to/masks

Each big image is cut into 224x224 tiles (size comes from eo/config.py) and every
tile is sorted by how much of it is water, using the mask:

    mostly water   (>= --flood-min, default 30%)  -> dataset/flood/            classifier "flood"
    almost no water (<= --land-max, default 2%)   -> dataset/land/flood_negatives/
                                                     (dry look-alikes, so brown soil is not "flood")
    all tiles that have water, plus the dry ones  -> dataset/flood_seg/images + masks   (segmenter)

Tile file names look like  <source>__r2c3.jpg  so that train_cls.py / train_seg.py
keep all tiles of one photo in the SAME split (otherwise neighbouring tiles leak
between train and test and the accuracy looks better than it is).

Masks: white (or any value > 127, or 1 in a 0/1 mask) = water. Use --invert if yours is the other way round.
Run it once per flood dataset you have.
"""
import os
import sys
import argparse

import cv2
import numpy as np

from eo import config as C

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def index_masks(mask_dir):
    out = {}
    for root, _, files in os.walk(mask_dir):
        for n in files:
            stem, ext = os.path.splitext(n)
            if ext.lower() in EXT:
                out[stem.lower().replace("_mask", "").replace("_label", "")] = os.path.join(root, n)
    return out


def read_image(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def read_mask(path, invert):
    m = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    b = (m > 0) if m.max() <= 1 else (m > 127)
    return (~b if invert else b).astype(np.uint8)


def save_img(path, rgb_bgr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--tile", type=int, default=C.IMG_SIZE)
    ap.add_argument("--stride", type=int, default=None, help="default = tile (no overlap)")
    ap.add_argument("--flood-min", type=float, default=0.30)
    ap.add_argument("--land-max", type=float, default=0.02)
    ap.add_argument("--max-negative-ratio", type=float, default=0.6,
                    help="dry tiles kept = ratio x number of flood tiles")
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--prefix", default="", help="added to tile names, to tell datasets apart")
    a = ap.parse_args()
    stride = a.stride or a.tile
    rng = np.random.RandomState(C.SEED)

    flood_dir = os.path.join(C.DATA_ROOT, "flood")
    neg_dir = os.path.join(C.DATA_ROOT, "land", "flood_negatives")
    seg_img = os.path.join(C.DATA_ROOT, "flood_seg", "images")
    seg_msk = os.path.join(C.DATA_ROOT, "flood_seg", "masks")

    masks = index_masks(a.masks)
    pairs = []
    for root, _, files in os.walk(a.images):
        for n in sorted(files):
            stem, ext = os.path.splitext(n)
            if ext.lower() in EXT and stem.lower() in masks:
                pairs.append((os.path.join(root, n), masks[stem.lower()], stem))
    if not pairs:
        sys.exit("No image/mask pairs matched by file name. Check --images and --masks.")
    print(f"{len(pairs)} image/mask pairs found")

    flood_tiles, dry_tiles, partial_tiles, bad = [], [], [], 0
    for ip, mp, stem in pairs:
        img, msk = read_image(ip), read_mask(mp, a.invert)
        if img is None or msk is None:
            bad += 1
            continue
        if msk.shape[:2] != img.shape[:2]:
            msk = cv2.resize(msk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = img.shape[:2]
        if min(h, w) < a.tile:                                   # small image: scale up once
            s = a.tile / min(h, w)
            img = cv2.resize(img, (int(np.ceil(w * s)), int(np.ceil(h * s))), interpolation=cv2.INTER_CUBIC)
            msk = cv2.resize(msk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            h, w = img.shape[:2]
        name = (a.prefix + stem).replace(" ", "_")
        for r in range(0, h - a.tile + 1, stride):
            for c in range(0, w - a.tile + 1, stride):
                t, m = img[r:r + a.tile, c:c + a.tile], msk[r:r + a.tile, c:c + a.tile]
                frac = float(m.mean())
                rec = (f"{name}__r{r // stride}c{c // stride}", t, m, frac)
                if frac >= a.flood_min:
                    flood_tiles.append(rec)
                elif frac <= a.land_max:
                    dry_tiles.append(rec)
                else:
                    partial_tiles.append(rec)

    keep_dry = min(len(dry_tiles), int(a.max_negative_ratio * max(len(flood_tiles), 1)))
    dry_keep = [dry_tiles[i] for i in rng.permutation(len(dry_tiles))[:keep_dry]]

    for nm, t, m, _ in flood_tiles:
        save_img(os.path.join(flood_dir, nm + ".jpg"), t)
    for nm, t, m, _ in dry_keep:
        save_img(os.path.join(neg_dir, nm + ".jpg"), t)
    for nm, t, m, _ in flood_tiles + partial_tiles + dry_keep:
        save_img(os.path.join(seg_img, nm + ".jpg"), t)
        os.makedirs(seg_msk, exist_ok=True)
        cv2.imwrite(os.path.join(seg_msk, nm + ".png"), m * 255)

    print(f"\nflood tiles           : {len(flood_tiles):6d}  -> {flood_dir}")
    print(f"dry look-alike tiles  : {len(dry_keep):6d}  -> {neg_dir}  (of {len(dry_tiles)} available)")
    print(f"partial-water tiles   : {len(partial_tiles):6d}  (segmenter only)")
    print(f"segmenter pairs       : {len(flood_tiles) + len(partial_tiles) + len(dry_keep):6d}  -> {os.path.dirname(seg_img)}")
    if bad:
        print(f"unreadable pairs skipped: {bad}")
    if len(flood_tiles) < 800:
        print("\nNote: fewer than 800 flood tiles. Add another flood dataset, or use --stride 112 "
              "to overlap tiles (more tiles, but they are correlated, so do not count them as new data).")


if __name__ == "__main__":
    main()
