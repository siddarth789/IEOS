"""
make_synthetic.py - tiny fake dataset in the SAME folder layout as the real
one, used only to smoke-test the code (not to measure accuracy).

    EO_DATA_ROOT=/tmp/syn python make_synthetic.py --n 60
"""
import os
import argparse

import cv2
import numpy as np

ROOT = os.environ.get("EO_DATA_ROOT", "dataset")
rng = np.random.RandomState(0)


def blob_mask(h, w, n=3):
    m = np.zeros((h, w), np.uint8)
    for _ in range(n):
        c = (int(rng.randint(0, w)), int(rng.randint(0, h)))
        ax = (int(rng.randint(w // 8, w // 3)), int(rng.randint(h // 8, h // 3)))
        cv2.ellipse(m, c, ax, int(rng.randint(0, 180)), 0, 360, 255, -1)
    return m


def noise(h, w, base, amp=18):
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    img += rng.randn(h, w, 3) * amp
    return img


def make(kind, s=256):
    if kind == "fire":
        img = noise(s, s, (40, 50, 45))
        m = blob_mask(s, s, 2)
        img[m > 0] = (230, 90, 20)
        img[m > 0] += rng.randn(int((m > 0).sum()), 3) * 20
        return img, None
    if kind == "flood":
        img = noise(s, s, (70, 120, 60))
        m = blob_mask(s, s, 4)
        img[m > 0] = (125, 90, 55)
        return img, m
    if kind == "water":
        img = noise(s, s, (90, 110, 80))
        m = blob_mask(s, s, 3)
        img[m > 0] = (30, 70, 150)
        return img, m
    if kind == "cloud":
        img = noise(s, s, (225, 228, 232), 12)
        return img, None
    img = noise(s, s, (110, 105, 70), 25)                   # land
    return img, None


def save(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    d = lambda *p: os.path.join(ROOT, *p)
    layout = {
        "fire": d("fire", "fire_dataset", "fire_images"),
        "flood": d("flood"),
        "water": d("water", "Water Bodies Dataset", "Images"),
        "cloud": d("cloud", "Dataset", "cloudDataset", "cloud"),
        "land": d("land", "Remote Sensing Data.v2i.yolov8", "train", "images"),
    }
    masks_dir = d("water", "Water Bodies Dataset", "Masks")
    os.makedirs(masks_dir, exist_ok=True)
    for k, folder in layout.items():
        for i in range(a.n):
            img, m = make(k)
            save(os.path.join(folder, f"{k}_{i}.jpg"), img)
            if k == "water":
                cv2.imwrite(os.path.join(masks_dir, f"{k}_{i}.jpg"), m)
    print("synthetic dataset written to", ROOT)


if __name__ == "__main__":
    main()
