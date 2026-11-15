"""
run_pipeline.py - run the full onboard chain on one large scene.

    python run_pipeline.py scene.jpg --budget-kb 400 --out scene_result.png
"""
import os
import sys
import json
import argparse

import cv2

from eo import config as C
from eo.decision import Policy
from eo.models import load_cls, load_unet
from eo.pipeline import OnboardPipeline, render_overlay


def load_pipeline(policy=None):
    cls_path = os.path.join(C.OUT_DIR, "satellite_cls.keras")
    meta_path = os.path.join(C.OUT_DIR, "cls_meta.json")
    if not (os.path.exists(cls_path) and os.path.exists(meta_path)):
        sys.exit("Run train_cls.py first.")
    meta = json.load(open(meta_path))
    seg_path = os.path.join(C.OUT_DIR, "water_unet.keras")
    seg = load_unet(seg_path) if os.path.exists(seg_path) else None
    if seg is None:
        print("[info] water_unet.keras not found - flood area will not be measured.")
    return OnboardPipeline(load_cls(cls_path), seg, meta["temperature"], policy or Policy(),
                           meta["classes"], meta["img_size"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--budget-kb", type=float, default=None, help="downlink budget for this pass")
    ap.add_argument("--out", default="scene_result.png")
    a = ap.parse_args()

    bgr = cv2.imread(a.scene)
    if bgr is None:
        sys.exit("Could not read " + a.scene)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pipe = load_pipeline()
    rep = pipe.process(rgb, None if a.budget_kb is None else a.budget_kb * 1024)

    print(json.dumps(rep.summary, indent=2))
    print(f"\n{'tile':>7s} {'pred':6s} {'conf':>5s} {'action':14s} {'delivered':15s} {'bytes':>7s}")
    for t in rep.tiles:
        pos = f"({t.row},{t.col})"
        print(f"{pos:>7s} {t.pred:6s} {t.conf*100:4.0f}% {t.action:14s} {t.delivered:15s} {t.sent_bytes:7d}")
    cv2.imwrite(a.out, cv2.cvtColor(render_overlay(rep, pipe.tile), cv2.COLOR_RGB2BGR))
    print("\nOverlay saved to", a.out)


if __name__ == "__main__":
    main()
