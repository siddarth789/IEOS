"""
export_edge.py - convert both models to TensorFlow Lite and measure what
matters on a satellite: size, latency, and whether accuracy survives.

    python export_edge.py

Writes outputs/edge/*.tflite and results/edge.json.
NOTE: latency is measured on THIS computer's CPU. State that clearly in your
report; real onboard hardware (e.g. Jetson, Myriad, Coral) will differ.
"""
import os
import json
import time

import cv2
import numpy as np
import tensorflow as tf

from eo import config as C
from eo import data as D
from eo.models import load_cls, load_unet

EDGE = os.path.join(C.OUT_DIR, "edge")


def convert(model, mode, path):
    try:
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
    except Exception:
        export_dir = path + "_saved"
        model.export(export_dir)
        conv = tf.lite.TFLiteConverter.from_saved_model(export_dir)
    if mode != "float32":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if mode == "float16":
            conv.target_spec.supported_types = [tf.float16]
    blob = conv.convert()
    with open(path, "wb") as f:
        f.write(blob)
    return len(blob)


def run_tflite(path, X, repeat=1):
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    outs, times = [], []
    for x in X:
        it.set_tensor(i["index"], x[None].astype(np.float32))
        t0 = time.perf_counter()
        for _ in range(repeat):
            it.invoke()
        times.append((time.perf_counter() - t0) / repeat)
        outs.append(it.get_tensor(o["index"])[0].copy())
    return np.stack(outs), 1e3 * float(np.mean(times))


def load_rgb(paths):
    out = []
    for p in paths:
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        out.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (C.IMG_SIZE, C.IMG_SIZE)))
    return np.stack(out).astype(np.float32)


def main():
    os.makedirs(EDGE, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    rows = D.load_manifest()
    tep, tel = D.subset(rows, "test")
    n = min(120, len(tep))
    X, y = load_rgb(tep[:n]), tel[:n]
    res = {}

    cls = load_cls(os.path.join(C.OUT_DIR, "satellite_cls.keras"))
    ref = cls.predict(X, verbose=0)
    # size = parameters x 4 bytes (the .keras file also stores optimizer state,
    # which would exaggerate the saving)
    res["classifier"] = {"keras_float32": dict(
        size_mb=cls.count_params() * 4 / 1e6,
        accuracy=float((ref.argmax(1) == y).mean()))}
    t0 = time.perf_counter(); cls.predict(X[:32], verbose=0)
    res["classifier"]["keras_float32"]["ms_per_image_cpu"] = 1e3 * (time.perf_counter() - t0) / 32

    for mode in ("float32", "float16", "dynamic_int8"):
        path = os.path.join(EDGE, f"classifier_{mode}.tflite")
        try:
            size = convert(cls, "float32" if mode == "float32" else mode, path)
            out, ms = run_tflite(path, X)
            res["classifier"][mode] = dict(
                size_mb=size / 1e6, ms_per_image_cpu=ms, accuracy=float((out.argmax(1) == y).mean()),
                agreement_with_keras=float((out.argmax(1) == ref.argmax(1)).mean()))
            print(f"classifier {mode:13s} {size/1e6:6.2f} MB  {ms:6.1f} ms  acc {res['classifier'][mode]['accuracy']:.3f}")
        except Exception as e:
            print(f"[warn] classifier {mode} failed: {type(e).__name__}: {str(e)[:120]}")

    seg_path = os.path.join(C.OUT_DIR, "water_unet.keras")
    if os.path.exists(seg_path):
        seg = load_unet(seg_path)
        ref_s = seg.predict(X[:30], verbose=0)
        res["segmenter"] = {}
        for mode in ("float32", "float16"):
            path = os.path.join(EDGE, f"segmenter_{mode}.tflite")
            try:
                size = convert(seg, mode, path)
                out, ms = run_tflite(path, X[:30])
                agree = float(((out > .5) == (ref_s > .5)).mean())
                res["segmenter"][mode] = dict(size_mb=size / 1e6, ms_per_image_cpu=ms, pixel_agreement_with_keras=agree)
                print(f"segmenter  {mode:13s} {size/1e6:6.2f} MB  {ms:6.1f} ms  pixel agreement {agree:.4f}")
            except Exception as e:
                print(f"[warn] segmenter {mode} failed: {type(e).__name__}: {str(e)[:120]}")

    json.dump(res, open(os.path.join("results", "edge.json"), "w"), indent=2)
    print("Wrote results/edge.json")


if __name__ == "__main__":
    main()
