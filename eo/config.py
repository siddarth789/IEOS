
"""
eo/config.py - single source of truth for paths, classes and sizes.

Environment variables:
    EO_DATA_ROOT   dataset folder            (default: dataset)
    EO_OUT_DIR     where artefacts go        (default: outputs)
    EO_IMG_SIZE    network input size        (default: 224)
    EO_PRETRAINED  1 = ImageNet weights      (default: 1)
"""

import os

# ---------------------------------------------------------
# General configuration
# ---------------------------------------------------------

DATA_ROOT = os.environ.get("EO_DATA_ROOT", "dataset")
OUT_DIR = os.environ.get("EO_OUT_DIR", "outputs")
IMG_SIZE = int(os.environ.get("EO_IMG_SIZE", "224"))
PRETRAINED = os.environ.get("EO_PRETRAINED", "1") == "1"

SEED = 42

# ---------------------------------------------------------
# Classification configuration
# ---------------------------------------------------------

CLASSES = ["fire", "flood", "water", "cloud", "land"]

NUM_CLASSES = len(CLASSES)

DISASTER_CLASSES = ("fire", "flood")


def _p(*parts):
    return os.path.join(DATA_ROOT, *parts)


# Each folder is searched recursively.
# All images inside a source folder receive that folder's class label.

CLASS_SOURCES = {
    "fire": [
        _p("SatFire", "fire_train"),
    ],

    "flood": [
        _p("flood"),
    ],

    "water": [
        _p("water", "Water Bodies Dataset", "Images"),
    ],

    "cloud": [
        _p("cloud", "Dataset", "cloudDataset", "cloud"),
    ],

    "land": [
        _p("land", "Remote Sensing Data.v2i.yolov8", "train", "images"),
    ],
}


# ---------------------------------------------------------
# Segmentation configuration
# ---------------------------------------------------------

# Each tuple contains:
# (images_folder, corresponding_masks_folder)

SEG_SOURCES = [
    (
        _p("flood_seg", "images"),
        _p("flood_seg", "masks"),
    ),
]


# ---------------------------------------------------------
# Adaptive downlink configuration
# ---------------------------------------------------------

JPEG_FULL_Q = 90
JPEG_SMALL_Q = 40
SMALL_SCALE = 0.5
