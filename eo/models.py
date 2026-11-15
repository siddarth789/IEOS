
"""
eo/models.py - ROMEO scene classifier and flood/water segmenter.

Architecture:
- Scene classifier: MobileNetV2
- Water segmentation: U-Net with MobileNetV2 encoder

Input:
- RGB images in the range 0..255.
- Preprocessing is performed inside each model.
- Images are rescaled to -1..1 before MobileNetV2.

IMPORTANT:
This version preserves the existing model architecture and layer names
to maintain compatibility with previously saved model weights.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import config as C


# ============================================================
# 1. MOBILENETV2 BACKBONE
# ============================================================

def _backbone():

    base = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet" if C.PRETRAINED else None,
        input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3)
    )

    if not C.PRETRAINED:

        # Smoke-test mode only.
        # Allow BatchNormalization statistics to adapt.

        for layer in base.layers:

            if isinstance(
                layer,
                layers.BatchNormalization
            ):

                layer.momentum = 0.5

    return base


# ============================================================
# 2. SCENE CLASSIFIER
# ============================================================

def build_classifier():

    inp = keras.Input(
        (C.IMG_SIZE, C.IMG_SIZE, 3),
        name="image"
    )

    # Convert RGB values from 0..255 to -1..1.

    x = layers.Rescaling(
        1 / 127.5,
        offset=-1,
        name="preprocess"
    )(inp)

    base = _backbone()

    x = base(
        x,
        training=False
    )

    x = layers.GlobalAveragePooling2D(
        name="gap"
    )(x)

    x = layers.Dropout(
        0.3,
        name="drop"
    )(x)

    # Raw logits. Softmax is applied separately.

    out = layers.Dense(
        C.NUM_CLASSES,
        name="logits"
    )(x)

    model = keras.Model(
        inp,
        out,
        name="scene_classifier"
    )

    return model, base


def compile_classifier(model, lr):

    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=lr
        ),

        loss=keras.losses.CategoricalCrossentropy(
            from_logits=True,
            label_smoothing=0.05
        ),

        metrics=["accuracy"]
    )


def unfreeze_top(base, n_layers):

    base.trainable = True

    if not C.PRETRAINED:
        return

    for layer in base.layers[:-n_layers]:

        layer.trainable = False

    # Keep BatchNormalization statistics fixed.

    for layer in base.layers:

        if isinstance(
            layer,
            layers.BatchNormalization
        ):

            layer.trainable = False


# ============================================================
# 3. U-NET SEGMENTATION MODEL
# ============================================================

SKIPS = [

    "block_1_expand_relu",
    "block_3_expand_relu",
    "block_6_expand_relu",
    "block_13_expand_relu",
    "out_relu"

]


# ------------------------------------------------------------
# Convolution block
# ------------------------------------------------------------

def _conv_block(x, filters):

    for _ in range(2):

        x = layers.Conv2D(
            filters,
            3,
            padding="same",
            use_bias=False
        )(x)

        x = layers.BatchNormalization()(x)

        x = layers.ReLU()(x)

    return x


# ------------------------------------------------------------
# Build U-Net
# ------------------------------------------------------------

def build_unet():

    inp = keras.Input(
        (C.IMG_SIZE, C.IMG_SIZE, 3),
        name="image"
    )

    # Same preprocessing as the classifier.

    x = layers.Rescaling(
        1 / 127.5,
        offset=-1,
        name="preprocess"
    )(inp)

    base = _backbone()

    # Extract MobileNetV2 intermediate feature maps.

    enc = keras.Model(

        base.input,

        [
            base.get_layer(name).output
            for name in SKIPS
        ],

        name="encoder"
    )

    s1, s2, s3, s4, bott = enc(x)

    # --------------------------------------------------------
    # Decoder upsampling block
    # --------------------------------------------------------

    def up(x, skip, filters):

        x = layers.UpSampling2D(
            2,
            interpolation="bilinear"
        )(x)

        x = layers.Concatenate()([
            x,
            skip
        ])

        x = _conv_block(
            x,
            filters
        )

        return x

    # --------------------------------------------------------
    # U-Net decoder
    # --------------------------------------------------------

    d = up(bott, s4, 160)

    d = up(d, s3, 96)

    d = up(d, s2, 48)

    d = up(d, s1, 32)

    d = layers.UpSampling2D(
        2,
        interpolation="bilinear"
    )(d)

    d = _conv_block(
        d,
        16
    )

    # One output channel:
    # 0 = background
    # 1 = water probability

    out = layers.Conv2D(
        1,
        1,
        activation="sigmoid",
        name="water_prob"
    )(d)

    model = keras.Model(
        inp,
        out,
        name="water_unet"
    )

    return model, enc


# ============================================================
# 4. SEGMENTATION LOSS FUNCTIONS
# ============================================================

def dice_loss(y, p):

    y = tf.cast(
        y,
        tf.float32
    )

    inter = tf.reduce_sum(
        y * p,
        axis=(1, 2, 3)
    )

    den = (

        tf.reduce_sum(
            y,
            axis=(1, 2, 3)
        )

        +

        tf.reduce_sum(
            p,
            axis=(1, 2, 3)
        )

    )

    return 1.0 - (
        (2.0 * inter + 1.0)
        /
        (den + 1.0)
    )


def bce_dice(y, p):

    bce = tf.reduce_mean(

        keras.losses.binary_crossentropy(
            y,
            p
        ),

        axis=(1, 2)
    )

    return bce + dice_loss(y, p)


# ============================================================
# 5. IOU METRIC
# ============================================================

def iou_metric(y, p):

    y = tf.cast(
        y > 0.5,
        tf.float32
    )

    p = tf.cast(
        p > 0.5,
        tf.float32
    )

    inter = tf.reduce_sum(
        y * p,
        axis=(1, 2, 3)
    )

    union = (

        tf.reduce_sum(
            y + p,
            axis=(1, 2, 3)
        )

        - inter

    )

    return tf.reduce_mean(

        (inter + 1e-6)
        /
        (union + 1e-6)

    )


def compile_unet(model, lr):

    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=lr
        ),

        loss=bce_dice,

        metrics=[
            iou_metric
        ]
    )


# ============================================================
# 6. CLASSIFICATION CALIBRATION
# ============================================================

def softmax(logits, temperature=1.0):

    if temperature <= 0:
        raise ValueError(
            "Temperature must be greater than zero."
        )

    z = np.asarray(
        logits,
        dtype=np.float64
    ) / temperature

    z = z - z.max(
        axis=-1,
        keepdims=True
    )

    e = np.exp(z)

    return e / e.sum(
        axis=-1,
        keepdims=True
    )


def fit_temperature(logits, y):

    best_T = 1.0
    best = 1e9

    for T in np.arange(
        0.5,
        5.01,
        0.05
    ):

        p = softmax(
            logits,
            T
        )

        nll = -np.mean(

            np.log(
                p[
                    np.arange(len(y)),
                    y
                ] + 1e-12
            )

        )

        if nll < best:

            best_T = float(T)
            best = nll

    return best_T


def ece(probs, y, bins=10):

    conf = probs.max(1)

    pred = probs.argmax(1)

    acc = (
        pred == y
    ).astype(float)

    edges = np.linspace(
        0,
        1,
        bins + 1
    )

    total = 0.0

    for lo, hi in zip(
        edges[:-1],
        edges[1:]
    ):

        m = (
            (conf > lo)
            &
            (conf <= hi)
        )

        if m.any():

            total += (
                m.mean()
                *
                abs(
                    acc[m].mean()
                    -
                    conf[m].mean()
                )
            )

    return float(total)


# ============================================================
# 7. MODEL LOADING
# ============================================================

def load_cls(path):

    return keras.models.load_model(
        path,
        compile=False
    )


def load_unet(path):

    return keras.models.load_model(

        path,

        compile=False,

        custom_objects={

            "bce_dice": bce_dice,

            "iou_metric": iou_metric

        }
    )
