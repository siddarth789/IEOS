"""
eo/decision.py - onboard downlink policy (pure numpy, no TensorFlow).

A missed fire/flood costs far more than a wasted downlink, so the
disaster probability is checked FIRST with a deliberately low threshold.
The thresholds live in a Policy object so evaluate.py can sweep them.
"""
from dataclasses import dataclass, asdict

import numpy as np

from .config import CLASSES, DISASTER_CLASSES

ACTIONS = ("SEND_PRIORITY", "SEND", "COMPRESS", "IGNORE")


@dataclass
class Policy:
    disaster_prob: float = 0.30     # P(fire)+P(flood) >= this -> priority
    uncertain_below: float = 0.60   # top-class confidence below -> compress
    ignore_cloud: float = 0.85      # drop cloud only when very sure
    ignore_land: float = 0.90       # drop land only when very sure

    def as_dict(self):
        return asdict(self)


def disaster_probability(probs, classes=CLASSES):
    probs = np.asarray(probs)
    idx = [classes.index(c) for c in DISASTER_CLASSES]
    return float(probs[..., idx].sum(axis=-1)) if probs.ndim == 1 else probs[..., idx].sum(axis=-1)


def decide(probs, policy=None, classes=CLASSES, cloud_probability=None):
    """probs: calibrated probability vector -> (action, reason)."""
    policy = policy or Policy()
    probs = np.asarray(probs, dtype=float)
    p_dis = float(disaster_probability(probs, classes))

    if p_dis >= policy.disaster_prob:
        return "SEND_PRIORITY", (
            f"P(fire)+P(flood)={p_dis:.2f} >= {policy.disaster_prob}: "
            "possible disaster, downlink first.")

    top = int(np.argmax(probs))
    name, conf = classes[top], float(probs[top])

    if conf < policy.uncertain_below:
        return "COMPRESS", (
            f"Unsure (top '{name}' at {conf:.2f}); send a small copy for "
            "review instead of dropping it.")
    if name == "cloud":
        if cloud_probability is None:
            # Preserve the original behavior if the cloud model is unavailable.
            if conf >= policy.ignore_cloud:
                return "IGNORE", f"Cloud at {conf:.2f}: no usable ground content."
        elif cloud_probability >= policy.ignore_cloud:
            return "IGNORE", (
                f"Binary cloud detector={cloud_probability:.2f} >= "
                f"{policy.ignore_cloud:.2f}: no usable ground content."
            )
        else:
            return "COMPRESS", (
                f"Five-class model predicts cloud ({conf:.2f}), but binary "
                f"cloud probability is only {cloud_probability:.2f}; "
                "retain a small copy for review."
            )
    if name == "land" and conf >= policy.ignore_land:
        return "IGNORE", f"Land at {conf:.2f}: nothing of interest."
    if name == "water":
        return "SEND", f"Clear water body ({conf:.2f}): routine product."
    return "COMPRESS", f"'{name}' at {conf:.2f}: low priority, small copy."
