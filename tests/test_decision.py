"""Unit tests that need no trained model and no TensorFlow: pytest tests/"""
import numpy as np

from eo.config import CLASSES
from eo.decision import Policy, decide

F, FL, W, CL, L = (CLASSES.index(c) for c in ("fire", "flood", "water", "cloud", "land"))


def vec(**kw):
    p = np.full(len(CLASSES), 1e-4)
    for k, v in kw.items():
        p[CLASSES.index(k)] = v
    return p / p.sum()


def test_flood_is_priority_even_when_unsure():
    a, _ = decide(vec(flood=0.35, land=0.40, water=0.25))
    assert a == "SEND_PRIORITY"


def test_confident_cloud_is_ignored():
    assert decide(vec(cloud=0.97, land=0.03))[0] == "IGNORE"


def test_unsure_cloud_is_compressed_not_dropped():
    assert decide(vec(cloud=0.55, land=0.40))[0] == "COMPRESS"


def test_confident_land_is_ignored_but_unsure_land_is_not():
    assert decide(vec(land=0.97))[0] == "IGNORE"
    assert decide(vec(land=0.55, cloud=0.40))[0] != "IGNORE"


def test_clear_water_is_sent():
    assert decide(vec(water=0.95))[0] == "SEND"


def test_lower_threshold_never_reduces_priority():
    p = vec(fire=0.15, land=0.8)
    strict = decide(p, Policy(disaster_prob=0.5))[0]
    lax = decide(p, Policy(disaster_prob=0.1))[0]
    assert lax == "SEND_PRIORITY" and strict != "SEND_PRIORITY"


def test_disaster_never_ignored_for_any_probability():
    rng = np.random.RandomState(0)
    for _ in range(2000):
        p = rng.dirichlet(np.ones(len(CLASSES)))
        if p[F] + p[FL] >= 0.30:
            assert decide(p)[0] == "SEND_PRIORITY"
