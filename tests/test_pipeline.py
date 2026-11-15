"""Pipeline tests with stub models (no training, no TensorFlow weights)."""
import numpy as np

from eo.config import CLASSES
from eo.pipeline import OnboardPipeline, tile_image

T = 32


class StubCls:
    """Returns logits that say: tile index parity decides flood vs cloud."""
    def predict(self, x, verbose=0):
        out = np.full((len(x), len(CLASSES)), -5.0)
        for i, t in enumerate(x):
            out[i, CLASSES.index("flood" if t.mean() < 100 else "cloud")] = 6.0
        return out


class StubSeg:
    def predict(self, x, verbose=0):
        return np.ones((len(x), x.shape[1], x.shape[2], 1), np.float32) * 0.9


def scene(dark_tiles, rows=3, cols=3):
    img = np.full((rows * T, cols * T, 3), 220, np.uint8)
    for (r, c) in dark_tiles:
        img[r * T:(r + 1) * T, c * T:(c + 1) * T] = 50
    rng = np.random.RandomState(0)
    return np.clip(img + rng.randint(-8, 8, img.shape), 0, 255).astype(np.uint8)


def test_tiling_pads_and_covers_everything():
    tiles, coords, padded = tile_image(np.zeros((70, 100, 3), np.uint8), T)
    assert padded.shape[0] % T == 0 and padded.shape[1] % T == 0
    assert len(tiles) == len(coords) == (padded.shape[0] // T) * (padded.shape[1] // T)


def test_flood_tiles_are_priority_and_cloud_ignored():
    pipe = OnboardPipeline(StubCls(), StubSeg(), 1.0, tile=T)
    rep = pipe.process(scene([(0, 0), (1, 2)]))
    acts = {(t.row, t.col): t.action for t in rep.tiles}
    assert acts[(0, 0)] == acts[(1, 2)] == "SEND_PRIORITY"
    assert sum(a == "IGNORE" for a in acts.values()) == 7
    assert rep.summary["flood_px"] == 2 * T * T


def test_budget_protects_disasters_first():
    pipe = OnboardPipeline(StubCls(), StubSeg(), 1.0, tile=T)
    unlimited = pipe.process(scene([(0, 0), (2, 2)]))
    one_tile = max(t.full_bytes + t.mask_bytes for t in unlimited.tiles if t.action == "SEND_PRIORITY")
    tight = pipe.process(scene([(0, 0), (2, 2)]), budget_bytes=one_tile * 1.1)
    assert tight.summary["sent_bytes"] <= one_tile * 1.1
    assert tight.summary["priority_delivered_full"] >= 1


def test_zero_budget_sends_nothing():
    pipe = OnboardPipeline(StubCls(), None, 1.0, tile=T)
    rep = pipe.process(scene([(0, 0)]), budget_bytes=0)
    assert rep.summary["sent_bytes"] == 0
    assert rep.summary["priority_dropped"] == 1


def test_tight_budget_keeps_every_disaster_as_at_least_a_thumbnail():
    pipe = OnboardPipeline(StubCls(), StubSeg(), 1.0, tile=T)
    sc = scene([(0, 0), (1, 1), (2, 2)])
    probe = pipe.process(sc)
    thumbs = sum(t.small_bytes + t.mask_bytes for t in probe.tiles if t.action == "SEND_PRIORITY")
    rep = pipe.process(sc, budget_bytes=thumbs * 1.05)      # room for thumbnails only
    assert rep.summary["priority_dropped"] == 0
    assert rep.summary["sent_bytes"] <= thumbs * 1.05
