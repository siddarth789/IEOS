
"""
eo/pipeline.py - onboard processing chain.

Big scene -> tiles -> classify -> decide -> segment flood tiles ->
measure flooded area -> pack downlink under a byte budget.

JPEG/PNG sizes are measured using actual encoding.
"""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config as C
from .decision import Policy, decide
from .models import softmax


ACTION_COLOR = {
    "SEND_PRIORITY": (230, 30, 30),
    "SEND": (40, 160, 60),
    "COMPRESS": (240, 170, 20),
    "IGNORE": (130, 130, 130),
}


# ---------------------------------------------------------------
# STAGE 0: TILING
# ---------------------------------------------------------------

def tile_image(rgb, tile):
    """Pad image to a multiple of tile size and divide into tiles."""

    h, w = rgb.shape[:2]

    ph = (-h) % tile
    pw = (-w) % tile

    if ph or pw:
        rgb = cv2.copyMakeBorder(
            rgb, 0, ph, 0, pw, cv2.BORDER_REPLICATE
        )

    H, W = rgb.shape[:2]

    tiles = []
    coords = []

    for r in range(0, H, tile):
        for c in range(0, W, tile):
            tiles.append(rgb[r:r + tile, c:c + tile])
            coords.append((r // tile, c // tile))

    return np.stack(tiles), coords, rgb


# ---------------------------------------------------------------
# ENCODING AND BYTE MEASUREMENT
# ---------------------------------------------------------------

def jpeg_bytes(rgb, quality):

    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    return len(buf) if ok else 0


def small_copy_bytes(rgb):

    s = max(8, int(rgb.shape[0] * C.SMALL_SCALE))

    small = cv2.resize(
        rgb,
        (s, s),
        interpolation=cv2.INTER_AREA
    )

    return jpeg_bytes(small, C.JPEG_SMALL_Q)


def mask_bytes(mask):

    mask = (mask > 0).astype(np.uint8) * 255

    ok, buf = cv2.imencode(".png", mask)

    return len(buf) if ok else 0


# ---------------------------------------------------------------
# REPORT STRUCTURES
# ---------------------------------------------------------------

@dataclass
class TileResult:
    row: int
    col: int
    probs: list
    pred: str
    conf: float
    action: str
    reason: str
    full_bytes: int
    small_bytes: int

    mask_bytes: int = 0
    water_px: int = 0

    delivered: str = "none"
    sent_bytes: int = 0


@dataclass
class SceneReport:
    tiles: list
    padded: np.ndarray
    flood_mask: np.ndarray
    summary: dict = field(default_factory=dict)


# ---------------------------------------------------------------
# ONBOARD PROCESSING PIPELINE
# ---------------------------------------------------------------

class OnboardPipeline:

    def __init__(
        self,
        cls_model,
        seg_model=None,
        temperature=1.0,
        policy=None,
        classes=C.CLASSES,
        tile=C.IMG_SIZE,
        seg_flood_prob=0.30
    ):

        self.cls = cls_model
        self.seg = seg_model

        self.T = temperature
        self.policy = policy or Policy()

        self.classes = list(classes)
        self.tile = tile

        self.seg_flood_prob = seg_flood_prob

    # -----------------------------------------------------------
    # STAGE 1: CLASSIFICATION
    # -----------------------------------------------------------

    def classify(self, tiles, batch=64):

        if len(tiles) == 0:
            return np.zeros(
                (0, len(self.classes)),
                dtype=np.float32
            )

        predictions = []

        for i in range(0, len(tiles), batch):

            logits = self.cls.predict(
                tiles[i:i + batch].astype("float32"),
                verbose=0
            )

            predictions.append(logits)

        logits = np.concatenate(predictions, axis=0)

        return softmax(logits, self.T)

    # -----------------------------------------------------------
    # STAGE 2: FLOOD SEGMENTATION
    # -----------------------------------------------------------

    def segment(self, tiles, batch=32):

        SEG_THRESHOLD = 0.80

        if self.seg is None or len(tiles) == 0:
            return np.zeros(
                (0, self.tile, self.tile),
                dtype=np.uint8
            )

        out = []

        for i in range(0, len(tiles), batch):

            p = self.seg.predict(
                tiles[i:i + batch].astype("float32"),
                verbose=0
            )

            masks = (
                p[..., 0] >= SEG_THRESHOLD
            ).astype(np.uint8)

            # Append predictions from every batch.
            out.append(masks)

        return np.concatenate(out, axis=0)

    # -----------------------------------------------------------
    # STAGE 3: COMPLETE SCENE PROCESSING
    # -----------------------------------------------------------

    def process(self, rgb, budget_bytes=None):

        t0 = time.perf_counter()

        tiles, coords, padded = tile_image(
            rgb,
            self.tile
        )

        t_tile = time.perf_counter()

        probs = self.classify(tiles)

        t_cls = time.perf_counter()

        fi = self.classes.index("flood")

        results = []

        for (r, c), tile_img, p in zip(coords, tiles, probs):

            action, reason = decide(
                p,
                self.policy,
                self.classes
            )

            top = int(np.argmax(p))

            results.append(
                TileResult(
                    row=r,
                    col=c,
                    probs=[float(v) for v in p],
                    pred=self.classes[top],
                    conf=float(p[top]),
                    action=action,
                    reason=reason,
                    full_bytes=jpeg_bytes(
                        tile_img,
                        C.JPEG_FULL_Q
                    ),
                    small_bytes=small_copy_bytes(tile_img)
                )
            )

        # -------------------------------------------------------
        # STAGE 4: FLOOD SEGMENTATION
        # -------------------------------------------------------

        flood_mask = np.zeros(
            padded.shape[:2],
            dtype=np.uint8
        )

        if self.seg is not None:

            selected = [
                i for i, result in enumerate(results)
                if result.probs[fi] >= self.seg_flood_prob
            ]

            if selected:

                masks = self.segment(tiles[selected])

                # Diagnostic information.
                print("\n--- SEGMENTATION DIAGNOSTICS ---")
                print("Selected tiles:", len(selected))
                print("Masks shape:", masks.shape)
                print("Mask dtype:", masks.dtype)
                print("Mask values:", np.unique(masks))

                print(
                    "Water percentage per tile:",
                    [
                        round(float(m.mean()) * 100, 2)
                        for m in masks
                    ]
                )

                print("--------------------------------\n")

                for i, mask in zip(selected, masks):

                    result = results[i]

                    y1 = result.row * self.tile
                    y2 = y1 + self.tile

                    x1 = result.col * self.tile
                    x2 = x1 + self.tile

                    if mask.shape != (self.tile, self.tile):

                        mask = cv2.resize(
                            mask.astype(np.uint8),
                            (self.tile, self.tile),
                            interpolation=cv2.INTER_NEAREST
                        )

                    mask = (mask > 0).astype(np.uint8)

                    flood_mask[y1:y2, x1:x2] = mask

                    result.water_px = int(mask.sum())
                    result.mask_bytes = mask_bytes(mask)

        # IMPORTANT:
        # Record completion time OUTSIDE the conditions.
        # This guarantees t_seg exists even when no tiles
        # are selected or segmentation is unavailable.

        t_seg = time.perf_counter()

        # -------------------------------------------------------
        # STAGE 5: ADAPTIVE DOWNLINK
        # -------------------------------------------------------

        self._pack(results, budget_bytes)

        raw = sum(r.full_bytes for r in results)
        sent = sum(r.sent_bytes for r in results)

        priority = [
            r for r in results
            if r.action == "SEND_PRIORITY"
        ]

        flood_px = sum(
            r.water_px
            for r in results
            if r.probs[fi] >= self.seg_flood_prob
        )

        self.last_timing = {
            "tile_ms": 1e3 * (t_tile - t0),
            "classify_ms": 1e3 * (t_cls - t_tile),
            "segment_ms": 1e3 * (t_seg - t_cls)
        }

        scene_area = padded.shape[0] * padded.shape[1]

        summary = dict(
            n_tiles=len(results),
            scene_px=int(scene_area),

            raw_bytes=raw,
            sent_bytes=sent,
            budget_bytes=budget_bytes,

            bandwidth_used=sent / raw if raw else 0.0,

            actions={
                action: sum(
                    r.action == action
                    for r in results
                )
                for action in (
                    "SEND_PRIORITY",
                    "SEND",
                    "COMPRESS",
                    "IGNORE"
                )
            },

            priority_tiles=len(priority),

            priority_delivered_full=sum(
                r.delivered == "full"
                for r in priority
            ),

            priority_dropped=sum(
                r.delivered == "dropped_budget"
                for r in priority
            ),

            flood_px=int(flood_px),

            flood_fraction=(
                flood_px / scene_area
                if scene_area else 0.0
            ),

            **self.last_timing
        )

        return SceneReport(
            results,
            padded,
            flood_mask,
            summary
        )

    # -----------------------------------------------------------
    # STAGE 6: BANDWIDTH-AWARE PACKING
    # -----------------------------------------------------------

    @staticmethod
    def _pack(results, budget):

        left = (
            float("inf")
            if budget is None
            else float(budget)
        )

        for t in results:

            if t.action == "IGNORE":
                t.delivered = "ignored"

        priority = sorted(
            [
                t for t in results
                if t.action == "SEND_PRIORITY"
            ],
            key=lambda t: -(t.probs[0] + t.probs[1])
        )

        # PASS 1: Reserve a small copy for priority tiles.

        for t in priority:

            cost = t.small_bytes + t.mask_bytes

            if cost <= left:

                t.delivered = "small"
                t.sent_bytes = cost
                left -= cost

            else:

                t.delivered = "dropped_budget"

        # PASS 2: Upgrade priority tiles to full quality.

        for t in priority:

            if (
                t.delivered == "small"
                and t.full_bytes - t.small_bytes <= left
            ):

                left -= t.full_bytes - t.small_bytes

                t.delivered = "full"

                t.sent_bytes = (
                    t.full_bytes + t.mask_bytes
                )

        # PASS 3: Routine SEND tiles.

        routine = sorted(
            [
                t for t in results
                if t.action == "SEND"
            ],
            key=lambda t: -t.conf
        )

        for t in routine:

            for kind, cost in (
                ("full", t.full_bytes),
                ("small", t.small_bytes)
            ):

                if cost <= left:

                    t.delivered = kind
                    t.sent_bytes = cost
                    left -= cost
                    break

            else:

                t.delivered = "dropped_budget"

        # PASS 4: COMPRESS tiles.

        compressed = sorted(
            [
                t for t in results
                if t.action == "COMPRESS"
            ],
            key=lambda t: -t.conf
        )

        for t in compressed:

            if t.small_bytes <= left:

                t.delivered = "small"
                t.sent_bytes = t.small_bytes
                left -= t.small_bytes

            else:

                t.delivered = "dropped_budget"


# ---------------------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------------------

def render_overlay(report, tile=C.IMG_SIZE):

    img = report.padded.copy()

    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    mask = np.asarray(report.flood_mask)

    # Ensure mask dimensions match the original scene.
    if mask.shape != img.shape[:2]:

        mask = cv2.resize(
            mask.astype(np.uint8),
            (img.shape[1], img.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    water = mask > 0

    # Apply cyan overlay only to predicted water pixels.
    if np.any(water):

        tint = np.zeros_like(img)
        tint[:] = (0, 200, 255)

        blended = cv2.addWeighted(
            img,
            0.45,
            tint,
            0.55,
            0
        )

        img[water] = blended[water]

    # Draw tile decision borders and labels.
    for t in report.tiles:

        y = t.row * tile
        x = t.col * tile

        color = ACTION_COLOR.get(
            t.action,
            (255, 255, 255)
        )

        cv2.rectangle(
            img,
            (x + 1, y + 1),
            (x + tile - 2, y + tile - 2),
            color,
            3
        )

        label = f"{t.pred} {t.conf * 100:.0f}%"

        cv2.putText(
            img,
            label,
            (x + 6, y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            3
        )

        cv2.putText(
            img,
            label,
            (x + 6, y + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    return img
