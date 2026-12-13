"""Coordinate maps between the original image and the model input.

The testcases use a "fit" preprocessing: scale the image (scale_x, scale_y)
and pad it (pad_x, pad_y) into the model-input square.  transform_params.csv
has those per image.  off_x/off_y would be a crop offset; every testcase so
far has them at 0 and the formula for a nonzero offset hasn't been checked
against real data, so a nonzero offset is refused rather than guessed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transform:
    orig_w: int
    orig_h: int
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int
    off_x: int = 0
    off_y: int = 0

    def __post_init__(self):
        if self.off_x or self.off_y:
            raise NotImplementedError(
                "crop offsets (off_x=%r, off_y=%r) are not supported yet"
                % (self.off_x, self.off_y))

    @classmethod
    def from_row(cls, row: dict) -> "Transform":
        return cls(int(row["orig_w"]), int(row["orig_h"]),
                   float(row["scale_x"]), float(row["scale_y"]),
                   int(row["pad_x"]), int(row["pad_y"]),
                   int(row["off_x"]), int(row["off_y"]))

    @property
    def content(self) -> tuple[int, int, int, int]:
        """(x0, y0, x1, y1) of the image inside the model input, in pixels."""
        w = round(self.orig_w * self.scale_x)
        h = round(self.orig_h * self.scale_y)
        return self.pad_x, self.pad_y, self.pad_x + w, self.pad_y + h

    def to_model(self, boxes: np.ndarray) -> np.ndarray:
        """Original-image xyxy boxes (N, 4) -> model-input xyxy."""
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        out = b.copy()
        out[:, [0, 2]] = b[:, [0, 2]] * self.scale_x + self.pad_x
        out[:, [1, 3]] = b[:, [1, 3]] * self.scale_y + self.pad_y
        return out

    def to_orig(self, boxes: np.ndarray, clip: bool = True) -> np.ndarray:
        """Model-input xyxy boxes (N, 4) -> original-image xyxy, clipped to
        the image."""
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        out = b.copy()
        out[:, [0, 2]] = (b[:, [0, 2]] - self.pad_x) / self.scale_x
        out[:, [1, 3]] = (b[:, [1, 3]] - self.pad_y) / self.scale_y
        if clip:
            out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, self.orig_w)
            out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, self.orig_h)
        return out


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)


def coco_category_ids(categories: list[dict]) -> list[int]:
    """Model class index (0-79) -> COCO category_id: the 80 category ids in
    ascending order (the standard COCO-80 ordering of YOLO models)."""
    ids = sorted(c["id"] for c in categories)
    if len(ids) != 80:
        raise ValueError("expected 80 COCO categories, got %d" % len(ids))
    return ids


def detections_to_coco(image_id: int, dets, tf: Transform,
                       cat_ids: list[int]) -> list[dict]:
    """Device detections (anything with x1,y1,x2,y2,score,cls) -> COCO
    result dicts in original-image coordinates.  Boxes that are empty after
    clipping to the image are dropped."""
    if not dets:
        return []
    boxes = tf.to_orig([[d.x1, d.y1, d.x2, d.y2] for d in dets])
    xywh = xyxy_to_xywh(boxes)
    out = []
    for d, (x, y, w, h) in zip(dets, xywh):
        if w <= 0 or h <= 0:
            continue
        out.append({"image_id": int(image_id), "category_id": cat_ids[d.cls],
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "score": float(d.score)})
    return out
