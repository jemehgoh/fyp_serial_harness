"""Host reference decoder for the st_yolodv2 COCO head, mirroring
apps/stm32n6/edge_postprocess.c, with the candidate cap as a parameter.

Used to check the firmware decoder against the onnxruntime model on the same
tensors, and to see what a cap on candidates before NMS costs in AP.

Output layout: [rows, 85], the cells of the (size/8)^2 grid (stride 8), then
the (size/16)^2 (stride 16), then the (size/32)^2 (stride 32), each row-major
in (gy, gx), as [tx, ty, tw, th, obj, cls0..cls79].  192 gives 756 rows (24,
12 and 6 per side), 256 gives 1344, 320 gives 2100.  obj and cls are
probabilities already.
"""
from __future__ import annotations

import functools

import numpy as np

WH_CLAMP = 4.0
STRIDES = (8, 16, 32)


def rows_for(size: int) -> int:
    """Output rows of a model with this (square) input side."""
    if size < STRIDES[-1] or size % STRIDES[-1]:
        raise ValueError("input size %r is not a positive multiple of %d"
                         % (size, STRIDES[-1]))
    return sum((size // s) ** 2 for s in STRIDES)


def size_for_rows(rows: int) -> int:
    """The input side whose head has this many output rows (192 for 756)."""
    for size in range(STRIDES[-1], 4096 + 1, STRIDES[-1]):
        if rows_for(size) == rows:
            return size
    raise ValueError("no square input size gives %d output rows" % rows)


@functools.lru_cache(maxsize=None)
def _grid(size: int):
    gx, gy, st = [], [], []
    for s in STRIDES:
        g = size // s
        yy, xx = np.mgrid[0:g, 0:g]
        gx.append(xx.ravel()); gy.append(yy.ravel()); st.append(np.full(g * g, s))
    return (np.concatenate(gx).astype(np.float32),
            np.concatenate(gy).astype(np.float32),
            np.concatenate(st).astype(np.float32))


def candidates(out: np.ndarray, score_thr: float, size: int | None = None):
    """All decoded boxes above the floor: (boxes xyxy float32 (n,4), scores,
    classes), in row order, before any cap or NMS.  size is the model's input
    side; None takes it from the number of rows in out."""
    out = np.asarray(out, dtype=np.float32).reshape(-1, 85)
    if size is None:
        size = size_for_rows(len(out))
    elif len(out) != rows_for(size):
        raise ValueError("%d output rows, a %d input has %d"
                         % (len(out), size, rows_for(size)))
    gx, gy, stride = _grid(size)
    obj = out[:, 4]
    cls = out[:, 5:].argmax(1)
    score = obj * out[np.arange(len(out)), 5 + cls]
    cx = (gx + out[:, 0]) * stride
    cy = (gy + out[:, 1]) * stride
    w = np.exp(np.clip(out[:, 2], -10.0, WH_CLAMP)) * stride
    h = np.exp(np.clip(out[:, 3], -10.0, WH_CLAMP)) * stride
    box = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    box = np.clip(box, 0.0, float(size)).astype(np.float32)
    keep = (score > score_thr) & (box[:, 2] - box[:, 0] >= 1.0) & \
           (box[:, 3] - box[:, 1] >= 1.0)
    return box[keep], score[keep].astype(np.float32), cls[keep]


def iou_one_to_many(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return np.where(uni > 0, inter / np.maximum(uni, 1e-12), 0.0)


def decode(out: np.ndarray, score_thr: float, iou_thr: float, max_out: int,
           max_cand: int | None = None, size: int | None = None):
    """Floor, cap to the best max_cand candidates (None: no cap), stable sort
    by score, greedy per-class NMS, at most max_out kept.

    Returns (boxes, scores, classes, n_candidates_before_cap)."""
    box, score, cls = candidates(out, score_thr, size)
    n_all = len(score)
    if max_cand is not None and n_all > max_cand:
        # the firmware keeps the best max_cand (replacing the weakest when full)
        top = np.argsort(-score, kind="stable")[:max_cand]
        box, score, cls = box[top], score[top], cls[top]
    order = np.argsort(-score, kind="stable")
    box, score, cls = box[order], score[order], cls[order]
    kept = []
    for i in range(len(score)):
        if len(kept) >= max_out:
            break
        if kept:
            k = np.array(kept)
            same = cls[k] == cls[i]
            if same.any() and (iou_one_to_many(box[i], box[k][same]) > iou_thr).any():
                continue
        kept.append(i)
    k = np.array(kept, dtype=int)
    return box[k], score[k], cls[k], n_all
