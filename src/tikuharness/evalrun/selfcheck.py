"""Checks of the dataset and mapping code that need no board.

* padding_check: in every row of the packed inputs, everything outside the
  image rectangle (from transform_params) is the pad value, and the rectangle
  itself isn't.  This ties pad_x, pad_y and the scales to the real tensors.
* gt_roundtrip_ap: feed the ground-truth boxes through the forward map, the
  device's float32 box format and the inverse map, and score them with
  COCOeval.  The AP must be ~1.0; anything less is a bug in the mapping, the
  class-to-category table or the evaluation set-up.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

from .dataset import Testcase
from .geometry import coco_category_ids, detections_to_coco


def padding_check(tc: Testcase, rows=None, pad_value: int | None = None) -> list[str]:
    """Problems found (empty means every checked row is consistent)."""
    pv = np.int8(int(tc.meta.get("pad_value", 114)) - 128 if pad_value is None
                 else pad_value)
    problems = []
    for r in (tc.rows if rows is None else rows):
        x = np.asarray(tc.inputs[r.row])
        x0, y0, x1, y1 = r.tf.content
        if not (0 <= x0 < x1 <= tc.size and 0 <= y0 < y1 <= tc.size):
            problems.append("row %d: content rectangle %r is outside the input"
                            % (r.row, (x0, y0, x1, y1)))
            continue
        mask = np.ones((tc.size, tc.size), bool)
        mask[y0:y1, x0:x1] = False
        if not (x[mask] == pv).all():
            problems.append("row %d (image %d): pixels outside %r are not the "
                            "pad value" % (r.row, r.image_id, (x0, y0, x1, y1)))
        elif (x[y0:y1, x0:x1] == pv).all():
            problems.append("row %d (image %d): the image area is all pad" %
                            (r.row, r.image_id))
    return problems


def gt_roundtrip_ap(tc: Testcase, rows=None) -> dict:
    """COCOeval stats of the ground truth mapped to model space and back."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(tc.annotation_file))
    cat_ids = coco_category_ids(list(gt.cats.values()))
    cat_index = {c: i for i, c in enumerate(cat_ids)}
    rows = tc.rows if rows is None else rows

    class Det:                       # what the device's det_t carries
        def __init__(self, box, cls):
            self.x1, self.y1, self.x2, self.y2 = (float(np.float32(v)) for v in box)
            self.score, self.cls = 1.0, cls

    results = []
    for r in rows:
        anns = [a for a in gt.imgToAnns.get(r.image_id, []) if not a["iscrowd"]]
        if not anns:
            continue
        boxes = np.array([[a["bbox"][0], a["bbox"][1],
                           a["bbox"][0] + a["bbox"][2],
                           a["bbox"][1] + a["bbox"][3]] for a in anns])
        model = r.tf.to_model(boxes)
        dets = [Det(b, cat_index[a["category_id"]]) for b, a in zip(model, anns)]
        results += detections_to_coco(r.image_id, dets, r.tf, cat_ids)
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(results)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = [r.image_id for r in rows]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    names = ("AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L")
    return dict(zip(names, (float(v) for v in ev.stats[:6])),
                n_images=len(rows), n_dets=len(results))
