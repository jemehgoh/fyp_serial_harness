import math
import unittest

import numpy as np

from tikuharness.evalrun import refdecode


def out_with(cells):
    """(756, 85) output; cells = {row: (tx, ty, tw, th, obj, cls, cls_prob)}."""
    o = np.zeros((756, 85), np.float32)
    for r, (tx, ty, tw, th, obj, c, p) in cells.items():
        o[r, :5] = (tx, ty, tw, th, obj)
        o[r, 5 + c] = p
    return o


class RefDecodeTest(unittest.TestCase):
    def test_box_and_score(self):
        # row 25 = grid 24x24, gy 1, gx 1, stride 8; w = exp(log 2) * 8 = 16
        o = out_with({25: (0.5, 0.5, math.log(2), math.log(2), 0.8, 7, 0.5)})
        box, score, cls, n = refdecode.decode(o, 0.001, 0.65, 10)
        self.assertEqual((len(score), n, int(cls[0])), (1, 1, 7))
        self.assertAlmostEqual(float(score[0]), 0.4, places=6)
        self.assertTrue(np.allclose(box[0], [4, 4, 20, 20]))   # centre (12, 12)

    def test_floor_is_strict_and_small_boxes_dropped(self):
        o = out_with({0: (0.5, 0.5, 0.0, 0.0, 0.5, 1, 0.5)})    # w = h = 8
        self.assertEqual(refdecode.decode(o, 0.25, 0.65, 10)[3], 0)   # 0.25 !> 0.25
        self.assertEqual(refdecode.decode(o, 0.2499, 0.65, 10)[3], 1)
        tiny = out_with({0: (0.5, 0.5, -3.0, -3.0, 0.9, 1, 0.9)})     # < 1 px
        self.assertEqual(refdecode.decode(tiny, 0.001, 0.65, 10)[3], 0)

    def test_cap_keeps_the_best_candidates(self):
        o = out_with({0: (0.5, 0.5, 0.0, 0.0, 0.9, 1, 1.0),
                      30: (0.5, 0.5, 0.0, 0.0, 0.5, 2, 1.0),
                      60: (0.5, 0.5, 0.0, 0.0, 0.3, 3, 1.0)})
        _, score, cls, n = refdecode.decode(o, 0.001, 0.65, 10, max_cand=2)
        self.assertEqual(n, 3)
        self.assertEqual(list(cls), [1, 2])     # not the first two seen, the best two
        self.assertTrue(np.allclose(score, [0.9, 0.5]))

    def test_nms_is_per_class_and_max_out_limits(self):
        # row 0 is the box (0,0,8,8), row 1 the box (4,0,12,8): IoU 1/3, so it
        # is suppressed at 0.3, and only if it has the same class
        a = (0.5, 0.5, 0.0, 0.0, 0.9, 4, 1.0)
        same = out_with({0: a, 1: (0.0, 0.5, 0.0, 0.0, 0.8, 4, 1.0)})
        diff = out_with({0: a, 1: (0.0, 0.5, 0.0, 0.0, 0.8, 5, 1.0)})
        self.assertEqual(len(refdecode.decode(same, 0.001, 0.3, 10)[1]), 1)
        self.assertEqual(len(refdecode.decode(same, 0.001, 0.65, 10)[1]), 2)
        self.assertEqual(len(refdecode.decode(diff, 0.001, 0.3, 10)[1]), 2)
        self.assertEqual(len(refdecode.decode(same, 0.001, 0.65, 1)[1]), 1)

    def test_rows_and_size_for_the_supported_inputs(self):
        for size, rows in ((192, 756), (256, 1344), (320, 2100)):
            self.assertEqual(refdecode.rows_for(size), rows)
            self.assertEqual(refdecode.size_for_rows(rows), size)
        for bad in (0, 16, 200, 250):
            with self.assertRaises(ValueError):
                refdecode.rows_for(bad)
        with self.assertRaises(ValueError):
            refdecode.size_for_rows(757)

    def test_grid_layout_at_other_sizes(self):
        # first cell of the stride-16 grid and of the stride-32 grid, 320 input:
        # rows 0..1599 stride 8 (40x40), 1600..1999 stride 16 (20x20),
        # 2000..2099 stride 32 (10x10)
        for size, r16, r32, g16, g32 in ((256, 1024, 1280, 16, 8),
                                         (320, 1600, 2000, 20, 10)):
            o = np.zeros((refdecode.rows_for(size), 85), np.float32)
            o[r16 + g16 + 1, :5] = (0.5, 0.5, 0.0, 0.0, 0.9)    # gy 1, gx 1
            o[r16 + g16 + 1, 5] = 0.9
            o[r32 + 2 * g32 + 3, :5] = (0.5, 0.5, 0.0, 0.0, 0.8)  # gy 2, gx 3
            o[r32 + 2 * g32 + 3, 6] = 0.8
            box, score, cls, n = refdecode.decode(o, 0.001, 0.65, 10)
            self.assertEqual(n, 2)
            boxes = {int(c): b for b, c in zip(box, cls)}
            # stride 16, w = exp(0) * 16, centre (1.5, 1.5) * 16 = (24, 24)
            self.assertTrue(np.allclose(boxes[0], [16, 16, 32, 32]))
            # stride 32, centre (3.5, 2.5) * 32 = (112, 80), w = 32
            self.assertTrue(np.allclose(boxes[1], [96, 64, 128, 96]))

    def test_boxes_clip_to_the_input_side(self):
        o = np.zeros((refdecode.rows_for(320), 85), np.float32)
        o[2099, :5] = (0.9, 0.9, 3.0, 3.0, 0.9)     # last cell, a huge box
        o[2099, 5] = 0.9
        box, _, _, _ = refdecode.decode(o, 0.001, 0.65, 10)
        self.assertEqual(float(box[0].max()), 320.0)

    def test_size_and_rows_must_agree(self):
        o = np.zeros((756, 85), np.float32)
        with self.assertRaises(ValueError):
            refdecode.decode(o, 0.1, 0.65, 10, size=256)


if __name__ == "__main__":
    unittest.main()
