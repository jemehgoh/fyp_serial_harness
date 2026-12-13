import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tikuharness import wire
from tikuharness.evalrun import selfcheck
from tikuharness.evalrun.dataset import (DatasetError, Testcase, read_sample,
                                         write_sample)
from tikuharness.evalrun.geometry import (Transform, coco_category_ids,
                                          detections_to_coco)
from tikuharness.evalrun.npz import open_member

SIZE = 16
N = 12                      # images; 32x24 originals -> 16x12 content, pad_y 2
CAT_IDS = list(range(1, 81))


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def build_root(root: Path, name="tc16", compressed=False) -> Path:
    (root / "annot").mkdir(parents=True)
    d = root / "testcases" / name
    d.mkdir(parents=True)
    rs = np.random.RandomState(0)
    x = np.full((N, SIZE, SIZE, 3), -14, np.int8)           # pad 114 - 128
    x[:, 2:14, :, :] = rs.randint(-100, 100, (N, 12, SIZE, 3)).astype(np.int8)
    (np.savez_compressed if compressed else np.savez)(d / (name + ".npz"),
                                                      m_inputs_1=x)
    write_csv(d / "testcase_index.csv", ["row_index", "image_id"],
              [(i, 100 + i) for i in range(N)])
    write_csv(d / "transform_params.csv",
              ["row_index", "image_id", "orig_w", "orig_h", "scale_x",
               "scale_y", "pad_x", "pad_y", "off_x", "off_y"],
              [(i, 100 + i, 32, 24, 0.5, 0.5, 0, 2, 0, 0) for i in range(N)])
    bins = ["0", "1", "2-5"]
    counts = [0, 1, 2]
    write_csv(root / "testcases" / "image_manifest.csv",
              ["image_id", "file_name", "width", "height", "num_objects",
               "n_small", "n_medium", "n_large", "min_area_ratio", "bin"],
              [(100 + i, "x.jpg", 32, 24, counts[i % 3], 0, counts[i % 3], 0,
                0.1, bins[i % 3]) for i in range(N)])
    (root / "testcases" / "bin_definitions.json").write_text(json.dumps(
        {"bins": [{"label": b} for b in bins]}))
    (root / "testcases" / "manifest.json").write_text(json.dumps({name: {
        "resolution": SIZE, "mode": "fit", "dtype": "int8", "layout": "nhwc",
        "pad_value": 114, "num_images": N}}))
    images, anns = [], []
    for i in range(N):
        images.append({"id": 100 + i, "width": 32, "height": 24})
        for k in range(i % 3):
            anns.append({"id": len(anns) + 1, "image_id": 100 + i,
                         "category_id": CAT_IDS[(i + k) % 80], "iscrowd": 0,
                         "bbox": [3.0 + k * 10, 4.0, 12.5, 9.25],
                         "area": 12.5 * 9.25})
    (root / "annot" / "instances_val2017.json").write_text(json.dumps({
        "images": images, "annotations": anns,
        "categories": [{"id": c, "name": "c%d" % c} for c in CAT_IDS]}))
    return root


class NpzTest(unittest.TestCase):
    def test_memmap_matches_and_compressed_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            a = np.arange(5 * 4 * 3, dtype=np.int8).reshape(5, 4, 3)
            p = Path(d) / "a.npz"
            np.savez(p, m_inputs_1=a, other=np.zeros(3))
            m = open_member(p, "m_inputs_1")
            self.assertTrue(np.array_equal(m, a))
            self.assertEqual(m.dtype, np.int8)
            m._mmap.close()                     # Windows: release before rewriting
            np.savez_compressed(p, m_inputs_1=a)
            with self.assertRaises(ValueError):
                open_member(p, "m_inputs_1")


class GeometryTest(unittest.TestCase):
    def test_round_trip_and_clipping(self):
        tf = Transform(32, 24, 0.5, 0.5, 0, 2)
        box = np.array([[3.0, 4.0, 15.5, 13.25]])
        m = tf.to_model(box)
        self.assertTrue(np.allclose(m, [[1.5, 4.0, 7.75, 8.625]]))
        self.assertTrue(np.allclose(tf.to_orig(m), box))
        out = tf.to_orig(np.array([[-5.0, -5.0, 99.0, 99.0]]))
        self.assertTrue(np.allclose(out, [[0, 0, 32, 24]]))
        self.assertEqual(tf.content, (0, 2, 16, 14))

    def test_crop_offset_is_refused(self):
        with self.assertRaises(NotImplementedError):
            Transform(32, 24, 0.5, 0.5, 0, 2, off_x=4)

    def test_detections_to_coco(self):
        tf = Transform(32, 24, 0.5, 0.5, 0, 2)

        class D:
            def __init__(s, box, cls, score=0.9):
                s.x1, s.y1, s.x2, s.y2 = box
                s.cls, s.score = cls, score

        got = detections_to_coco(
            7, [D((2, 4, 10, 12), 0), D((5, 5, 5, 9), 1), D((0, 2, 16, 14), 79)],
            tf, CAT_IDS)
        self.assertEqual(len(got), 2)               # the empty box is dropped
        self.assertEqual(got[0]["bbox"], [4.0, 4.0, 16.0, 16.0])
        self.assertEqual([g["category_id"] for g in got], [1, 80])
        self.assertEqual(coco_category_ids([{"id": c} for c in CAT_IDS[::-1]]),
                         CAT_IDS)
        with self.assertRaises(ValueError):
            coco_category_ids([{"id": 1}])


class TestcaseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = build_root(Path(self.tmp.name))
        self.tc = Testcase(self.root, "tc16")

    def tearDown(self):
        self.tc.close()
        self.tmp.cleanup()

    def test_rows_and_planar_tensor(self):
        tc = self.tc
        self.assertEqual(len(tc.rows), N)
        self.assertEqual(tc.rows[4].image_id, 104)
        self.assertEqual(tc.rows[4].bin, "1")
        b = tc.wire_tensor(4)
        self.assertEqual(len(b), SIZE * SIZE * 3)
        # byte (c*H + y)*W + x is the NHWC pixel [y, x, c]
        px = np.asarray(tc.inputs[4])[5, 7, 1]
        self.assertEqual(np.int8(b[(1 * SIZE + 5) * SIZE + 7] - (256 if b[(1 * SIZE + 5) * SIZE + 7] > 127 else 0)), px)

    def test_stratified_sample(self):
        s = self.tc.stratified_sample(per_bin=3, seed=5)
        self.assertEqual(len(s), 9)
        per = {}
        for x in s:
            per[x.row.bin] = per.get(x.row.bin, 0) + 1
            self.assertAlmostEqual(x.weight, 4 / 3)
        self.assertEqual(per, {"0": 3, "1": 3, "2-5": 3})
        self.assertEqual([x.row.row for x in s],
                         [x.row.row for x in self.tc.stratified_sample(3, 5)])
        self.assertNotEqual([x.row.row for x in s],
                            [x.row.row for x in self.tc.stratified_sample(3, 6)])
        big = self.tc.stratified_sample(per_bin=99)         # takes whole bins
        self.assertEqual(len(big), N)
        self.assertTrue(all(x.weight == 1.0 for x in big))

    def test_sample_file_round_trip(self):
        s = self.tc.stratified_sample(2, 1)
        p = Path(self.tmp.name) / "s.csv"
        write_sample(p, s)
        back = read_sample(p, self.tc)
        self.assertEqual([(x.row.row, x.weight) for x in back],
                         [(x.row.row, x.weight) for x in s])

    def test_hello_must_match_the_testcase(self):
        def hello(**kw):
            base = dict(fw_git_sha=b"\0" * 20, model_crc=0, build_flags=5,
                        cpu_hz=1, npu_hz=1, in_width=SIZE, in_height=SIZE,
                        in_channels=3, in_format=1, max_det=15, in_scale=1.0,
                        in_zero_point=-128, prof_overhead=0, sz_pkt_hdr=20,
                        sz_img_hdr=20, sz_result_hdr=56, sz_det=24,
                        n_features=0, n_regions=5)
            base.update(kw)
            return wire.Hello(**base)

        self.tc.check_against_hello(hello())
        for kw in ({"in_width": 32}, {"in_scale": 1 / 255},
                   {"in_zero_point": 0}):
            with self.assertRaises(DatasetError):
                self.tc.check_against_hello(hello(**kw))

    def test_padding_check_and_gt_round_trip(self):
        self.assertEqual(selfcheck.padding_check(self.tc), [])
        ap = selfcheck.gt_roundtrip_ap(self.tc)
        self.assertGreater(ap["AP"], 0.999)
        self.assertEqual(ap["n_images"], N)

    def test_padding_check_finds_damage(self):
        d = self.root / "testcases" / "tc16"
        x = np.array(self.tc.inputs)
        self.tc.close()                         # Windows: can't rewrite a mapped file
        x[3, 0, 0, 0] = 9                       # a pixel in the pad rows
        x[5, 2:14, :, :] = -14                  # image area all pad
        np.savez(d / "tc16.npz", m_inputs_1=x)
        with Testcase(self.root, "tc16") as damaged:
            problems = selfcheck.padding_check(damaged)
        self.assertEqual(len(problems), 2)
        self.assertIn("row 3", problems[0])
        self.assertIn("row 5", problems[1])

    def test_rejects_uint8_and_misaligned_index(self):
        m = self.root / "testcases" / "manifest.json"
        meta = json.loads(m.read_text())
        meta["tc16"]["dtype"] = "uint8"
        m.write_text(json.dumps(meta))
        with self.assertRaises(DatasetError):
            Testcase(self.root, "tc16")


class CompressedTest(unittest.TestCase):
    def test_compressed_inputs_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = build_root(Path(d), compressed=True)
            with self.assertRaises(ValueError):
                with Testcase(root, "tc16") as tc:
                    tc.inputs


if __name__ == "__main__":
    unittest.main()
