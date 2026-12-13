import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tikuharness import codec, records, wire
from tikuharness.evalrun import score
from tikuharness.evalrun.dataset import Testcase, write_sample
from tikuharness.evalrun.geometry import coco_category_ids
from tikuharness.evalrun.runner import run_header
from tikuharness.pb import harness_pb2 as pb

from test_evalrun import CAT_IDS, N, build_root

CPU_HZ = 1_000_000_000
OVERHEAD = 100


def hello():
    return wire.Hello(b"\0" * 20, 0xABCD, 13, CPU_HZ, 0, 16, 16, 3, 1, 100,
                      1.0, -128, OVERHEAD, 20, 20, 56, 24, 0, 5)


def result_for(tc, row, npu_us=1000.0, nms_us=50.0, irq=0, tim_skew=1.0,
               status=0):
    """A RESULT whose detections are the ground truth of the image."""
    import json
    ann = json.loads(tc.annotation_file.read_text())["annotations"]
    r = tc.rows[row]
    dets = []
    for a in ann:
        if a["image_id"] != r.image_id:
            continue
        x, y, w, h = a["bbox"]
        b = r.tf.to_model([[x, y, x + w, y + h]])[0]
        dets.append(wire.Det(*(float(np.float32(v)) for v in b), 0.9,
                             CAT_IDS.index(a["category_id"])))
    cyc = (int(npu_us * 1e-6 * CPU_HZ) + OVERHEAD,
           int(nms_us * 1e-6 * CPU_HZ) + OVERHEAD, 0, 0, 0)
    t = wire.Timing(CPU_HZ, 0, cyc, int(npu_us * 1e-6 * 500_000 * tim_skew),
                    500_000, irq, 0b11)
    return wire.Result(wire.ResultHdr(r.image_id, status, len(dets), 0, 0, 0.0),
                       t, dets)


def make_log(tc, path, failed_rows=(), per_row=None):
    per_row = per_row or {}
    cfg = wire.Config.make(0.001, 0.5, 0.65, 100)
    log = records.RecordLog(path).open(run_header(hello(), cfg, "t"))
    for r in tc.rows:
        rec = pb.ImageRecord(row=r.row, image_id=r.image_id, scale=r.tf.scale_x)
        if r.row in failed_rows:
            rec.failure = "TENSOR_CRC"
        else:
            rec.result.CopyFrom(codec.result_to_pb(
                result_for(tc, r.row, **per_row.get(r.row, {}))))
        log.append(rec)
    return log


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = build_root(Path(self.tmp.name))
        self.tc = Testcase(self.root, "tc16")
        self.res = Path(self.tmp.name) / "results.pb"
        self.out = Path(self.tmp.name) / "out"

    def tearDown(self):
        self.tc.close()
        self.tmp.cleanup()

    def table(self, r):
        return {row["scope"]: row for row in r["accuracy"]}

    def test_perfect_detector_scores_one_per_bin(self):
        make_log(self.tc, self.res).close()
        r = score.score_run(self.res, self.tc, self.out)
        t = self.table(r)
        self.assertEqual(t["all"]["images"], N)
        self.assertGreater(t["all"]["AP"], 0.999)
        self.assertGreater(t["1"]["AP"], 0.999)
        self.assertGreater(t["2-5"]["AP"], 0.999)
        self.assertIsNone(t["0"]["AP"])             # no ground truth in bin 0
        self.assertEqual(t["0"]["dets_per_image"], 0.0)
        self.assertEqual(t["2-5"]["dets_per_image"], 2.0)
        for name in ("report.md", "timing.csv", "failed_samples.csv",
                     "detections.json"):
            self.assertTrue((self.out / name).exists(), name)
        text = (self.out / "report.md").read_text(encoding="utf-8")
        self.assertIn("| all | 12 | 0 |", text)
        self.assertIn("0x0000ABCD", text)
        self.assertNotIn("-1.000", text)            # undefined sizes show as a dash

    def test_failed_image_is_excluded_and_listed(self):
        make_log(self.tc, self.res, failed_rows=(5,)).close()   # image 105, bin 2-5
        r = score.score_run(self.res, self.tc, self.out)
        t = self.table(r)
        self.assertEqual((t["all"]["images"], t["all"]["failed"]), (N - 1, 1))
        self.assertEqual((t["2-5"]["images"], t["2-5"]["failed"]), (3, 1))
        self.assertGreater(t["all"]["AP"], 0.999)
        with open(self.out / "failed_samples.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(x["row_index"], x["failure"]) for x in rows],
                         [("5", "TENSOR_CRC")])

    def test_retry_replaces_a_failure(self):
        log = make_log(self.tc, self.res, failed_rows=(5,))
        self.assertFalse(log.is_done(5, 105))
        self.assertIn((5, 105), log.failed)
        rec = pb.ImageRecord(row=5, image_id=105, retries=1)
        rec.result.CopyFrom(codec.result_to_pb(result_for(self.tc, 5)))
        log.append(rec)
        self.assertTrue(log.is_done(5, 105))
        self.assertNotIn((5, 105), log.failed)
        log.close()
        reopened = records.RecordLog(self.res).open(
            run_header(hello(), wire.Config.make(0.001, 0.5, 0.65, 100), "t"))
        self.assertTrue(reopened.is_done(5, 105))
        reopened.close()
        r = score.score_run(self.res, self.tc, self.out)
        self.assertEqual(self.table(r)["all"]["failed"], 0)

    def test_latency_subtracts_overhead_and_drops_flagged(self):
        kw = {3: {"npu_us": 9000.0, "irq": 2},           # interrupt: flagged
              4: {"npu_us": 9000.0, "tim_skew": 2.0}}    # timer cross-check fails
        make_log(self.tc, self.res, per_row=kw).close()
        r = score.score_run(self.res, self.tc, self.out)
        npu = [x for x in r["latency"] if x["scope"] == "all" and x["region"] == "npu"][0]
        self.assertEqual(npu["flagged"], 2)
        self.assertEqual(npu["n"], N - 2)
        self.assertAlmostEqual(npu["mean"], 1000.0, places=1)   # overhead removed
        nms = [x for x in r["latency"] if x["scope"] == "all" and x["region"] == "nms"][0]
        self.assertAlmostEqual(nms["median"], 50.0, places=1)
        with open(self.out / "timing.csv", newline="") as f:
            rows = {int(x["row_index"]): x for x in csv.DictReader(f)}
        self.assertEqual(rows[3]["irq_flagged"], "1")
        self.assertEqual(rows[4]["xcheck_failed"], "1")
        self.assertEqual(rows[4]["flagged"], "1")

    def test_deploy_differs_is_counted_and_reported(self):
        make_log(self.tc, self.res, per_row={
            7: {"status": wire.RES_STATUS_DEPLOY_DIFFERS}}).close()
        r = score.score_run(self.res, self.tc, self.out)
        text = (self.out / "report.md").read_text(encoding="utf-8")
        self.assertIn("protocol 3", text)
        self.assertIn("(`DEPLOY_DIFFERS`): 1", text)
        self.assertIn("deployed post-processing stage", text)
        with open(self.out / "timing.csv", newline="") as f:
            rows = {int(x["row_index"]): x for x in csv.DictReader(f)}
        self.assertEqual(rows[7]["deploy_differs"], "1")
        self.assertEqual(rows[6]["deploy_differs"], "0")

    def test_old_v2_log_is_labelled(self):
        log = make_log(self.tc, self.res)
        log.close()
        hdr, recs = records.read_records(self.res)
        hdr.protocol_version = 0                    # as written before v3
        with open(self.res, "wb") as f:
            for m in [hdr] + recs:
                data = m.SerializeToString()
                f.write(records._varint(len(data)) + data)
        score.score_run(self.res, self.tc, self.out)
        text = (self.out / "report.md").read_text(encoding="utf-8")
        self.assertIn("protocol 2", text)
        self.assertIn("(protocol 2 firmware)", text)
        with self.assertRaises(records.RecordLogError):    # no v3 resume of it
            records.RecordLog(self.res).open(
                run_header(hello(), wire.Config.make(0.001, 0.5, 0.65, 100), "t"))

    def test_deployed_detections(self):
        res = pb.Result()
        for sc in (0.9, 0.7, 0.5, 0.49, 0.2):
            res.dets.add(score=sc)
        got = [round(d.score, 2) for d in score.deployed_detections(res, 0.5)]
        self.assertEqual(got, [0.9, 0.7])           # strictly above the floor
        self.assertEqual(len(score.deployed_detections(res, 0.1, cap=3)), 3)

    def test_sample_restricts_the_run(self):
        make_log(self.tc, self.res).close()
        sp = Path(self.tmp.name) / "s.csv"
        sample = self.tc.stratified_sample(2, 1)
        write_sample(sp, sample)
        r = score.score_run(self.res, self.tc, self.out, sp)
        self.assertEqual(self.table(r)["all"]["images"], 6)


if __name__ == "__main__":
    unittest.main()
