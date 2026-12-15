import unittest

import numpy as np

from tikuharness.bench.ad2 import RecordResult
from tikuharness.bench.check import analyze, parse_bench_line
from tikuharness.bench.edges import EDGE_DTYPE

TRIG, P1, P2 = 0, 1, 2


def result(spec, samples=100000, gaps=(), corrupt=()):
    """spec: [(idx, ch, level)]"""
    e = np.zeros(len(spec), EDGE_DTYPE)
    for i, (idx, ch, lv) in enumerate(sorted(spec)):
        e[i] = (idx, ch, lv, 0)
    return RecordResult(e, 500e3, samples, 0, 0, list(gaps), list(corrupt), {})


def cycle(t0, w=(2000, 100, 4000, 20)):
    """P1 pulse from t0; P2 edges B1..B4, B4 with P1's fall."""
    b1 = t0 + w[0]
    b2 = b1 + w[1]
    b3 = b2 + w[2]
    b4 = b3 + w[3]
    return [(t0, P1, 1), (b1, P2, 1), (b2, P2, 0), (b3, P2, 1), (b4, P2, 0),
            (b4, P1, 0)]


class AnalyzeTest(unittest.TestCase):
    def test_two_rounds(self):
        spec = [(100, TRIG, 1), (140, TRIG, 0)]
        spec += cycle(5000) + cycle(13000)
        spec += [(30000, TRIG, 1), (30040, TRIG, 0)] + cycle(35000)
        reps = analyze(result(spec), TRIG, P1, P2)
        self.assertEqual([len(r.cycles) for r in reps], [2, 1])
        self.assertTrue(all(c.valid for r in reps for c in r.cycles))
        self.assertAlmostEqual(reps[0].delay_ms, (5000 - 100) / 500)
        st = reps[0].cycles[0].stages_ms(500e3)
        self.assertEqual(st, [4.0, 0.2, 8.0, 0.04])
        self.assertAlmostEqual(reps[0].cycles[0].e2e_ms(500e3), 12.24)
        self.assertEqual(reps[0].stray_p2, 0)

    def test_missing_p2_edge_invalidates_only_that_cycle(self):
        c = cycle(13000)
        bad = [x for x in c if x[0] != 13000 + 2000 + 100]   # drop B2
        spec = [(100, TRIG, 1)] + cycle(5000) + bad + cycle(21000)
        reps = analyze(result(spec), TRIG, P1, P2)
        self.assertEqual([c.valid for c in reps[0].cycles], [True, False, True])
        self.assertIn("3 P2 edges", reps[0].cycles[1].reason)

    def test_b4_skew_and_stray_edges(self):
        c = cycle(5000)
        c[-1] = (c[-1][0] + 5, P1, 0)            # P1 falls 5 samples late
        spec = [(100, TRIG, 1)] + c + [(60000, P2, 1)]
        r = analyze(result(spec), TRIG, P1, P2)[0]
        self.assertFalse(r.cycles[0].valid)
        self.assertIn("skew", r.cycles[0].reason)
        self.assertEqual(r.stray_p2, 1)

    def test_b4_within_two_samples_is_fine(self):
        c = cycle(5000)
        c[-1] = (c[-1][0] + 2, P1, 0)
        r = analyze(result([(100, TRIG, 1)] + c), TRIG, P1, P2)[0]
        self.assertTrue(r.cycles[0].valid)

    def test_p1_unpaired(self):
        spec = [(100, TRIG, 1), (5000, P1, 1)]
        r = analyze(result(spec), TRIG, P1, P2)[0]
        self.assertEqual((len(r.cycles), r.unpaired_p1), (0, 1))
        self.assertIsNone(r.delay_ms)

    def test_loss_marks_only_its_round(self):
        from tikuharness.bench.edges import Gap
        spec = [(100, TRIG, 1)] + cycle(5000) + [(30000, TRIG, 1)] + cycle(35000)
        reps = analyze(result(spec, gaps=[Gap(36000, 50)]), TRIG, P1, P2)
        self.assertEqual([r.clean for r in reps], [True, False])

    def test_no_trigger_no_rounds(self):
        self.assertEqual(analyze(result(cycle(5000)), TRIG, P1, P2), [])


class LogLineTest(unittest.TestCase):
    def test_lines(self):
        d = parse_bench_line("bench: round=2 done cycles=10 skipped=0 stray=0 "
                             "ignored_trig=1 npu_runs=20 npu_ms_min=43.5 npu_ms_max=43.6\r")
        self.assertEqual((d["_"], d["round"], d["cycles"]), ("done", "2", "10"))
        d = parse_bench_line("bench: cycle=3 cap_ms=40 prep_ms=17.1 npu_ms=43.5 "
                             "post_ms=0.2 total_ms=101 dets=1 top=59:84")
        self.assertEqual((d["cycle"], d["prep_ms"]), ("3", "17.1"))
        self.assertEqual(parse_bench_line("bench: round=1 failed error=-6")["_"],
                         "failed")
        self.assertIsNone(parse_bench_line("edge: csi_err=2"))
        self.assertIsNone(parse_bench_line(""))


if __name__ == "__main__":
    unittest.main()
