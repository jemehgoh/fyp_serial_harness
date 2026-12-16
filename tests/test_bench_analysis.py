import unittest

import numpy as np

from types import SimpleNamespace as NS

from tikuharness.bench.analysis import (AD2, FIRMWARE, MARKER, Round, judge_round,
                                        match_firmware, split_cycles,
                                        split_rounds, trig_rises)
from tikuharness.bench.ad2 import RecordResult
from tikuharness.bench.edges import EDGE_DTYPE, Gap

TRIG, P1, P2 = 0, 1, 2
RATE = 100e3


def result(spec, samples=100000, gaps=(), corrupt=()):
    e = np.zeros(len(spec), EDGE_DTYPE)
    for i, (idx, ch, lv) in enumerate(sorted(spec)):
        e[i] = (idx, ch, lv, 0)
    return RecordResult(e, RATE, samples, 0, 0, list(gaps), list(corrupt), {})


def cycle(t0, w=(2000, 100, 4000, 20)):
    b1 = t0 + w[0]
    b2 = b1 + w[1]
    b3 = b2 + w[2]
    b4 = b3 + w[3]
    return [(t0, P1, 1), (b1, P2, 1), (b2, P2, 0), (b3, P2, 1), (b4, P2, 0),
            (b4, P1, 0)]


class SplitCyclesTest(unittest.TestCase):
    def test_stage_assignment(self):
        r = result(cycle(5000))
        cs, stray, unp = split_cycles(r.edges, 0, r.samples, P1, P2)
        self.assertEqual((len(cs), stray, unp), (1, 0, 0))
        self.assertEqual(cs[0].b, [5000, 7000, 7100, 11100, 11120])
        self.assertEqual(cs[0].stages_ms(RATE), [20.0, 1.0, 40.0, 0.2])
        self.assertAlmostEqual(cs[0].e2e_ms(RATE), 61.2)

    def test_missing_p2_edge_invalid_next_still_assigns(self):
        bad = [x for x in cycle(30000) if x[0] != 30000 + 2100]   # drop B2
        r = result(cycle(5000) + bad + cycle(60000))
        cs, stray, _ = split_cycles(r.edges, 0, r.samples, P1, P2)
        self.assertEqual([c.valid for c in cs], [True, False, True])
        self.assertIn("3 P2 edges", cs[1].reason)
        self.assertEqual(cs[2].b, [60000, 62000, 62100, 66100, 66120])
        self.assertEqual(stray, 0)

    def test_extra_p2_edge_inside_pulse(self):
        r = result(cycle(5000) + [(6000, P2, 1)])
        cs, _, _ = split_cycles(r.edges, 0, r.samples, P1, P2)
        self.assertFalse(cs[0].valid)
        self.assertIn("5 P2 edges", cs[0].reason)

    def test_wrong_order(self):
        c = cycle(5000)
        c[1], c[2] = (c[1][0], P2, 0), (c[2][0], P2, 1)
        r = result(c)
        cs, _, _ = split_cycles(r.edges, 0, r.samples, P1, P2)
        self.assertFalse(cs[0].valid)
        self.assertIn("order", cs[0].reason)

    def test_b4_skew(self):
        c = cycle(5000)
        c[-1] = (c[-1][0] + 5, P1, 0)
        r = result(c)
        cs, _, _ = split_cycles(r.edges, 0, r.samples, P1, P2)
        self.assertIn("skew", cs[0].reason)

    def test_stray_p2_between_cycles(self):
        r = result(cycle(5000) + [(40000, P2, 1)] + cycle(60000))
        cs, stray, _ = split_cycles(r.edges, 0, r.samples, P1, P2)
        self.assertEqual((len(cs), stray), (2, 1))
        self.assertTrue(all(c.valid for c in cs))


class SplitRoundsTest(unittest.TestCase):
    def two_rounds(self, **kw):
        spec = [(100, TRIG, 1), (140, TRIG, 0)] + cycle(5000) + cycle(13000)
        spec += [(30000, TRIG, 1)] + cycle(35000)
        return result(spec, **kw)

    def test_trig_rises(self):
        self.assertEqual(trig_rises(self.two_rounds(), TRIG), [100, 30000])

    def test_spans_and_delay(self):
        r = self.two_rounds()
        rs = split_rounds(r, trig_rises(r, TRIG), P1, P2)
        self.assertEqual([(x.lo, x.hi) for x in rs], [(100, 30000), (30000, 100000)])
        self.assertEqual([len(x.cycles) for x in rs], [2, 1])
        self.assertAlmostEqual(rs[0].delay_ms, (5000 - 100) / 100)
        self.assertTrue(all(x.clean for x in rs))

    def test_gap_marks_only_its_round(self):
        r = self.two_rounds(gaps=[Gap(36000, 50)])
        rs = split_rounds(r, trig_rises(r, TRIG), P1, P2)
        self.assertEqual([x.clean for x in rs], [True, False])

    def test_corrupt_chunk_marks_its_round(self):
        r = self.two_rounds(corrupt=[(8000, 10)])
        rs = split_rounds(r, trig_rises(r, TRIG), P1, P2)
        self.assertEqual([x.clean for x in rs], [False, True])

    def test_missing_trig_edge_only_that_round(self):
        # attempt 1's TRIG edge was not recorded: its cycles belong to the
        # span of attempt 0, but attempt 1 has no span of its own
        r = self.two_rounds()
        rs = split_rounds(r, [100, None, 30000], P1, P2)
        self.assertIsNone(rs[1].trig_idx)
        self.assertEqual(rs[1].cycles, [])
        self.assertEqual([len(rs[0].cycles), len(rs[2].cycles)], [2, 1])

    def test_attempt_without_p1_pulses(self):        # a reload
        spec = [(100, TRIG, 1)] + cycle(5000) + [(30000, TRIG, 1)]
        r = result(spec)
        rs = split_rounds(r, [100, 30000], P1, P2)
        self.assertEqual([len(x.cycles) for x in rs], [1, 0])
        self.assertIsNone(rs[1].delay_ms)

    def test_unpaired_p1(self):
        r = result([(100, TRIG, 1), (5000, P1, 1)])
        rs = split_rounds(r, [100], P1, P2)
        self.assertEqual((len(rs[0].cycles), rs[0].unpaired_p1), (0, 1))


class MatchTest(unittest.TestCase):
    def test_equal_counts_pair_in_order(self):
        pairs, why = match_firmware([1, 2], ["a", "b"])
        self.assertEqual((pairs, why), ([(1, "a"), (2, "b")], ""))

    def test_count_mismatch_no_pairing(self):
        pairs, why = match_firmware([1, 2, 3], ["a", "b"])
        self.assertEqual((pairs, why), ([], "P1 3 vs log 2"))


def done(cycles=2, skipped=0, stray=0):
    return NS(kind="done", fields=dict(cycles=cycles, skipped=skipped, stray=stray))


class JudgeTest(unittest.TestCase):
    def rnd(self, spec, **kw):
        r = result(spec, **kw)
        return split_rounds(r, [100], P1, P2)[0]

    def good(self):
        return [(100, TRIG, 1)] + cycle(5000) + cycle(13000)

    def sides(self, v):
        return sorted(r.side for r in v.reasons)

    def test_valid_round(self):
        v = judge_round(self.rnd(self.good()), done(), [1, 2], 2)
        self.assertTrue(v.valid)
        self.assertFalse(v.retryable)

    def test_loss_is_ad2_only_and_retryable(self):
        r = self.rnd(self.good(), gaps=[Gap(8000, 50)])
        v = judge_round(r, done(), [1, 2], 2)
        self.assertEqual(self.sides(v), [AD2])
        self.assertTrue(v.retryable)

    def test_loss_hides_pattern_checks(self):
        spec = [(100, TRIG, 1)] + cycle(5000)       # one cycle swallowed
        v = judge_round(self.rnd(spec, gaps=[Gap(8000, 50)]), done(), [1, 2], 2)
        self.assertEqual(self.sides(v), [AD2])

    def test_missing_trig_edge(self):
        v = judge_round(Round(None), done(), [1, 2], 2)
        self.assertEqual(self.sides(v), [AD2])

    def test_failed_and_timeout_and_reboot_are_firmware(self):
        r = self.rnd(self.good())
        for end in (NS(kind="failed", fields={}), NS(kind="fatal", fields={}),
                    NS(kind="ready", fields={}), None):
            v = judge_round(r, end, [], 2)
            self.assertIn(FIRMWARE, self.sides(v))
            self.assertFalse(v.retryable)

    def test_skipped_and_stray_and_runs(self):
        r = self.rnd(self.good())
        v = judge_round(r, done(skipped=1, stray=2), [1, 2], 2)
        self.assertEqual(len(v.reasons), 2)
        v = judge_round(r, done(cycles=3), [1, 2, 3], 2)
        self.assertEqual(self.sides(v)[0], FIRMWARE)

    def test_cycle_line_count(self):
        v = judge_round(self.rnd(self.good()), done(), [1], 2)
        self.assertEqual(self.sides(v), [FIRMWARE, MARKER])   # and P1 2 vs 1

    def test_marker_faults_on_clean_recording(self):
        bad = [x for x in cycle(13000) if x[0] != 13000 + 2100]
        spec = [(100, TRIG, 1)] + cycle(5000) + bad + [(60000, P2, 1)]
        v = judge_round(self.rnd(spec), done(), [1, 2], 2)
        self.assertEqual(self.sides(v), [MARKER, MARKER])
        self.assertFalse(v.retryable)

    def test_p1_count_mismatch(self):
        spec = [(100, TRIG, 1)] + cycle(5000)
        v = judge_round(self.rnd(spec), done(), [1, 2], 2)
        self.assertEqual([str(x) for x in v.reasons], ["marker: P1 1 vs log 2"])


if __name__ == "__main__":
    unittest.main()
