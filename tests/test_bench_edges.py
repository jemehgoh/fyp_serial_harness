import unittest

import numpy as np

from tikuharness.bench.edges import (EDGE_DTYPE, FLAG_AFTER_GAP, EdgeExtractor,
                                     edge_times, extract_edges)


def wave(*levels_by_ch, n):
    """Samples from {ch: [(start, stop), ...]} high intervals."""
    s = np.zeros(n, np.uint8)
    for ch, spans in levels_by_ch[0].items():
        for a, b in spans:
            s[a:b] |= 1 << ch
    return s


def tup(e):
    return [(int(x["idx"]), int(x["ch"]), int(x["level"])) for x in e]


class EdgesTest(unittest.TestCase):
    def test_simple_pulse(self):
        s = wave({1: [(3, 7)]}, n=12)
        self.assertEqual(tup(extract_edges(s, [1])), [(3, 1, 1), (7, 1, 0)])

    def test_dtype_and_empty(self):
        e = extract_edges(np.zeros(10, np.uint8), [0, 1, 2])
        self.assertEqual(e.dtype, EDGE_DTYPE)
        self.assertEqual(len(e), 0)
        x = EdgeExtractor([0])
        self.assertEqual(len(x.feed([])), 0)
        self.assertIsNone(x.initial)

    def test_initial_level_is_not_an_edge(self):
        s = wave({0: [(0, 4)]}, n=8)
        x = EdgeExtractor([0, 1])
        self.assertEqual(tup(x.feed(s)), [(4, 0, 0)])
        self.assertEqual(x.initial, {0: 1, 1: 0})

    def test_simultaneous_channels_ordered(self):
        s = wave({0: [(5, 9)], 2: [(5, 9)], 1: [(5, 6)]}, n=12)
        self.assertEqual(tup(extract_edges(s, [0, 1, 2])),
                         [(5, 0, 1), (5, 1, 1), (5, 2, 1),
                          (6, 1, 0), (9, 0, 0), (9, 2, 0)])

    def test_unwatched_channels_ignored(self):
        s = wave({5: [(2, 4)], 1: [(3, 5)]}, n=8)
        self.assertEqual(tup(extract_edges(s, [1])), [(3, 1, 1), (5, 1, 0)])

    def test_edge_on_chunk_boundary(self):
        s = wave({1: [(4, 8)]}, n=12)
        whole = tup(extract_edges(s, [1]))
        for cut in range(1, 12):
            x = EdgeExtractor([1])
            got = tup(x.feed(s[:cut])) + tup(x.feed(s[cut:]))
            self.assertEqual(got, whole, f"cut at {cut}")
            self.assertEqual(x.index, 12)

    def test_many_tiny_chunks_equal_one(self):
        rng = np.random.default_rng(1)
        s = (rng.random(500) < 0.5).astype(np.uint8) \
            | ((rng.random(500) < 0.3).astype(np.uint8) << 2)
        whole = tup(extract_edges(s, [0, 2]))
        x = EdgeExtractor([0, 2])
        got = []
        i = 0
        while i < len(s):
            n = int(rng.integers(0, 9))
            got += tup(x.feed(s[i:i + n]))
            i += n
        self.assertEqual(got, whole)

    def test_gap_advances_index_and_flags_change(self):
        x = EdgeExtractor([1])
        a = x.feed(np.zeros(5, np.uint8))
        b = x.feed(np.array([0, 2, 2, 0], np.uint8), lost_before=10)
        self.assertEqual(len(a), 0)
        self.assertEqual(tup(b), [(16, 1, 1), (18, 1, 0)])
        self.assertEqual(int(b["flags"][0]), 0)
        self.assertEqual(x.gaps[0].idx, 5)
        self.assertEqual(x.gaps[0].count, 10)
        self.assertEqual(x.index, 19)

    def test_level_change_across_gap_is_flagged(self):
        x = EdgeExtractor([1])
        x.feed(np.zeros(5, np.uint8))
        e = x.feed(np.full(3, 2, np.uint8), lost_before=4)
        self.assertEqual(tup(e), [(9, 1, 1)])
        self.assertEqual(int(e["flags"][0]), FLAG_AFTER_GAP)

    def test_gap_reported_with_an_empty_chunk(self):
        x = EdgeExtractor([1])
        x.feed(np.zeros(5, np.uint8))
        self.assertEqual(len(x.feed([], lost_before=4)), 0)
        e = x.feed(np.full(3, 2, np.uint8))
        self.assertEqual(tup(e), [(9, 1, 1)])
        self.assertEqual(int(e["flags"][0]), FLAG_AFTER_GAP)

    def test_lost_before_first_chunk(self):
        x = EdgeExtractor([0])
        e = x.feed(np.array([1, 1, 0], np.uint8), lost_before=3)
        self.assertEqual(tup(e), [(5, 0, 0)])
        self.assertEqual(x.initial, {0: 1})
        self.assertEqual(int(e["flags"][0]), 0)

    def test_bad_channel(self):
        with self.assertRaises(ValueError):
            EdgeExtractor([8])

    def test_edge_times(self):
        s = wave({0: [(500, 1500)]}, n=2000)
        t = edge_times(extract_edges(s, [0]), 500e3)
        self.assertEqual(list(t), [0.001, 0.003])


if __name__ == "__main__":
    unittest.main()
