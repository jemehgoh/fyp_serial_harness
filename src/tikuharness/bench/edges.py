"""Turn a stream of logic-analyser samples into edges.

Pure numpy, no AD2 or pydwf, so it is testable without hardware. Samples are
uint8 words, one bit per channel. Time is the global sample index; divide by
the sample rate to get seconds.

An `EdgeExtractor` is fed the chunks in order and carries only the last sample
and the running index between them, so a capture of any length keeps edges
only, not samples. Samples the device lost are reported with the chunk that
follows them: they advance the index, and a level change across the loss is
emitted as an edge flagged `FLAG_AFTER_GAP` (its true time is somewhere in the
gap, so it is not to be trusted).
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

EDGE_DTYPE = np.dtype([
    ("idx", np.int64),     # global index of the first sample at the new level
    ("ch", np.uint8),      # channel (bit number)
    ("level", np.uint8),   # level after the edge, 0 or 1
    ("flags", np.uint8),
])

FLAG_AFTER_GAP = 1


@dataclass(frozen=True)
class Gap:
    idx: int     # global index of the first lost sample
    count: int   # number of lost samples


class EdgeExtractor:
    def __init__(self, channels: Iterable[int]):
        self.channels: Tuple[int, ...] = tuple(sorted(set(channels)))
        for ch in self.channels:
            if not 0 <= ch <= 7:
                raise ValueError(f"channel {ch} outside 0..7")
        self.index = 0                      # samples consumed, lost included
        self.gaps: List[Gap] = []
        self.initial: Optional[Dict[int, int]] = None  # levels at sample 0
        self._prev: Optional[int] = None
        self._gap_pending = False           # a loss not yet followed by data

    def feed(self, samples, lost_before: int = 0) -> np.ndarray:
        """Consume one chunk; `lost_before` samples were lost just ahead of it.

        Returns the new edges, ordered by index and then channel.
        """
        s = np.asarray(samples, dtype=np.uint8)
        if lost_before < 0:
            raise ValueError("lost_before < 0")
        if lost_before and self._prev is not None:
            self._gap_pending = True
        if lost_before:
            self.gaps.append(Gap(self.index, lost_before))
            self.index += lost_before
        if s.size == 0:
            return np.empty(0, EDGE_DTYPE)
        gap, self._gap_pending = self._gap_pending, False

        if self._prev is None:
            self.initial = {ch: int((s[0] >> ch) & 1) for ch in self.channels}
            before = np.concatenate(([s[0]], s[:-1]))
        else:
            before = np.concatenate(([self._prev], s[:-1]))
        changed = s ^ before

        parts = []
        for ch in self.channels:
            pos = np.flatnonzero((changed >> ch) & 1)
            if pos.size == 0:
                continue
            e = np.empty(pos.size, EDGE_DTYPE)
            e["idx"] = self.index + pos
            e["ch"] = ch
            e["level"] = (s[pos] >> ch) & 1
            e["flags"] = 0
            if gap and pos[0] == 0:
                e["flags"][0] = FLAG_AFTER_GAP
            parts.append(e)

        self.index += s.size
        self._prev = int(s[-1])
        if not parts:
            return np.empty(0, EDGE_DTYPE)
        out = np.concatenate(parts)
        return out[np.lexsort((out["ch"], out["idx"]))]


def extract_edges(samples, channels: Iterable[int]) -> np.ndarray:
    """One-shot helper: edges of a complete capture."""
    return EdgeExtractor(channels).feed(samples)


def edge_times(edges: np.ndarray, rate_hz: float) -> np.ndarray:
    return edges["idx"] / rate_hz
