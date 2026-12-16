"""Split a recording into rounds and cycles and assign the stage boundaries.

Pure numpy over `RecordResult.edges`; no AD2, pydwf or serial (edge_bench_plan.md,
step 7 item 1).  A cycle is one P1 pulse; its four P2 edges are B1..B4 and P1's
rise is B0.  Times are sample indices; `rate_hz` converts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

B4_TOL = 2                      # samples between P2's last fall and P1's fall


@dataclass
class Cycle:
    b: List[int]                # B0..B4 as sample indices (B4 = last P2 edge)
    p1_fall: int
    valid: bool
    reason: str = ""

    def stages_ms(self, rate_hz: float) -> List[float]:
        return [(self.b[i + 1] - self.b[i]) * 1e3 / rate_hz for i in range(4)]

    def e2e_ms(self, rate_hz: float) -> float:
        return (self.p1_fall - self.b[0]) * 1e3 / rate_hz


@dataclass
class Round:
    trig_idx: Optional[int]     # None: the attempt's TRIG edge was not recorded
    lo: int = 0                 # span [lo, hi) in sample indices
    hi: int = 0
    delay_ms: Optional[float] = None   # TRIG rise to first P1 rise
    cycles: List[Cycle] = field(default_factory=list)
    stray_p2: int = 0           # P2 edges outside every P1 pulse
    unpaired_p1: int = 0
    clean: bool = True          # no lost or corrupt sample in the span

    @property
    def valid_cycles(self) -> int:
        return sum(c.valid for c in self.cycles)


def trig_rises(result, trig: int) -> List[int]:
    e = result.edges
    return [int(i) for i in e[(e["ch"] == trig) & (e["level"] == 1)]["idx"]]


def _channel(edges, ch, lo, hi):
    m = (edges["ch"] == ch) & (edges["idx"] >= lo) & (edges["idx"] < hi)
    return edges[m]


def split_cycles(edges, lo: int, hi: int, p1: int, p2: int,
                 tol: int = B4_TOL) -> Tuple[List[Cycle], int, int]:
    """Cycles in [lo, hi): (cycles, stray P2 edges, unpaired P1 edges)."""
    a = _channel(edges, p1, lo, hi)
    b = _channel(edges, p2, lo, hi)
    used = np.zeros(len(b), bool)
    cycles: List[Cycle] = []
    unpaired = 0
    i = 0
    while i < len(a):
        if a[i]["level"] == 1 and i + 1 < len(a) and a[i + 1]["level"] == 0:
            rise, fall = int(a[i]["idx"]), int(a[i + 1]["idx"])
            sel = (b["idx"] >= rise) & (b["idx"] <= fall + tol)
            used |= sel
            p = b[sel]
            levels = [int(x) for x in p["level"]]
            idx = [int(x) for x in p["idx"]]
            if len(p) != 4:
                c = Cycle([rise] * 5, fall, False, "%d P2 edges, want 4" % len(p))
            elif levels != [1, 0, 1, 0]:
                c = Cycle([rise] + idx, fall, False, "P2 order %s" % levels)
            elif abs(idx[3] - fall) > tol:
                c = Cycle([rise] + idx, fall, False,
                          "B4 skew %d samples" % (idx[3] - fall))
            else:
                c = Cycle([rise] + idx, fall, True)
            cycles.append(c)
            i += 2
        else:
            unpaired += 1
            i += 1
    return cycles, int((~used).sum()), unpaired


def split_rounds(result, trig_idxs: Sequence[Optional[int]],
                 p1: int, p2: int, tol: int = B4_TOL) -> List[Round]:
    """One Round per attempt.  `trig_idxs[k]` is attempt k's TRIG rise (sample
    index) or None if it was not seen.  A round's span runs from its TRIG rise
    to the next seen TRIG rise, or the end of the recording."""
    seen = sorted(t for t in trig_idxs if t is not None)
    rounds = []
    for t in trig_idxs:
        if t is None:
            rounds.append(Round(None))
            continue
        later = [s for s in seen if s > t]
        hi = later[0] if later else int(result.samples)
        r = Round(int(t), int(t), int(hi), clean=result.clean(int(t), int(hi)))
        r.cycles, r.stray_p2, r.unpaired_p1 = split_cycles(
            result.edges, r.lo, r.hi, p1, p2, tol)
        if r.cycles:
            r.delay_ms = (r.cycles[0].b[0] - r.lo) * 1e3 / result.rate_hz
        rounds.append(r)
    return rounds


def match_firmware(cycles: Sequence[Cycle], fw_lines: Sequence) -> Tuple[
        List[Tuple[Cycle, object]], str]:
    """Pair cycles with the `bench: cycle=` lines in order.  Only done when the
    counts are equal; otherwise ([], reason): no pairing is attempted."""
    if len(cycles) != len(fw_lines):
        return [], "P1 %d vs log %d" % (len(cycles), len(fw_lines))
    return list(zip(cycles, fw_lines)), ""


# -- validity (edge_bench_plan.md, step 7 item 2) -----------------------

AD2, FIRMWARE, MARKER = "ad2", "firmware", "marker"


@dataclass(frozen=True)
class Reason:
    side: str       # AD2: recording trouble; FIRMWARE: the board's own report;
                    # MARKER: a bad pulse pattern on a clean recording
    text: str

    def __str__(self) -> str:
        return "%s: %s" % (self.side, self.text)


@dataclass
class Verdict:
    reasons: List[Reason] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.reasons

    @property
    def retryable(self) -> bool:
        """Invalid for recording reasons only, so a second try can help."""
        return bool(self.reasons) and all(r.side == AD2 for r in self.reasons)


def judge_round(rnd: Round, end, fw_cycles: Sequence, runs: int) -> Verdict:
    """Is this round usable?

    `end` is the round's closing log line (`.kind`, `.fields`), or None when
    the wait timed out; `kind` may also be fatal or ready (a reboot).
    `fw_cycles` are the round's `bench: cycle=` lines; `runs` is the manifest's
    cycles per round.  On an unclean recording the pulse-pattern checks are
    skipped, since the loss explains them, so the verdict is then AD2-only
    unless the firmware itself reported a problem.
    """
    v = Verdict()
    add = lambda side, text: v.reasons.append(Reason(side, text))

    # the firmware's side
    if end is None:
        add(FIRMWARE, "no done/failed line before the timeout")
    elif end.kind != "done":
        add(FIRMWARE, "round ended with %s" % end.kind)
    else:
        f = end.fields
        cycles = f.get("cycles")
        if f.get("skipped") != 0:
            add(FIRMWARE, "skipped=%s" % f.get("skipped"))
        if f.get("stray") != 0:
            add(FIRMWARE, "stray=%s" % f.get("stray"))
        if cycles != runs:
            add(FIRMWARE, "done cycles=%s, manifest runs=%d" % (cycles, runs))
        if len(fw_cycles) != cycles:
            add(FIRMWARE, "%d cycle lines for cycles=%s" % (len(fw_cycles), cycles))

    # the recording
    if rnd.trig_idx is None:
        add(AD2, "TRIG edge not recorded")
        return v
    if not rnd.clean:
        add(AD2, "lost or corrupt samples in the round")
        return v

    # the pulse pattern, on a clean recording
    want = len(fw_cycles) if end is not None and end.kind == "done" else runs
    if len(rnd.cycles) != want:
        add(MARKER, "P1 %d vs log %d" % (len(rnd.cycles), want))
    bad = [c for c in rnd.cycles if not c.valid]
    if bad:
        add(MARKER, "%d bad cycle(s), first: %s" % (len(bad), bad[0].reason))
    if rnd.stray_p2:
        add(MARKER, "%d stray P2 edge(s)" % rnd.stray_p2)
    if rnd.unpaired_p1:
        add(MARKER, "%d unpaired P1 edge(s)" % rnd.unpaired_p1)
    return v
