"""Turn RESULT's timing_t into microseconds and sample flags (section 8.2)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from . import wire

REGIONS = ("npu", "nms", "feat", "disc", "crop")
XCHECK_REL_TOL = 0.01           # 1 %
XCHECK_MIN_TICKS = 2            # allowance on short regions


@dataclass
class TimingSample:
    us: dict = field(default_factory=dict)   # region -> µs, or None if not measured
    xcheck_failed: bool = False     # CYCCNT and the reference timer disagree
    npu_from_ref: bool = False      # us["npu"] is the reference-timer time
    irq_flagged: bool = False       # unexpected interrupts during REGION_NPU
    irq_unknown: bool = False       # firmware doesn't count interrupts
    irq_npu: int = 0

    @property
    def flagged(self) -> bool:
        """Leave out of latency statistics (keep for accuracy)."""
        return self.xcheck_failed or self.irq_flagged

    def row(self) -> dict:
        """A flat dict for timing.csv."""
        out = {"%s_us" % r: self.us.get(r) for r in REGIONS}
        out.update(xcheck_failed=int(self.xcheck_failed),
                   npu_from_ref=int(self.npu_from_ref),
                   irq_npu=self.irq_npu if not self.irq_unknown else "",
                   irq_flagged=int(self.irq_flagged),
                   flagged=int(self.flagged))
        return out


def reduce(t: wire.Timing, prof_overhead: int, irq_counted: bool) -> TimingSample:
    """Per-region µs after subtracting the profiler overhead, plus flags."""
    s = TimingSample(irq_npu=t.irq_npu, irq_unknown=not irq_counted)
    if not t.cpu_hz:
        s.us = {r: None for r in REGIONS}
        return s
    for n, r in enumerate(REGIONS):
        if t.valid >> n & 1:
            cyc = max(t.cyc[n] - prof_overhead, 0)
            s.us[r] = cyc * 1e6 / t.cpu_hz
        else:
            s.us[r] = None

    if t.valid & 1 and t.tim_hz:
        t_cyc = t.cyc[0] / t.cpu_hz
        t_ref = t.tim_npu / t.tim_hz
        tol = max(XCHECK_REL_TOL * t_ref, XCHECK_MIN_TICKS / t.tim_hz)
        if abs(t_cyc - t_ref) > tol:
            s.xcheck_failed = True
            s.npu_from_ref = True
            s.us["npu"] = t_ref * 1e6
    s.irq_flagged = irq_counted and t.irq_npu > 0
    return s


def npu_ms(t: wire.Timing) -> Optional[float]:
    """Raw REGION_NPU time in ms, for quick printing."""
    if not (t.valid & 1 and t.cpu_hz):
        return None
    return t.cyc[0] * 1e3 / t.cpu_hz
