"""`tikuharness ad2-check`: the step 5 board check (edge_bench_plan.md).

With the bench image already loaded, pulse TRIG a few times while the AD2
records, count the serial log's rounds, then compare what the AD2 saw (P1
pulses, P2 edges, stage widths) with what the firmware logged. `analyze()` is a
throwaway splitter for this check; the orchestrator's (step 7) replaces it.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

STAGES = ("capture", "prep", "npu", "post")


@dataclass
class CycleReport:
    b: List[int]                 # B0..B4 as sample indices (B4 = last P2 edge)
    p1_fall: int
    valid: bool
    reason: str = ""

    def stages_ms(self, rate_hz: float) -> List[float]:
        return [(self.b[i + 1] - self.b[i]) * 1e3 / rate_hz for i in range(4)]

    def e2e_ms(self, rate_hz: float) -> float:
        return (self.p1_fall - self.b[0]) * 1e3 / rate_hz


@dataclass
class RoundReport:
    trig_idx: int
    delay_ms: Optional[float]    # TRIG rise to first P1 rise
    cycles: List[CycleReport] = field(default_factory=list)
    stray_p2: int = 0            # P2 edges outside every P1 pulse
    unpaired_p1: int = 0
    clean: bool = True

    @property
    def valid_cycles(self) -> int:
        return sum(c.valid for c in self.cycles)


def _edges(edges, ch, lo, hi):
    m = (edges["ch"] == ch) & (edges["idx"] >= lo) & (edges["idx"] < hi)
    return edges[m]


def analyze(result, trig: int, p1: int, p2: int, tol: int = 2) -> List[RoundReport]:
    """One RoundReport per TRIG rising edge; `tol` in samples (B4 coincidence)."""
    e = result.edges
    trigs = e[(e["ch"] == trig) & (e["level"] == 1)]["idx"]
    reports = []
    for r, t0 in enumerate(trigs):
        t1 = trigs[r + 1] if r + 1 < len(trigs) else result.samples
        rep = RoundReport(int(t0), None, clean=result.clean(int(t0), int(t1)))
        a = _edges(e, p1, t0, t1)
        b = _edges(e, p2, t0, t1)
        # pair P1 rises with the next fall
        i, used = 0, np.zeros(len(b), bool)
        while i < len(a):
            if a[i]["level"] == 1 and i + 1 < len(a) and a[i + 1]["level"] == 0:
                rise, fall = int(a[i]["idx"]), int(a[i + 1]["idx"])
                sel = (b["idx"] >= rise) & (b["idx"] <= fall + tol)
                used |= sel
                p = b[sel]
                levels = [int(x) for x in p["level"]]
                if len(p) != 4:
                    c = CycleReport([rise] * 5, fall, False,
                                    "%d P2 edges, want 4" % len(p))
                elif levels != [1, 0, 1, 0]:
                    c = CycleReport([rise] + [int(x) for x in p["idx"]], fall,
                                    False, "P2 order %s" % levels)
                elif abs(int(p[3]["idx"]) - fall) > tol:
                    c = CycleReport([rise] + [int(x) for x in p["idx"]], fall,
                                    False, "B4 skew %d samples"
                                    % (int(p[3]["idx"]) - fall))
                else:
                    c = CycleReport([rise] + [int(x) for x in p["idx"]], fall, True)
                rep.cycles.append(c)
                i += 2
            else:
                rep.unpaired_p1 += 1
                i += 1
        rep.stray_p2 = int((~used).sum())
        if rep.cycles:
            rep.delay_ms = (rep.cycles[0].b[0] - int(t0)) * 1e3 / result.rate_hz
        reports.append(rep)
    return reports


# -- serial log ------------------------------------------------------

_KV = re.compile(r"(\w+)=(\S+)")


def parse_bench_line(line: str) -> Optional[Dict[str, str]]:
    """'bench: round=1 done cycles=10' -> {'_': 'done', 'round': '1', ...}"""
    line = line.strip()
    if not line.startswith("bench:"):
        return None
    body = line[6:].strip()
    d = dict(_KV.findall(body))
    words = [w for w in body.split() if "=" not in w]
    d["_"] = words[0] if words else ""
    return d


class LogReader:
    """Reads the bench firmware's log on a thread, keeps the `bench:` lines."""

    def __init__(self, port: str, baud: int):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.lines: List[str] = []
        self.rounds: List[Dict[str, str]] = []   # done/failed, in order
        self.cycles: List[List[Dict[str, str]]] = [[]]   # per round
        self.fatal = False
        self._cv = threading.Condition()
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        buf = b""
        while not self._stop:
            try:
                buf += self.ser.read(256)
            except Exception:
                return
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("ascii", "replace").rstrip("\r")
                d = parse_bench_line(line)
                with self._cv:
                    self.lines.append(line)
                    if d is not None:
                        if "cycle" in d:
                            self.cycles[-1].append(d)
                        elif "round" in d and d["_"] in ("done", "failed"):
                            self.rounds.append(d)
                            self.cycles.append([])
                        elif d["_"] == "fatal" or "fatal" in line:
                            self.fatal = True
                    self._cv.notify_all()

    def wait_round(self, n: int, timeout: float) -> Optional[Dict[str, str]]:
        """The n-th (1-based, this session) done/failed line, or None."""
        end = time.monotonic() + timeout
        with self._cv:
            while len(self.rounds) < n and not self.fatal:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(left)
            return self.rounds[n - 1] if len(self.rounds) >= n else None

    def close(self):
        self._stop = True
        self._t.join(1)
        self.ser.close()


# -- the check ---------------------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def run_one_rate(cfg, rate_hz: float, rounds: int, timeout: float, log: LogReader,
                 out=print):
    from .ad2 import Ad2, Recorder
    base = len(log.rounds)
    with Ad2(cfg.ad2_trig, cfg.ad2_p1, cfg.ad2_p2) as ad:
        ad.trigger_init()
        rec = Recorder(ad, rate_hz)
        rec.start()
        time.sleep(0.2)
        got = []
        try:
            for k in range(rounds):
                ad.pulse(10)
                got.append(log.wait_round(base + k + 1, timeout))
                if got[-1] is None:
                    out("  round %d: no done/failed line in %.0f s" % (k + 1, timeout))
                    break
                time.sleep(0.3)      # let the AD2 see the tail of the round
        finally:
            res = rec.stop()
    reps = analyze(res, cfg.ad2_trig, cfg.ad2_p1, cfg.ad2_p2)
    ok = len(reps) == rounds and all(g is not None for g in got)
    out("rate %.0f S/s: %d samples, lost %d, corrupt %d, %d TRIG pulses seen"
        % (res.rate_hz, res.samples, res.lost, res.corrupt, len(reps)))
    ok &= len(reps) == rounds
    stage_ms = {s: [] for s in STAGES}
    for k, rep in enumerate(reps):
        g = got[k] if k < len(got) else None
        fw_cycles = int(g["cycles"]) if g and g.get("cycles") else -1
        fw = log.cycles[base + k] if base + k < len(log.cycles) else []
        match = (len(rep.cycles) == fw_cycles)
        good = (match and rep.valid_cycles == len(rep.cycles) and
                rep.stray_p2 == 0 and rep.unpaired_p1 == 0 and rep.clean and
                g is not None and g["_"] == "done")
        ok &= good
        out("  round %d: P1 pulses %d (log %s), valid %d, stray P2 %d, "
            "TRIG->P1 %s ms, AD2 %s%s"
            % (k + 1, len(rep.cycles), fw_cycles, rep.valid_cycles, rep.stray_p2,
               "-" if rep.delay_ms is None else "%.0f" % rep.delay_ms,
               "clean" if rep.clean else "LOSS/CORRUPT",
               "" if good else "   <-- FAIL"))
        for c in rep.cycles:
            if not c.valid:
                out("    bad cycle at sample %d: %s" % (c.b[0], c.reason))
        # firmware cross-check, per cycle in order (clean rounds only)
        d = {"prep": [], "npu": []}
        for c, f in zip(rep.cycles, fw):
            if not c.valid or not rep.clean:
                continue
            st = c.stages_ms(res.rate_hz)
            for name, v in zip(STAGES, st):
                stage_ms[name].append(v)
            d["prep"].append(st[1] - float(f.get("prep_ms", "nan")))
            d["npu"].append(st[2] - float(f.get("npu_ms", "nan")))
        if d["prep"]:
            out("    AD2 - firmware (ms), mean/max: " + ", ".join(
                "%s %+.3f/%+.3f" % (n, _mean(v), max(v, key=abs))
                for n, v in d.items()))
        else:
            out("    AD2 - firmware: no clean cycles")
    means = {s: _mean(v) for s, v in stage_ms.items()}
    out("  stage means (ms): " + ", ".join("%s %.3f" % (s, means[s]) for s in STAGES))
    return ok, means


def run_check(cfg, rates, rounds, timeout, port, out=print) -> int:
    log = LogReader(port, cfg.bench_baud)
    try:
        time.sleep(0.3)
        all_means, ok = {}, True
        for r in rates:
            good, means = run_one_rate(cfg, r, rounds, timeout, log, out)
            ok &= good
            all_means[r] = means
        if len(rates) > 1:
            lo, hi = all_means[rates[0]], all_means[rates[-1]]
            out("rate comparison (ms; capture varies by itself, compare the rest):")
            for s in STAGES:
                out("  %-8s %.3f vs %.3f  diff %.3f" % (s, lo[s], hi[s], abs(lo[s] - hi[s])))
        out("RESULT: %s" % ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    finally:
        log.close()
