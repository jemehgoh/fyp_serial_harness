"""`tikuharness ad2-check`: the step 5 board check (edge_bench_plan.md).

With the bench image already loaded, pulse TRIG a few times while the AD2
records, count the serial log's rounds, then compare what the AD2 saw (P1
pulses, P2 edges, stage widths) with what the firmware logged. The splitting
lives in analysis.py.
"""
from __future__ import annotations

import time
from typing import List

from .analysis import Round, split_rounds, trig_rises

STAGES = ("capture", "prep", "npu", "post")
READY_TIMEOUT_S = 30


def analyze(result, trig: int, p1: int, p2: int, tol: int = 2) -> List[Round]:
    """One Round per TRIG rising edge in the recording."""
    return split_rounds(result, trig_rises(result, trig), p1, p2, tol)


# -- serial log: bench/console.py (parse_bench_line kept importable here) --

from .console import BenchConsole, parse_bench_line, ready_mismatches  # noqa: E402,F401


# -- the check ---------------------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def run_one_rate(cfg, rate_hz: float, rounds: int, timeout: float,
                 con: BenchConsole, out=print):
    from .ad2 import Ad2, Recorder
    base = max(con.rounds, default=0)     # firmware round numbers, this boot
    with Ad2(cfg.ad2_trig, cfg.ad2_p1, cfg.ad2_p2) as ad:
        ad.trigger_init()
        rec = Recorder(ad, rate_hz)
        rec.start()
        time.sleep(0.2)
        got = []
        try:
            for k in range(rounds):
                since = con.mark()
                ad.pulse(10)
                end = con.wait_round_end(base + k + 1, timeout, since)
                if end is None or end.kind not in ("done", "failed"):
                    out("  round %d: %s" % (base + k + 1,
                        "no done/failed line in %.0f s" % timeout if end is None
                        else "ended by: " + end.text))
                    got.append(None)
                    break
                got.append(end)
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
        fw_cycles = int(g.fields.get("cycles", -1)) if g else -1
        r = con.rounds.get(base + k + 1)
        fw = [c.fields for c in r.cycles] if r else []
        match = (len(rep.cycles) == fw_cycles)
        good = (match and rep.valid_cycles == len(rep.cycles) and
                rep.stray_p2 == 0 and rep.unpaired_p1 == 0 and rep.clean and
                g is not None and g.kind == "done")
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
            d["prep"].append(st[1] - float(f.get("prep_ms", float("nan"))))
            d["npu"].append(st[2] - float(f.get("npu_ms", float("nan"))))
        if d["prep"]:
            out("    AD2 - firmware (ms), mean/max: " + ", ".join(
                "%s %+.3f/%+.3f" % (n, _mean(v), max(v, key=abs))
                for n, v in d.items()))
        else:
            out("    AD2 - firmware: no clean cycles")
    means = {s: _mean(v) for s, v in stage_ms.items()}
    out("  stage means (ms): " + ", ".join("%s %.3f" % (s, means[s]) for s in STAGES))
    return ok, means


def run_check(cfg, rates, rounds, timeout, port, log_path=None, manifest=None,
              board=None, out=print) -> int:
    """With `manifest`, `board.load()` runs with the console already open and
    the ready line is checked against it; otherwise the image must be loaded."""
    with BenchConsole(port, cfg.bench_baud, log_path) as con:
        if manifest is not None:
            since = con.mark()
            out("loading %s" % manifest["image"])
            board.load(manifest["image"])
            ready = con.wait_ready(READY_TIMEOUT_S, since)
            if ready is None:
                out("no 'bench: ready' within %d s of the load" % READY_TIMEOUT_S)
                out("RESULT: FAIL")
                return 1
            out(ready.text)
            bad = ready_mismatches(ready, manifest)
            if bad:
                out("ready line does not match the manifest: " + "; ".join(bad))
                out("RESULT: FAIL")
                return 1
        else:
            time.sleep(0.3)
        all_means, ok = {}, True
        for r in rates:
            good, means = run_one_rate(cfg, r, rounds, timeout, con, out)
            ok &= good
            all_means[r] = means
        if len(rates) > 1:
            lo, hi = all_means[rates[0]], all_means[rates[-1]]
            out("rate comparison (ms; capture varies by itself, compare the rest):")
            for s in STAGES:
                out("  %-8s %.3f vs %.3f  diff %.3f" % (s, lo[s], hi[s], abs(lo[s] - hi[s])))
        if con.reboots:
            out("board rebooted %d time(s) during the check" % con.reboots)
            ok = False
        if log_path:
            out("console log: %s" % log_path)
        out("RESULT: %s" % ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
