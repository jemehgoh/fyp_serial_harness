"""The bench orchestrator (edge_bench_plan.md, step 7 item 3).

Loads the bench firmware, records TRIG/P1/P2 on the AD2 while pulsing TRIG once
per round, follows the firmware's serial log, judges every attempt with
`analysis.judge_round`, and saves the raw material (`run.json`, `edges.csv`,
`console.log`).  The summary tables are `report` (item 4).

An *attempt* is one TRIG pulse.  A logical round (1..rounds) may take several
attempts: a recording-only failure is repeated once (`retry`), and a timeout,
fatal error or reboot reloads the firmware and repeats the round once.
"""
from __future__ import annotations

import csv
import gc
import json
import logging
import os
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Optional

from . import analysis
from .console import BenchConsole, ready_mismatches

log = logging.getLogger(__name__)

READY_TIMEOUT_S = 30
SETTLE_S = 2.5            # TRIG to first P1 was measured at 2.39 s
ROUND_MARGIN_S = 10
TRIG_SEEN_TIMEOUT_S = 1.0
TAIL_S = 0.3              # let the AD2 see the tail of the round
TRIG_QUIET_S = 0.1


class BenchError(RuntimeError):
    pass


@dataclass
class Attempt:
    n: int                        # 1.. in the order made
    round: int                    # logical round, 1..rounds
    boot: int                     # firmware boot (0 = first), by reloads
    trig_idx: Optional[int] = None
    end_kind: str = "timeout"     # done | failed | fatal | ready | timeout
    fw_round: Optional[int] = None
    cycle_lines: int = 0
    valid: Optional[bool] = None
    reasons: List[str] = field(default_factory=list)
    action: str = ""              # accepted | retry-loss | reload-retry | abort


@dataclass
class RunResult:
    out_dir: Path
    attempts: List[Attempt]
    record: object                # RecordResult, or None if it never started
    status: str                   # complete | aborted: <why>
    rounds_wanted: int

    @property
    def accepted(self) -> List[Attempt]:
        return [a for a in self.attempts if a.action == "accepted"]

    @property
    def valid_rounds(self) -> int:
        return sum(1 for a in self.accepted if a.valid)


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def write_edges_csv(path: Path, rec) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "ch", "level", "flags", "t_s"])
        for e in rec.edges:
            w.writerow([int(e["idx"]), int(e["ch"]), int(e["level"]),
                        int(e["flags"]), "%.6f" % (int(e["idx"]) / rec.rate_hz)])


def run_bench(cfg, manifest: dict, board, rounds: int, rate_hz: float,
              out_dir: Path, *, port: Optional[str] = None,
              load_model: bool = False, load: bool = True, retry: bool = True,
              report: Optional[Callable[[Path], None]] = None,
              input_fn: Callable[[str], str] = input,
              out: Callable[[str], None] = print,
              console_factory=BenchConsole, ad2_factory=None,
              recorder_factory=None, sleep=time.sleep) -> RunResult:
    from ..board import require_bench_manifest
    require_bench_manifest(manifest)
    bench = manifest.get("bench", {})
    runs, period_ms = int(bench["runs"]), int(bench["period_ms"])
    round_timeout = SETTLE_S + runs * period_ms / 1000.0 + ROUND_MARGIN_S
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if ad2_factory is None:
        from .ad2 import Ad2
        ad2_factory = Ad2
    if recorder_factory is None:
        from .ad2 import Recorder
        recorder_factory = Recorder

    attempts: List[Attempt] = []
    state = {"status": "running", "rate_hz": None}
    run_json = out_dir / "run.json"

    def save_run():
        _atomic_json(run_json, {
            "schema": 1, "host_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rounds_wanted": rounds, "rate_hz_requested": rate_hz,
            "rate_hz": state["rate_hz"], "retry": retry, "load": load,
            "load_model": load_model, "status": state["status"],
            "record": state.get("record"),
            "channels": {"trig": cfg.ad2_trig, "p1": cfg.ad2_p1,
                         "p2": cfg.ad2_p2},
            "manifest": manifest,
            "attempts": [asdict(a) for a in attempts]})

    save_run()
    if load_model:
        out("power-cycle the board (DFU boot), then load the model")
        input_fn("press Enter when the board is power-cycled: ")
        board.load_model(manifest["model_blob"])
        input_fn("model written; power-cycle the board again, then press Enter: ")

    rec = None
    record = None
    with ExitStack() as stack:
        con = stack.enter_context(console_factory(
            port or cfg.port, cfg.bench_baud, out_dir / "console.log"))

        def boot_and_ready(first: bool) -> None:
            if first and not load:
                return                    # --no-load: already running
            since = con.mark()
            out("loading %s" % manifest["image"])
            board.load(manifest["image"])
            ready = con.wait_ready(READY_TIMEOUT_S, since)
            if ready is None:
                raise BenchError("no 'bench: ready' within %d s of the load"
                                 % READY_TIMEOUT_S)
            out(ready.text)
            bad = ready_mismatches(ready, manifest)
            if bad:
                raise BenchError("ready line does not match the manifest: "
                                 + "; ".join(bad))

        try:
            boot_and_ready(True)
            ad = stack.enter_context(ad2_factory(cfg.ad2_trig, cfg.ad2_p1,
                                                 cfg.ad2_p2))
            ad.trigger_init()
            sleep(0.1)
            rec = recorder_factory(ad, rate_hz)
            rec.start()
            state["rate_hz"] = rec.rate_hz
            sleep(0.2)
            gc_was = gc.isenabled()
            gc.disable()
            try:
                _drive(cfg, con, ad, rec, board, boot_and_ready, attempts,
                       rounds, runs, round_timeout, retry, out, sleep, save_run)
                state["status"] = "complete"
            except BenchError as e:
                state["status"] = "aborted: %s" % e
                out("ABORTED: %s" % e)
            finally:
                if gc_was:
                    gc.enable()
        except BenchError as e:
            state["status"] = "aborted: %s" % e
            out("ABORTED: %s" % e)
        finally:
            try:
                if rec is not None and rec.rate_hz is not None:
                    record = rec.stop()
            finally:
                if state["status"] == "running":
                    state["status"] = "aborted: interrupted"
                if record is not None:
                    write_edges_csv(out_dir / "edges.csv", record)
                    state["record"] = {
                        "samples": record.samples, "lost": record.lost,
                        "corrupt": record.corrupt,
                        "gaps": [asdict(g) for g in record.gaps],
                        "corrupt_events": record.corrupt_events}
                save_run()
    res = RunResult(out_dir, attempts, record, state["status"], rounds)
    if report is not None and record is not None:
        report(out_dir)
    out("%s: %d/%d valid rounds, %d attempt(s)" % (
        state["status"], res.valid_rounds, rounds, len(attempts)))
    return res


def _wait_trig_edge(rec, trig: int, n0: int, sleep) -> Optional[int]:
    """Index of the TRIG rise that appeared in the recording after `n0` edges."""
    end = time.monotonic() + TRIG_SEEN_TIMEOUT_S
    while True:
        e = rec.marks()[n0:]
        hit = e[(e["ch"] == trig) & (e["level"] == 1)]
        if len(hit):
            return int(hit[0]["idx"])
        if time.monotonic() >= end:
            return None
        sleep(0.01)


def _one_attempt(cfg, con, ad, rec, attempts, logical, runs, timeout, sleep):
    a = Attempt(n=len(attempts) + 1, round=logical, boot=len(con.earlier_boots))
    attempts.append(a)
    since = con.mark()
    reboots0 = con.reboots
    n0 = len(rec.marks())
    ad.pulse(10)
    a.trig_idx = _wait_trig_edge(rec, cfg.ad2_trig, n0, sleep)
    end = con.wait_for(lambda ln: ln.kind in ("fatal", "ready", "done", "failed"),
                       timeout, since)
    if end is not None:
        a.end_kind = end.kind
        if con.reboots != reboots0 and end.kind in ("done", "failed"):
            a.end_kind = "ready"          # round numbers went back: a reboot
        a.fw_round = end.round
    sleep(TAIL_S)
    fw = []
    if end is not None and end.kind in ("done", "failed") and a.end_kind == end.kind:
        r = con.rounds.get(end.round)
        fw = list(r.cycles) if r else []
    a.cycle_lines = len(fw)
    return a, end, fw


def _judge(cfg, rec, attempts, a, end, fw, runs):
    """Judge attempt `a` (the latest) against the recording so far."""
    snap = rec.snapshot()
    rs = analysis.split_rounds(snap, [x.trig_idx for x in attempts],
                               cfg.ad2_p1, cfg.ad2_p2)
    if a.end_kind == "timeout":
        end_ln = None
    elif end is not None and end.kind == a.end_kind:
        end_ln = end
    else:                                 # a reboot seen as a done/failed line
        end_ln = SimpleNamespace(kind=a.end_kind, fields={})
    v = analysis.judge_round(rs[-1], end_ln, fw, runs)
    a.valid = v.valid
    a.reasons = [str(r) for r in v.reasons]
    return v


def _drive(cfg, con, ad, rec, board, boot_and_ready, attempts, rounds, runs,
           timeout, retry, out, sleep, save_run):
    for logical in range(1, rounds + 1):
        loss_retried = reloaded = False
        while True:
            a, end, fw = _one_attempt(cfg, con, ad, rec, attempts, logical,
                                      runs, timeout, sleep)
            v = _judge(cfg, rec, attempts, a, end, fw, runs)
            out("round %d attempt %d: %s%s" % (
                logical, a.n, a.end_kind,
                "" if v.valid else "  INVALID: " + "; ".join(a.reasons)))
            if a.end_kind in ("done", "failed"):
                if v.retryable and retry and not loss_retried:
                    loss_retried = True
                    a.action = "retry-loss"
                else:
                    a.action = "accepted"
                save_run()
                if a.action == "accepted":
                    break
                continue
            # timeout, fatal or reboot: reload and retry the round once
            if reloaded:
                a.action = "abort"
                save_run()
                raise BenchError("round %d failed again after a reload (%s)"
                                 % (logical, a.end_kind))
            reloaded = True
            a.action = "reload-retry"
            save_run()
            boot_and_ready(False)
