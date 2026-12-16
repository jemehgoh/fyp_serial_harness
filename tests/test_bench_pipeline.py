import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from tikuharness.bench.ad2 import RecordResult
from tikuharness.bench.edges import EDGE_DTYPE, Gap
from tikuharness.bench import report
from tikuharness.bench.console import parse_line
from tikuharness.bench.pipeline import BenchError, run_bench

TRIG, P1, P2 = 0, 1, 2
RATE = 100e3
RUNS = 2


class World:
    """Fake AD2, recorder, console and board sharing one script.

    `script` has one entry per TRIG pulse: ok | failed | silent | lost |
    corrupt | notrig | reboot | midreboot | fatal | rebootdone.  Each pulse
    appends edges to the recording and real-format lines to the console (and
    to console.log, so `report.write` can replay the run).  The console's
    boot and reboot bookkeeping follows `BenchConsole._add`."""

    def __init__(self, script):
        self.script = list(script)
        self.idx = 1000
        self.edges = []
        self.gaps = []
        self.corrupt = []
        self.lines = []
        self.round = 0
        self.reboots = 0
        self.readies = 0
        self.earlier_boots = []
        self.rounds = {}
        self.last_round = 0
        self.loads = 0
        self.events = []
        self.log = None

    # console
    def say(self, text):
        kind, rnd, fields = parse_line(text)
        ln = NS(seq=len(self.lines), kind=kind, round=rnd, fields=fields,
                text=text)
        self.lines.append(ln)
        if self.log is not None:
            self.log.write("2026-12-15T10:00:00.000 +0.0 %s\n" % text)
            self.log.flush()
        if kind == "ready":
            if self.readies:
                self.reboots += 1
            self.readies += 1
            self._new_boot()
        elif rnd is not None:
            if rnd < self.last_round:
                self.reboots += 1
                self._new_boot()
            self.last_round = rnd
            self.rounds.setdefault(rnd, NS(cycles=[]))
        elif kind == "cycle" and self.last_round in self.rounds:
            self.rounds[self.last_round].cycles.append(ln)
        return ln

    def _new_boot(self):
        if self.rounds:
            self.earlier_boots.append(self.rounds)
            self.rounds = {}
        self.last_round = 0

    def mark(self):
        return len(self.lines)

    def wait_for(self, pred, timeout, since=None):
        for ln in self.lines[since or 0:]:
            if pred(ln):
                return ln
        return None

    def wait_ready(self, timeout, since=None):
        return self.wait_for(lambda ln: ln.kind == "ready", timeout, since)

    def boot(self):
        self.round = 0
        self.say("bench: ready build=x nn=192 runs=%d period_ms=1000 "
                 "keep_stream=0 pipe2=0" % RUNS)

    def load(self, image=None):
        self.loads += 1
        self.events.append("load")
        self.boot()

    def edge(self, i, ch, lv):
        self.edges.append((i, ch, lv, 0))

    def pulse(self, width_ms=10):
        act = self.script.pop(0)
        self.idx += 5000
        if act != "notrig":
            self.edge(self.idx, TRIG, 1)
        if act == "silent":
            return
        if act == "reboot":
            self.boot()
            return
        self.round += 1
        if act == "rebootdone":     # rebooted, ready line missed: round 1 again
            self.round = 1
        self.say("bench: round=%d start" % self.round)
        t = self.idx + 20000
        for c in range(RUNS):
            for i, ch, lv in ((t, P1, 1), (t + 2000, P2, 1), (t + 2100, P2, 0),
                              (t + 6100, P2, 1), (t + 6120, P2, 0),
                              (t + 6120, P1, 0)):
                self.edge(i, ch, lv)
            self.say("bench: cycle=%d cap_ms=20 prep_ms=0.99 npu_ms=40.0 "
                     "post_ms=0.19 total_ms=61 dets=1 top=59:84" % c)
            t += 10000
            if act == "midreboot" and c == 0:
                self.idx = t
                self.boot()
                return
        self.idx = t
        if act == "lost":
            self.gaps.append(Gap(self.idx - 15000, 40))
        if act == "corrupt":
            self.corrupt.append((self.idx - 15000, 30))
        if act == "fatal":
            self.say("bench: fatal error=-9")
        elif act == "failed":
            self.say("bench: round=%d failed error=-6" % self.round)
        else:
            self.say("bench: round=%d done cycles=%d skipped=0 stray=0 "
                     "ignored_trig=0 npu_runs=%d npu_ms_min=1 npu_ms_max=2"
                     % (self.round, RUNS, RUNS * self.round))

    # ad2 / recorder
    def trigger_init(self):
        self.events.append("trigger_init")

    def marks(self):
        return self.edge_array()

    def edge_array(self):
        e = np.zeros(len(self.edges), EDGE_DTYPE)
        for i, x in enumerate(self.edges):
            e[i] = x
        return e

    def snapshot(self):
        return RecordResult(self.edge_array(), RATE, self.idx + 5000, 0, 0,
                            list(self.gaps), list(self.corrupt), {})

    def start(self):
        self.events.append("rec.start")

    def stop(self):
        self.events.append("rec.stop")
        return self.snapshot()


class FakeAd2:
    def __init__(self, world):
        self.w = world

    def __call__(self, trig, p1, p2):
        return self

    def __enter__(self):
        self.w.events.append("ad2.open")
        return self

    def __exit__(self, *a):
        self.w.events.append("ad2.close")

    def trigger_init(self):
        self.w.trigger_init()

    def pulse(self, width_ms=10):
        self.w.pulse(width_ms)


class FakeRecorder:
    def __init__(self, w):
        self.w, self.rate_hz = w, RATE

    def __call__(self, ad, rate):
        return self

    def start(self):
        self.w.start()

    def marks(self):
        return self.w.marks()

    def snapshot(self):
        return self.w.snapshot()

    def stop(self):
        return self.w.stop()


class FakeConsoleFactory:
    def __init__(self, w):
        self.w = w

    def __call__(self, port, baud, log):
        w = self.w
        w.events.append("console.open")
        w.log = open(log, "w", encoding="utf-8")
        return _Con(w)


class _Con:
    def __init__(self, w):
        self.w = w

    def __getattr__(self, n):
        return getattr(self.w, n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.w.events.append("console.close")
        self.w.log.close()


CFG = NS(port="X", bench_baud=115200, ad2_trig=TRIG, ad2_p1=P1, ad2_p2=P2)
MANIFEST = {"app": "edge-bench", "image": "img.bin", "in_width": 192,
            "bench": {"runs": RUNS, "period_ms": 1000, "keep_stream": False}}


def go(script, rounds=2, **kw):
    w = World(script)
    with tempfile.TemporaryDirectory() as d:
        board = NS(load=w.load, load_model=lambda blob: w.events.append("model"))
        res = run_bench(CFG, MANIFEST, board, rounds, RATE, Path(d) / "run",
                        console_factory=FakeConsoleFactory(w),
                        ad2_factory=FakeAd2(w), recorder_factory=FakeRecorder(w),
                        out=lambda s: None, sleep=lambda s: None, **kw)
        run = json.loads((Path(d) / "run" / "run.json").read_text())
        edges_csv = (Path(d) / "run" / "edges.csv").read_text()
    return w, res, run, edges_csv


class PipelineTest(unittest.TestCase):
    def test_clean_run(self):
        w, res, run, csv_text = go(["ok", "ok"])
        self.assertEqual(res.status, "complete")
        self.assertEqual((res.valid_rounds, len(res.attempts)), (2, 2))
        self.assertEqual([a.action for a in res.attempts], ["accepted"] * 2)
        self.assertEqual(run["status"], "complete")
        self.assertEqual(len(run["attempts"]), 2)
        self.assertTrue(csv_text.startswith("idx,ch,level,flags,t_s"))
        self.assertEqual(w.events[:5], ["console.open", "load", "ad2.open",
                                        "trigger_init", "rec.start"])
        self.assertEqual(w.events[-3:], ["rec.stop", "ad2.close", "console.close"])

    def test_failed_round_is_kept_not_retried(self):
        w, res, _, _ = go(["failed", "ok"])
        self.assertEqual(len(res.attempts), 2)
        self.assertEqual(res.attempts[0].end_kind, "failed")
        self.assertFalse(res.attempts[0].valid)
        self.assertEqual(res.valid_rounds, 1)

    def test_loss_retried_once_both_kept(self):
        w, res, _, _ = go(["lost", "ok", "ok"])
        self.assertEqual([a.action for a in res.attempts],
                         ["retry-loss", "accepted", "accepted"])
        self.assertEqual([a.round for a in res.attempts], [1, 1, 2])
        self.assertEqual(res.valid_rounds, 2)

    def test_loss_twice_is_accepted_invalid(self):
        w, res, _, _ = go(["lost", "lost", "ok"])
        self.assertEqual([a.action for a in res.attempts],
                         ["retry-loss", "accepted", "accepted"])
        self.assertEqual(res.valid_rounds, 1)

    def test_no_retry_flag(self):
        w, res, _, _ = go(["lost", "ok"], retry=False)
        self.assertEqual(len(res.attempts), 2)
        self.assertEqual(res.valid_rounds, 1)

    def test_timeout_reloads_and_retries(self):
        w, res, _, _ = go(["silent", "ok", "ok"])
        self.assertEqual(w.events.count("load"), 2)
        self.assertEqual([a.action for a in res.attempts],
                         ["reload-retry", "accepted", "accepted"])
        self.assertEqual(res.attempts[0].end_kind, "timeout")
        self.assertEqual(res.valid_rounds, 2)

    def test_reboot_ready_reloads(self):
        w, res, _, _ = go(["reboot", "ok", "ok"])
        self.assertEqual(res.attempts[0].end_kind, "ready")
        self.assertEqual(res.attempts[0].action, "reload-retry")
        self.assertEqual(res.valid_rounds, 2)

    def test_second_failure_aborts_and_still_writes(self):
        w, res, run, csv_text = go(["silent", "silent", "ok"])
        self.assertTrue(res.status.startswith("aborted"))
        self.assertEqual(res.attempts[-1].action, "abort")
        self.assertTrue(run["status"].startswith("aborted"))
        self.assertIn("rec.stop", w.events)
        self.assertTrue(csv_text)

    def test_missing_trig_edge_is_ad2_reason_and_retried(self):
        w, res, _, _ = go(["notrig", "ok", "ok"])
        self.assertIsNone(res.attempts[0].trig_idx)
        self.assertEqual(res.attempts[0].action, "retry-loss")
        self.assertIn("ad2: TRIG edge not recorded", res.attempts[0].reasons)
        self.assertEqual(res.valid_rounds, 2)

    def test_exception_closes_in_order(self):
        w = World(["ok"])
        class Boom(FakeRecorder):
            def marks(self):
                raise ValueError("boom")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                run_bench(CFG, MANIFEST,
                          NS(load=w.load), 1, RATE, Path(d) / "r",
                          console_factory=FakeConsoleFactory(w),
                          ad2_factory=FakeAd2(w), recorder_factory=Boom(w),
                          out=lambda s: None, sleep=lambda s: None)
        self.assertEqual(w.events[-3:], ["rec.stop", "ad2.close", "console.close"])

    def test_manifest_mismatch_aborts(self):
        w = World([])
        m = dict(MANIFEST, bench=dict(MANIFEST["bench"], runs=99))
        with tempfile.TemporaryDirectory() as d:
            res = run_bench(CFG, m, NS(load=w.load), 1, RATE, Path(d) / "r",
                            console_factory=FakeConsoleFactory(w),
                            ad2_factory=FakeAd2(w),
                            recorder_factory=FakeRecorder(w),
                            out=lambda s: None, sleep=lambda s: None)
        self.assertIn("does not match", res.status)

    def test_fatal_reloads_and_retries(self):
        w, res, _, _ = go(["fatal", "ok", "ok"])
        self.assertEqual(res.attempts[0].end_kind, "fatal")
        self.assertEqual(res.attempts[0].action, "reload-retry")
        self.assertEqual(res.valid_rounds, 2)

    def test_reboot_in_the_middle_of_a_round(self):
        w, res, _, _ = go(["midreboot", "ok", "ok"])
        self.assertEqual(res.attempts[0].end_kind, "ready")
        self.assertEqual(res.attempts[0].action, "reload-retry")
        self.assertEqual(w.events.count("load"), 2)
        self.assertEqual(res.valid_rounds, 2)

    def test_round_number_going_back_is_a_reboot(self):
        w, res, _, _ = go(["ok", "ok", "rebootdone", "ok"], rounds=3)
        self.assertEqual([a.end_kind for a in res.attempts],
                         ["done", "done", "ready", "done"])
        self.assertEqual(res.attempts[2].action, "reload-retry")
        self.assertEqual(res.valid_rounds, 3)
        # the console starts a boot when the round number goes back, and
        # again at the reload's ready line
        self.assertEqual([a.boot for a in res.attempts], [0, 0, 0, 2])

    def test_corrupt_span_is_retried(self):
        w, res, _, _ = go(["corrupt", "ok", "ok"])
        self.assertEqual(res.attempts[0].action, "retry-loss")
        self.assertIn("ad2: lost or corrupt samples in the round",
                      res.attempts[0].reasons)
        self.assertEqual(res.valid_rounds, 2)

    def test_attempt_table_numbers(self):
        w, res, _, _ = go(["lost", "ok", "ok"])
        self.assertEqual([a.n for a in res.attempts], [1, 2, 3])
        self.assertEqual([a.fw_round for a in res.attempts], [1, 2, 3])
        self.assertEqual([a.cycle_lines for a in res.attempts], [RUNS] * 3)
        self.assertEqual([a.valid for a in res.attempts], [False, True, True])


class ReportAgreesTest(unittest.TestCase):
    """rounds.csv, summary.json and the orchestrator's attempt table must tell
    the same story, for a run with a loss retry and a reboot."""

    def test_report_matches_the_run(self):
        w = World(["lost", "ok", "midreboot", "ok"])
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            board = NS(load=w.load, load_model=None)
            res = run_bench(CFG, MANIFEST, board, 2, RATE, out,
                            console_factory=FakeConsoleFactory(w),
                            ad2_factory=FakeAd2(w),
                            recorder_factory=FakeRecorder(w),
                            report=report.write,
                            out=lambda s: None, sleep=lambda s: None)
            rows = list(csv.DictReader(
                (out / "rounds.csv").read_text().splitlines()))
            cyc = list(csv.DictReader(
                (out / "cycles.csv").read_text().splitlines()))
            summ = json.loads((out / "summary.json").read_text())
        self.assertEqual(len(rows), len(res.attempts))
        self.assertEqual([r["action"] for r in rows],
                         [a.action for a in res.attempts])
        self.assertEqual([bool(int(r["valid"])) for r in rows],
                         [bool(a.valid) for a in res.attempts])
        self.assertEqual(summ["valid_rounds"], res.valid_rounds)
        self.assertEqual(summ["result"], "PASS")
        self.assertEqual(summ["counts"]["attempts"], len(res.attempts))
        self.assertEqual(summ["counts"]["loss_retries"], 1)
        self.assertEqual(summ["counts"]["reloads"], 1)
        self.assertEqual(summ["stages_ms"]["npu"]["n"], 2 * RUNS)
        self.assertEqual(summ["run_count"]["mixed_boots"], True)
        # the mid-round reboot attempt has cycle lines but no valid round
        self.assertEqual(sum(1 for c in cyc if c["round_valid"] == "1"), 2 * RUNS)


if __name__ == "__main__":
    unittest.main()
