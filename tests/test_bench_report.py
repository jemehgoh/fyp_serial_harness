import csv
import json
import tempfile
import unittest
from pathlib import Path

from tikuharness.bench import report

TRIG, P1, P2 = 0, 1, 2
RATE = 100e3
RUNS = 2


def make_run(d: Path, with_reboot=False):
    """Attempt 1: a lost round (retried); 2, 3: valid rounds 1 and 2.
    Widths in samples: capture 2000, prep 100, npu 4000, post 20."""
    edges, log, attempts = [], [], []
    idx = 1000
    ts = "2026-12-15T10:00:00.000"
    log.append("%s +0.0 bench: ready build=x nn=192 runs=2 period_ms=1000 "
               "keep_stream=0 pipe2=0" % ts)
    fw_round = 0
    for n, (rnd, lost) in enumerate(((1, True), (1, False), (2, False)), 1):
        idx += 5000
        edges.append((idx, TRIG, 1))
        t = idx + 20000
        fw_round += 1
        log.append("%s +1.0 bench: round=%d start" % (ts, fw_round))
        for c in range(RUNS):
            npu_w = 4000 + 10 * n
            for i, ch, lv in ((t, P1, 1), (t + 2000, P2, 1), (t + 2100, P2, 0),
                              (t + 2100 + npu_w, P2, 1),
                              (t + 2120 + npu_w, P2, 0),
                              (t + 2120 + npu_w, P1, 0)):
                edges.append((i, ch, lv))
            log.append("%s +2.0 bench: cycle=%d cap_ms=20 prep_ms=0.99 "
                       "npu_ms=%.2f post_ms=0.19 total_ms=61 dets=1 top=59:84"
                       % (ts, c, npu_w / 100 - 0.5))
            t += 10000
        idx = t
        log.append("%s +3.0 bench: round=%d done cycles=2 skipped=0 stray=0 "
                   "ignored_trig=0 npu_runs=%d npu_ms_min=1 npu_ms_max=2"
                   % (ts, fw_round, 2 * fw_round))
        if n == 1:
            log.append("%s +3.1 edge: csi_err=2 wait=0" % ts)
        attempts.append({"n": n, "round": rnd, "boot": 0, "trig_idx": None,
                         "end_kind": "done", "fw_round": fw_round,
                         "cycle_lines": 2, "valid": None, "reasons": [],
                         "action": "retry-loss" if lost else "accepted"})
    trigs = [i for i, ch, lv in edges if ch == TRIG]
    for a, t0 in zip(attempts, trigs):
        a["trig_idx"] = t0
    (d / "console.log").write_text("\n".join(log) + "\n")
    with open(d / "edges.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "ch", "level", "flags", "t_s"])
        for i, ch, lv in edges:
            w.writerow([i, ch, lv, 0, "%.6f" % (i / RATE)])
    lost_at = trigs[0] + 25000
    (d / "run.json").write_text(json.dumps({
        "schema": 1, "rounds_wanted": 2, "rate_hz": RATE, "status": "complete",
        "channels": {"trig": TRIG, "p1": P1, "p2": P2},
        "record": {"samples": idx + 5000, "lost": 0, "corrupt": 30,
                   "gaps": [], "corrupt_events": [[lost_at, 30]]},
        "manifest": {"app": "edge-bench", "bench": {"runs": RUNS, "period_ms": 1000}},
        "attempts": attempts}))


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        make_run(self.d)

    def tearDown(self):
        self.tmp.cleanup()

    def test_summary(self):
        s = report.write(self.d)
        self.assertEqual((s["result"], s["valid_rounds"]), ("PASS", 2))
        self.assertEqual(s["counts"]["attempts"], 3)
        self.assertEqual(s["counts"]["loss_retries"], 1)
        self.assertEqual([x["attempt"] for x in s["counts"]["invalid_attempts"]], [1])
        st = s["stages_ms"]
        self.assertEqual(st["capture"]["n"], 4)        # 2 valid rounds x 2
        self.assertAlmostEqual(st["capture"]["mean"], 20.0)
        self.assertAlmostEqual(st["prep"]["mean"], 1.0)
        self.assertAlmostEqual(st["post"]["mean"], 0.2)
        self.assertAlmostEqual(st["npu"]["mean"], 40.25)   # 40.2 and 40.3
        self.assertAlmostEqual(st["e2e"]["mean"], 61.45)
        self.assertAlmostEqual(sum(s["share_of_e2e"].values()), 1.0, places=3)
        self.assertEqual(s["stages_ms_without_first_cycle"]["npu"]["n"], 2)
        self.assertEqual(s["first_cycle_ms"]["npu"]["n"], 2)
        self.assertEqual(len(s["per_round"]), 2)
        self.assertAlmostEqual(s["trigger_to_first_cycle_ms"]["mean"], 200.0)
        self.assertEqual(s["csi_err_lines"], ["edge: csi_err=2 wait=0"])

    def test_crosscheck_and_runcount(self):
        s = report.write(self.d)
        c = s["crosscheck"]
        self.assertAlmostEqual(c["prep"]["diff_ms"]["mean"], 0.01, places=5)
        self.assertAlmostEqual(c["post"]["diff_ms"]["mean"], 0.01, places=5)
        self.assertAlmostEqual(c["npu"]["diff_ms"]["mean"], 0.5, places=5)
        self.assertEqual(c["npu"]["outliers"], 0)
        rc = s["run_count"]
        self.assertEqual((rc["first"]["attempt"], rc["last"]["attempt"]), (2, 3))
        self.assertEqual((rc["first"]["npu_runs"], rc["last"]["npu_runs"]), (4, 6))
        self.assertAlmostEqual(rc["diff_ms"], 0.1, places=5)
        self.assertFalse(rc["mixed_boots"])

    def test_cycles_csv(self):
        report.write(self.d)
        rows = list(csv.DictReader((self.d / "cycles.csv").read_text().splitlines()))
        self.assertEqual(len(rows), 6)                  # every attempt's cycles
        self.assertEqual([r["round_valid"] for r in rows], ["0"] * 2 + ["1"] * 4)
        r = rows[2]
        self.assertEqual((r["attempt"], r["cycle"], r["first"]), ("2", "0", "1"))
        self.assertEqual(r["fw_top_cls"], "59")
        self.assertEqual(float(r["fw_prep_ms"]), 0.99)
        self.assertAlmostEqual(float(r["d_prep"]), 0.01, places=5)

    def test_rounds_csv_shows_the_loss(self):
        report.write(self.d)
        rows = list(csv.DictReader((self.d / "rounds.csv").read_text().splitlines()))
        self.assertEqual([r["valid"] for r in rows], ["0", "1", "1"])
        self.assertIn("ad2", rows[0]["reasons"])
        self.assertEqual(rows[0]["action"], "retry-loss")
        self.assertEqual(rows[0]["clean"], "0")
        self.assertEqual(rows[1]["trig_to_p1_ms"], "200.000000")

    def test_rerun_is_byte_identical(self):
        report.write(self.d)
        first = {n: (self.d / n).read_bytes()
                 for n in ("cycles.csv", "rounds.csv", "summary.json")}
        report.write(self.d)
        for n, b in first.items():
            self.assertEqual((self.d / n).read_bytes(), b, n)

    def test_fewer_valid_rounds_than_wanted_is_fail(self):
        run = json.loads((self.d / "run.json").read_text())
        run["rounds_wanted"] = 3
        (self.d / "run.json").write_text(json.dumps(run))
        self.assertEqual(report.write(self.d)["result"], "FAIL")

    def test_table_prints(self):
        text = report.format_table(report.write(self.d))
        self.assertIn("PASS: 2/2", text)
        self.assertIn("npu", text)

    def test_reboot_in_the_log_starts_a_new_boot(self):
        log = (self.d / "console.log").read_text()
        extra = ("2026-12-15T10:05:00.000 +9.0 bench: ready build=x nn=192 "
                 "runs=2 period_ms=1000 keep_stream=0 pipe2=0\n"
                 "2026-12-15T10:05:01.000 +9.5 bench: round=1 done cycles=2 "
                 "skipped=0 stray=0 ignored_trig=0 npu_runs=2\n")
        (self.d / "console.log").write_text(log + extra)
        boots, _ = report.load_console(self.d / "console.log")
        self.assertEqual([sorted(b) for b in boots], [[1, 2, 3], [1]])

    def test_no_recording_is_an_error(self):
        run = json.loads((self.d / "run.json").read_text())
        run["record"] = None
        (self.d / "run.json").write_text(json.dumps(run))
        with self.assertRaises(report.ReportError):
            report.write(self.d)


class CliTest(unittest.TestCase):
    def test_bench_report_command(self):
        import contextlib
        import io
        from tikuharness import cli
        with tempfile.TemporaryDirectory() as t:
            make_run(Path(t))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["bench-report", t])
            self.assertEqual(rc, 0)
            self.assertIn("PASS: 2/2", buf.getvalue())
            self.assertTrue((Path(t) / "summary.json").exists())

    def test_bench_report_without_run_json_is_a_clean_error(self):
        from tikuharness import cli
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(cli.main(["bench-report", t]), 1)

    def test_bench_command_passes_options(self):
        from unittest import mock
        from tikuharness import cli
        with tempfile.TemporaryDirectory() as t:
            man = Path(t) / "manifest.json"
            man.write_text(json.dumps({"app": "edge-bench", "in_width": 192,
                                       "image": "x", "bench": {"runs": 2}}))
            res = mock.Mock(out_dir=Path(t) / "o")
            with mock.patch("tikuharness.bench.pipeline.run_bench",
                            return_value=res) as rb:
                rc = cli.main(["--port", "COM9", "bench", "--manifest", str(man),
                               "--rounds", "3", "--rate", "50000", "--no-retry",
                               "--no-load", "--out", str(Path(t) / "o")])
            args, kw = rb.call_args
            self.assertEqual(args[3:6], (3, 50000.0, Path(t) / "o"))
            self.assertEqual((kw["port"], kw["retry"], kw["load"],
                              kw["load_model"]), ("COM9", False, False, False))
            self.assertEqual(rc, 1)          # no summary was written: not PASS

    def test_bench_refuses_a_harness_manifest(self):
        from tikuharness import cli
        with tempfile.TemporaryDirectory() as t:
            man = Path(t) / "m.json"
            man.write_text(json.dumps({"app": "harness"}))
            self.assertEqual(cli.main(["bench", "--manifest", str(man)]), 1)


if __name__ == "__main__":
    unittest.main()
