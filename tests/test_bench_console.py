import queue
import tempfile
import time
import unittest
from pathlib import Path

from tikuharness.bench.console import (BenchConsole, ConsoleError, parse_line,
                                       ready_mismatches)

READY = ("bench: ready build=Dec 15 2026 10:00:00 nn=192 runs=10 "
         "period_ms=1000 keep_stream=0 pipe2=0")
CYCLE = ("bench: cycle=%d cap_ms=40 prep_ms=17.1 npu_ms=43.5 post_ms=0.2 "
         "total_ms=101 dets=1 top=59:84")
DONE = ("bench: round=%d done cycles=2 skipped=0 stray=0 ignored_trig=0 "
        "npu_runs=2 npu_ms_min=43.5 npu_ms_max=43.6")


class FakeSerial:
    """read() hands out queued chunks; an Exception in the queue is raised."""

    def __init__(self):
        self.q = queue.Queue()
        self.closed = False

    def feed(self, data):
        self.q.put(data)

    def read(self, n):
        try:
            x = self.q.get(timeout=0.01)
        except queue.Empty:
            return b""
        if isinstance(x, BaseException):
            raise x
        return x

    def close(self):
        self.closed = True


def lines(*texts):
    return "".join(t + "\r\n" for t in texts).encode()


class ParseTest(unittest.TestCase):
    def test_contract_kinds(self):
        k, r, f = parse_line(READY)
        self.assertEqual((k, r), ("ready", None))
        self.assertEqual((f["nn"], f["runs"], f["period_ms"], f["keep_stream"]),
                         (192, 10, 1000, 0))
        self.assertEqual(parse_line("bench: round=3 start")[:2], ("start", 3))
        k, r, f = parse_line(CYCLE % 4)
        self.assertEqual((k, f["cycle"], f["prep_ms"], f["cap_ms"]),
                         ("cycle", 4, 17.1, 40))
        self.assertEqual((f["top_cls"], f["top_pct"]), (59, 84))
        k, r, f = parse_line(DONE % 2)
        self.assertEqual((k, r, f["cycles"], f["npu_ms_max"]), ("done", 2, 2, 43.6))
        k, r, f = parse_line("bench: round=2 failed error=-6")
        self.assertEqual((k, r, f["error"]), ("failed", 2, -6))
        k, r, f = parse_line("bench: fatal error=-14")
        self.assertEqual((k, f["error"]), ("fatal", -14))

    def test_free_form_and_other(self):
        self.assertEqual(parse_line("bench: cycle timeout at tick 1, got=0x0")[0],
                         "bench")
        self.assertEqual(parse_line("bench: tick=3 skipped (cycle still busy)")[0],
                         "bench")
        self.assertEqual(parse_line("bench: hspi not ready, boot_status=-2")[0],
                         "bench")
        self.assertEqual(parse_line("edge: csi_err=2 wait=2")[0], "other")
        self.assertEqual(parse_line("")[0], "other")

    def test_no_detection(self):
        f = parse_line(CYCLE.replace("dets=1 top=59:84", "dets=0 top=-1:0") % 1)[2]
        self.assertEqual((f["dets"], f["top_cls"], f["top_pct"]), (0, -1, 0))

    def test_ready_mismatches(self):
        ready = type("L", (), {"fields": parse_line(READY)[2]})()
        m = {"in_width": 192, "bench": {"runs": 10, "period_ms": 1000,
                                        "keep_stream": False}}
        self.assertEqual(ready_mismatches(ready, m), [])
        m["bench"]["runs"] = 100
        m["bench"]["keep_stream"] = True
        bad = ready_mismatches(ready, m)
        self.assertEqual(len(bad), 2)
        self.assertTrue(bad[0].startswith("runs"))


class ConsoleTest(unittest.TestCase):
    def setUp(self):
        self.ser = FakeSerial()
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "sub" / "console.log"
        self.con = BenchConsole("COMX", 115200, self.log,
                                serial_factory=lambda p, b: self.ser)

    def tearDown(self):
        try:
            self.con.close()
        except ConsoleError:
            pass
        self.tmp.cleanup()

    def test_round_flow_and_log(self):
        self.ser.feed(b"\xff\xfe boot junk\r\n" + lines(READY, "bench: round=1 start"))
        self.ser.feed(lines(CYCLE % 1)[:20])        # a line split across reads
        self.ser.feed(lines(CYCLE % 1)[20:] + lines(CYCLE % 2, "edge: csi_err=2"))
        r = self.con.wait_ready(2, since=0)
        self.assertIsNotNone(r)
        self.ser.feed(lines(DONE % 1))
        end = self.con.wait_round_end(1, 2, since=r.seq + 1)
        self.assertEqual((end.kind, end.round), ("done", 1))
        rnd = self.con.rounds[1]
        self.assertEqual([c.fields["cycle"] for c in rnd.cycles], [1, 2])
        self.assertEqual(rnd.start.kind, "start")
        self.assertIs(rnd.end, end)
        self.ser.feed(b"tail without newline")
        time.sleep(0.05)
        self.con.close()
        self.assertTrue(self.ser.closed)
        text = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(text), 8)
        self.assertIn("boot junk", text[0])
        self.assertTrue(text[1].endswith(READY))
        self.assertIn(" +", text[1])
        self.assertTrue(text[-1].endswith("tail without newline"))
        self.assertEqual(self.con.lines[-1].text, "tail without newline")

    def test_failed_fatal_reboot_timeout(self):
        self.ser.feed(lines(READY, "bench: round=1 start", "bench: round=1 failed error=-6"))
        # waiting from the boot ready line stops on it, by design
        self.assertEqual(self.con.wait_round_end(1, 2, since=0).kind, "ready")
        self.assertEqual(self.con.wait_round_end(1, 2, since=1).kind, "failed")
        m = self.con.mark()
        self.assertIsNone(self.con.wait_round_end(2, 0.1, since=m))
        self.ser.feed(lines("bench: round=2 start", "bench: fatal error=-9"))
        self.assertEqual(self.con.wait_round_end(2, 2, since=m).kind, "fatal")
        m = self.con.mark()
        self.ser.feed(lines(READY))
        self.assertEqual(self.con.wait_round_end(3, 2, since=m).kind, "ready")
        self.assertEqual(self.con.reboots, 1)
        self.assertEqual(self.con.rounds, {})
        self.assertEqual(sorted(self.con.earlier_boots[0]), [1, 2])

    def test_since_ignores_earlier_lines(self):
        self.ser.feed(lines(READY, "bench: round=1 start", DONE % 1))
        self.assertEqual(self.con.wait_round_end(1, 2, since=1).kind, "done")
        m = self.con.mark()
        self.assertIsNone(self.con.wait_round_end(1, 0.1, since=m))
        self.assertIsNone(self.con.wait_for(r"round=1 done", 0.1))
        self.assertIsNotNone(self.con.wait_for(r"round=1 done", 0.1, since=0))

    def test_round_number_going_back_is_a_reboot(self):
        self.ser.feed(lines("bench: round=2 start", DONE % 2, "bench: round=1 start"))
        self.assertIsNotNone(self.con.wait_for(lambda l: l.kind == "start" and
                                               l.round == 1, 2, since=0))
        self.assertEqual(self.con.reboots, 1)
        self.assertEqual(list(self.con.rounds), [1])

    def test_serial_error_surfaces(self):
        self.ser.feed(lines(READY))
        self.ser.feed(OSError("device gone"))
        with self.assertRaises(ConsoleError):
            self.con.wait_round_end(1, 2, since=1)
        with self.assertRaises(ConsoleError):
            self.con.close()
        self.assertTrue(self.ser.closed)


if __name__ == "__main__":
    unittest.main()
