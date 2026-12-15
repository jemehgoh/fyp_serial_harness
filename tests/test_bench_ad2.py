import unittest
from unittest import mock

import numpy as np

from tikuharness.bench.ad2 import Ad2, Ad2Error, Recorder


class FakeIO:
    def __init__(self, log):
        self.log = log

    def outputEnableSet(self, v):
        self.log.append(("enable", v))

    def outputSet(self, v):
        self.log.append(("set", v))

    def configure(self):
        self.log.append(("configure",))


class FakeDin:
    """Scripted record: a list of (lost, corrupt, samples) polls."""

    def __init__(self, log, script=(), clk=100e6, fail_on_data=False):
        self.log, self.script, self.clk = log, list(script), clk
        self.fail_on_data = fail_on_data
        self._cur = None

    def internalClockInfo(self):
        return self.clk

    def reset(self):
        self.log.append(("din.reset",))

    def acquisitionModeSet(self, m):
        self.log.append(("din.mode", str(m)))

    def dividerSet(self, d):
        self.log.append(("din.div", d))

    def sampleFormatSet(self, n):
        self.log.append(("din.bits", n))

    def triggerSourceSet(self, t):
        self.log.append(("din.trig", str(t)))

    def configure(self, reconf, start):
        self.log.append(("din.configure", reconf, start))

    def status(self, read):
        assert read is True

    def statusRecord(self):
        self._cur = self.script.pop(0) if self.script else (0, 0, [])
        lost, corrupt, samples = self._cur
        return len(samples), lost, corrupt

    def statusData2(self, offset, count):
        if self.fail_on_data:
            raise RuntimeError("usb gone")
        return np.array(self._cur[2], np.uint8)


class FakeDevice:
    def __init__(self, log):
        self.log = log
        self.digitalIO = FakeIO(log)
        self.digitalIn = getattr(self, "din", None) or FakeDin(log)

    def close(self):
        self.log.append(("close",))


class FakeLib:
    def __init__(self, log=None, fail=None, din=None):
        self.log = [] if log is None else log
        self.fail = fail
        self.din = din
        self.deviceControl = self

    def open(self, idx):
        if self.fail:
            raise self.fail
        self.log.append(("open", idx))
        dev = FakeDevice.__new__(FakeDevice)
        dev.din = self.din
        dev.__init__(self.log)
        return dev


class Ad2Test(unittest.TestCase):
    def make(self, **kw):
        lib = FakeLib(**kw)
        return Ad2(_lib=lib), lib.log

    def test_channel_validation(self):
        for bad in ((0, 0, 1), (0, 1, 8), (-1, 1, 2)):
            with self.assertRaises(ValueError):
                Ad2(*bad)

    def test_open_trigger_pulse_close(self):
        ad, log = self.make()
        ad.open()
        ad.trigger_init()
        with mock.patch("time.sleep") as sl:
            ad.pulse(10)
        sl.assert_called_once_with(0.01)
        ad.close()
        self.assertEqual(log, [
            ("open", -1),
            ("enable", 1), ("set", 0), ("configure",),       # TRIG = DIO0
            ("set", 1), ("configure",), ("set", 0), ("configure",),
            ("set", 0), ("configure",), ("close",)])

    def test_only_trig_is_an_output(self):
        lib = FakeLib()
        ad = Ad2(trig=2, p1=0, p2=1, _lib=lib).open()
        ad.trigger_init()
        self.assertIn(("enable", 4), lib.log)
        with mock.patch("time.sleep"):
            ad.pulse()
        self.assertIn(("set", 4), lib.log)

    def test_close_twice_and_context_manager(self):
        lib = FakeLib()
        with Ad2(_lib=lib) as ad:
            ad.trigger_init()
        ad.close()
        self.assertEqual(lib.log.count(("close",)), 1)
        self.assertEqual(lib.log[-3:], [("set", 0), ("configure",), ("close",)])

    def test_close_without_trigger_does_not_touch_io(self):
        ad, log = self.make()
        ad.open()
        ad.close()
        self.assertEqual(log, [("open", -1), ("close",)])

    def test_open_failure_is_explained(self):
        ad, _ = self.make(fail=RuntimeError("device busy"))
        with self.assertRaises(Ad2Error) as cm:
            ad.open()
        self.assertIn("WaveForms", str(cm.exception))
        self.assertIn("device busy", str(cm.exception))
        ad.close()                      # after a failed open: harmless
        self.assertIsNone(ad.device)

    def test_use_before_open_or_init(self):
        ad, _ = self.make()
        with self.assertRaises(Ad2Error):
            ad.trigger_init()
        ad.open()
        with self.assertRaises(Ad2Error):
            ad.pulse()
        with self.assertRaises(Ad2Error):
            ad.open()

    def test_pulse_drives_low_if_sleep_fails(self):
        ad, log = self.make()
        ad.open()
        ad.trigger_init()
        with mock.patch("time.sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                ad.pulse()
        self.assertEqual(log[-2:], [("set", 0), ("configure",)])

    def test_import_needs_no_pydwf(self):
        import sys
        with mock.patch.dict(sys.modules, {"pydwf": None}):
            with self.assertRaises(Ad2Error) as cm:
                Ad2().open()
        self.assertIn("pydwf", str(cm.exception))


class RecorderTest(unittest.TestCase):
    def run_script(self, script, rate=500e3, **kw):
        lib = FakeLib()
        lib.din = FakeDin(lib.log, script, **kw)
        ad = Ad2(_lib=lib).open()
        rec = Recorder(ad, rate)
        rec.start()
        return ad, rec, lib

    def test_configuration(self):
        ad, rec, lib = self.run_script([])
        res = rec.stop()
        self.assertEqual(rec.rate_hz, 500e3)
        for item in (("din.div", 200), ("din.bits", 8),
                     ("din.configure", False, True),
                     ("din.configure", False, False)):
            self.assertIn(item, lib.log)
        self.assertIn("Record", dict(
            e for e in lib.log if e[0] == "din.mode")["din.mode"])
        self.assertIn("None", dict(
            e for e in lib.log if e[0] == "din.trig")["din.trig"])
        self.assertEqual(lib.log.index(("din.configure", False, True)) <
                         lib.log.index(("din.configure", False, False)), True)
        self.assertEqual((res.samples, res.lost, res.corrupt), (0, 0, 0))
        self.assertEqual(len(res.edges), 0)

    def test_rate_rounding_and_refusal(self):
        ad, rec, lib = self.run_script([], rate=300e3)    # 100e6/333
        self.assertAlmostEqual(rec.rate_hz, 100e6 / 333)
        rec.stop()
        lib2 = FakeLib()
        lib2.din = FakeDin(lib2.log)
        with self.assertRaises(Ad2Error):
            Recorder(Ad2(_lib=lib2).open(), 80e6).start()  # divider 1 -> 100 MHz

    def test_edges_across_polls_and_channel_map(self):
        # trig=0, p1=1, p2=2: P1 rises in the first poll, falls in the second
        script = [(0, 0, [0, 0, 2, 2]), (0, 0, [2, 0, 0, 4])]
        ad, rec, _ = self.run_script(script)
        res = rec.stop()
        got = [(int(e["idx"]), int(e["ch"]), int(e["level"]))
               for e in res.edges]
        self.assertEqual(got, [(2, 1, 1), (5, 1, 0), (7, 2, 1)])
        self.assertEqual(res.samples, 8)
        self.assertEqual(res.initial, {0: 0, 1: 0, 2: 0})
        self.assertTrue(res.clean())

    def test_marks_is_a_snapshot(self):
        ad, rec, _ = self.run_script([(0, 0, [0, 1, 0])])
        res = rec.stop()
        self.assertEqual(len(rec.marks()), len(res.edges))

    def test_loss_and_corruption_accounting(self):
        script = [(0, 0, [0, 0, 0, 0]), (6, 0, [2, 2, 0]), (0, 3, [0, 0])]
        ad, rec, _ = self.run_script(script)
        res = rec.stop()
        self.assertEqual((res.lost, res.corrupt), (6, 3))
        self.assertEqual(res.samples, 4 + 6 + 3 + 2)
        self.assertEqual([(g.idx, g.count) for g in res.gaps], [(4, 6)])
        self.assertEqual(res.corrupt_events, [(13, 3)])
        self.assertTrue(res.clean(0, 4))
        self.assertFalse(res.clean(0, 8))        # span touches the gap
        self.assertTrue(res.clean(10, 13))
        self.assertFalse(res.clean(10, 15))      # touches the corrupt chunk

    def test_thread_error_surfaces_in_stop(self):
        ad, rec, lib = self.run_script([(0, 0, [1])], fail_on_data=True)
        with self.assertRaises(Ad2Error) as cm:
            rec.stop()
        self.assertIn("usb gone", str(cm.exception))
        self.assertIn(("din.configure", False, False), lib.log)

    def test_start_twice_and_stop_before_start(self):
        ad, rec, _ = self.run_script([])
        with self.assertRaises(Ad2Error):
            rec.start()
        rec.stop()
        with self.assertRaises(Ad2Error):
            rec.stop()


if __name__ == "__main__":
    unittest.main()
