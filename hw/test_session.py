"""Session behaviour on the board: the section 9.4 retry and resync rules.

Uses the faulty-request keywords of Session.run_image.  Works on any harness
build.  (The reload-after-NPU_FAIL path is in test_faults.py: it needs fault
injection.)
"""
import unittest

from support import BoardCase, default_manifest
from tikuharness import session, wire

Err = wire.Err


class SessionTest(BoardCase):
    def setUp(self):
        super().setUp()
        self.s = session.Session(self.t)
        self.s.hello = self.hello
        self.s.configure(wire.Config.make(0.3, 0.5, 0.45, self.hello.max_det,
                                          rx_timeout_ms=100))

    def bad_crc(self):
        return wire.crc32(self.tensor_bytes) ^ 0xFFFF

    def test_01_connect_checks_manifest(self):
        m = default_manifest()
        if m is None:
            self.skipTest("set TIKU_HW_MANIFEST")
        s = session.Session(self.t)
        hello = s.connect(session.Expect.from_manifest(m))
        self.assertEqual(hello.model_crc, m["model_crc"])
        exp = session.Expect.from_manifest(m)
        exp.in_width += 1
        with self.assertRaises(session.Incompatible) as cm:
            session.Session(self.t).connect(exp)
        self.assertIn("in_width", str(cm.exception))

    def test_02_tensor_crc_is_retried(self):
        out = self.s.run_image_recovering(
            1, self.tensor_bytes,
            faults=lambda a: {"tensor_crc": self.bad_crc()} if a == 0 else {})
        self.assertIsNotNone(out.result, out.failure)
        self.assertEqual(out.retries, 1)

    def test_03_rx_timeout_is_retried(self):
        out = self.s.run_image_recovering(
            2, self.tensor_bytes,
            faults=lambda a: {"send_bytes": 5000} if a == 0 else {})
        self.assertIsNotNone(out.result, out.failure)
        self.assertEqual(out.retries, 1)

    def test_04_retries_run_out(self):
        out = self.s.run_image_recovering(
            3, self.tensor_bytes,
            faults=lambda a: {"tensor_crc": self.bad_crc()})
        self.assertIsNone(out.result)
        self.assertEqual(out.retries, 2)
        self.assertIn("TENSOR_CRC", out.failure)
        # The link is still usable afterwards.
        out = self.s.run_image_recovering(4, self.tensor_bytes)
        self.assertIsNotNone(out.result, out.failure)

    def test_05_host_bug_aborts(self):
        with self.assertRaises(session.AbortRun) as cm:
            self.s.run_image_recovering(
                5, self.tensor_bytes,
                faults=lambda a: {"width": self.hello.in_width - 1})
        self.assertIn("BAD_SHAPE", str(cm.exception))

    def test_06_resync_after_a_half_tensor(self):
        s = self.s
        seq = s.next_seq()
        ih = wire.ImgHdr.for_tensor(6, self.hello.in_width,
                                    self.hello.in_height, self.tensor_bytes)
        self.t.send_packet(wire.Msg.IMAGE_HDR, seq, ih.pack())
        s._await(seq, wire.Msg.READY, 1.0)
        self.t.send_tensor(self.tensor_bytes[:3000])
        s.resync()                  # waits out the MCU's receive timeout
        out = s.run_image_recovering(7, self.tensor_bytes)
        self.assertIsNotNone(out.result, out.failure)
        self.assertEqual(out.retries, 0)

    def test_07_reply_with_wrong_seq_is_dropped(self):
        s = self.s
        want = s.next_seq()
        self.t.send_packet(wire.Msg.HELLO_REQ, (want + 1) % wire.SEQ_MAX)
        before = s.dropped
        with self.assertRaises(session.NoReply):
            s._await(want, wire.Msg.HELLO, 0.5)
        self.assertEqual(s.dropped, before + 1)


if __name__ == "__main__":
    unittest.main()
