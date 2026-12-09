"""Fault paths: line errors, receiver overrun, injected DMA and NPU faults.

Ported from tools/harness_probe.py case set r6.  Needs the debug build:

    tikuharness build ... --extra-cflags "-DHS_DEBUG_STATS=1 -DHS_FAULT_INJECT=1" --out build/debug

which answers every HELLO_REQ with a counters LOG and takes an injection kind
in IMAGE_HDR.reserved.  Tests skip on a normal build.  Never sends a serial
break: the ST-LINK resets the board on one.

Kinds: 1 RX user-setting error, 2 RX list link error, 3 CRC DMA error,
4 TX error on READY, 5 NPU watchdog (leaves the NPU marked dead, so it only
runs with TIKU_HW_NPU_KILL=1 and the board must be reloaded afterwards).
"""
import os
import time
import unittest

from support import (BoardCase, MANIFEST, config, default_manifest, describe,
                     error_of, frame, stats_from)
from tikuharness import board, session, wire
from tikuharness.config import HostConfig

Msg, Err = wire.Msg, wire.Err
LINE_ERR = ("ore", "fe", "ne")
JUNK = bytes([0x55, 0xA5, 0x00, 0xFF] * 16)


class FaultTest(BoardCase):
    def setUp(self):
        if not self.debug_stats:
            self.skipTest("not the debug build (-DHS_DEBUG_STATS=1 -DHS_FAULT_INJECT=1)")
        super().setUp()
        self.configure(rto=500)

    # --- helpers --------------------------------------------------------

    def request_stats(self):
        s = self.send(Msg.HELLO_REQ)
        pkts = self.collect(0.4)
        return any(self.is_hello(p, s) for p in pkts), stats_from(pkts)

    @staticmethod
    def line_errors(st):
        return sum(st[k] for k in LINE_ERR) if st else -1

    def errors_in(self, pkts):
        return [e for e in map(error_of, pkts) if e]

    def send_watch(self, data, stop_on_reply=True, chunk=2048):
        port, sent = self.t.port, 0
        for i in range(0, len(data), chunk):
            port.write(data[i:i + chunk])
            sent += min(chunk, len(data) - i)
            if stop_on_reply and port.in_waiting:
                break
        port.flush()
        return sent

    def mismatched_baud(self, data=JUNK):
        port = self.t.port
        port.baudrate = 460800
        port.write(data)
        port.flush()
        time.sleep(0.2)
        port.baudrate = 921600

    def recover(self, rto_ms=500):
        """Section 9.4: wait out the line, flush, then HELLO and a full image."""
        time.sleep(2 * rto_ms / 1000.0 + 0.3)
        self.t.flush_input()
        ok, st = self.request_stats()
        s, iid, pkt, dt, why = self.run_image(self.tensor_bytes)
        return ok and pkt is not None and pkt.type == Msg.RESULT, st

    # --- A-C: real line errors ------------------------------------------

    def test_a_baud_mismatch_in_idle(self):
        before = self.request_stats()[1]
        self.mismatched_baud()
        time.sleep(0.3)
        self.t.flush_input()
        ok, after = self.request_stats()
        self.assertTrue(ok, "HELLO_REQ not answered afterwards")
        self.assertGreater(self.line_errors(after), self.line_errors(before))

    def test_b_baud_mismatch_mid_tensor(self):
        before = self.request_stats()[1]
        s, iid = self.image_hdr(self.tensor_bytes)
        rdy = self.t.recv(1.0)
        self.assertTrue(rdy and rdy.type == Msg.READY, describe(rdy))
        self.send_watch(self.tensor_bytes[:20000], stop_on_reply=False)
        time.sleep(0.2)
        self.mismatched_baud()
        time.sleep(1.0)                     # past rx_timeout_ms (500)
        pkts = self.collect(0.4)
        self.assertNotIn(Err.RX_TIMEOUT, [c for c, _ in self.errors_in(pkts)],
                         "a timeout was reported instead of the line error")
        self.t.flush_input()
        ok, after = self.request_stats()
        self.assertTrue(ok)
        self.assertGreater(self.line_errors(after), self.line_errors(before))
        good, _ = self.recover()
        self.assertTrue(good, "no HELLO and full image afterwards")

    def test_c_receiver_overrun(self):
        # A CONFIG with flags 0x8000 stalls the CPU for 50 ms after its ACK.
        before = self.request_stats()[1]
        s = self.send(Msg.CONFIG, config(
            rto_ms=500, max_det=self.hello.max_det, flags=0x8001))
        self.assertTrue(self.is_ack(self.t.recv(1.0), s, Msg.CONFIG))
        self.t.send(b"\xAA" * 24)
        time.sleep(0.3)
        ok, after = self.request_stats()
        self.assertTrue(ok)
        self.assertGreater(after["ore"], before["ore"])

    # --- D: injected DMA and NPU faults ---------------------------------

    def check_recovers(self, key, before):
        good, st = self.recover()
        self.assertTrue(good, "no HELLO and full image afterwards")
        self.assertGreater(st.get(key, 0), before.get(key, 0),
                           "counter %s didn't grow" % key)

    def test_d1_rx_user_setting_error(self):
        before = self.request_stats()[1]
        s, iid = self.image_hdr(self.tensor_bytes, reserved=1)
        rdy = self.t.recv(1.0)
        pkts = ([rdy] if rdy else []) + self.collect(1.0)
        self.assertTrue(any(p.type == Msg.READY for p in pkts))
        self.assertIn((Err.INTERNAL, 0x10), self.errors_in(pkts))
        self.check_recovers("dma_rx", before)

    def test_d2_rx_link_error_after_block_0(self):
        before = self.request_stats()[1]
        s, iid = self.image_hdr(self.tensor_bytes, reserved=2)
        rdy = self.t.recv(1.0)
        sent = self.send_watch(self.tensor_bytes)
        pkts = ([rdy] if rdy else []) + self.collect(1.0)
        self.assertIn((Err.INTERNAL, 0x10), self.errors_in(pkts))
        self.assertGreaterEqual(sent, 65000, "error came before block 0 ended")
        self.check_recovers("dma_rx", before)

    def test_d3_crc_dma_error(self):
        before = self.request_stats()[1]
        s, iid = self.image_hdr(self.tensor_bytes, reserved=3)
        rdy = self.t.recv(1.0)
        self.send_watch(self.tensor_bytes)
        pkts = ([rdy] if rdy else []) + self.collect(1.0)
        self.assertIn((Err.INTERNAL, 0x11), self.errors_in(pkts))
        self.check_recovers("dma_crc", before)

    def test_d4_tx_error_on_ready(self):
        before = self.request_stats()[1]
        s, iid = self.image_hdr(self.tensor_bytes, reserved=4)
        pkts = self.collect(1.5)
        self.assertFalse(any(p.type == Msg.READY for p in pkts))
        self.assertIn((Err.RX_TIMEOUT, 0), self.errors_in(pkts),
                      "no ERROR through the recovered TX")
        self.check_recovers("dma_tx", before)

    @unittest.skipUnless(os.environ.get("TIKU_HW_NPU_KILL") == "1",
                         "set TIKU_HW_NPU_KILL=1 (leaves the NPU dead until reload)")
    def test_d5_npu_watchdog_marks_npu_dead(self):
        s, iid = self.image_hdr(self.tensor_bytes, reserved=5)
        rdy = self.t.recv(1.0)
        self.send_watch(self.tensor_bytes)
        pkts = ([rdy] if rdy else []) + self.collect(2.0)
        self.assertIn((Err.INTERNAL, 0x30), self.errors_in(pkts))
        self.image_hdr(self.tensor_bytes)           # refused at once
        pk = self.t.recv(3.0)
        self.assertEqual(error_of(pk), (Err.NPU_FAIL, 0x31), describe(pk))


@unittest.skipUnless(MANIFEST, "set TIKU_HW_MANIFEST (the reload needs the image)")
class ReloadTest(BoardCase):
    """INTERNAL error -> the session reloads the board and retries (9.4).

    Takes about a minute: a reload is a full DFU load."""

    def test_internal_error_reloads_and_retries(self):
        if not self.debug_stats:
            self.skipTest("not the debug build")
        m = default_manifest()
        b = board.Board(HostConfig.load())
        b.use_manifest(m)
        s = session.Session(self.t, reload=b.reload)
        s.connect(session.Expect.from_manifest(m))
        s.configure(wire.Config.make(0.3, 0.5, 0.45, self.hello.max_det,
                                     rx_timeout_ms=500))
        out = s.run_image_recovering(
            1, self.tensor_bytes,
            faults=lambda a: {"inject": 3} if a == 0 else {})   # CRC DMA error
        self.assertIsNotNone(out.result, out.failure)
        self.assertEqual(out.result.hdr.image_id, 1)


if __name__ == "__main__":
    unittest.main()
