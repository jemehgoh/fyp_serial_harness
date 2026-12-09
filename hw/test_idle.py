"""IDLE-state request handling: framing, validation, receiver timeout.

Ported from tools/harness_probe.py case set r3.  Works on any harness build.
"""
import time
import unittest

from support import BoardCase, config, describe, frame
from tikuharness import wire

Msg, Err = wire.Msg, wire.Err


class IdleTest(BoardCase):
    def test_01_hello_req(self):
        s = self.send(Msg.HELLO_REQ)
        self.assertHello(self.t.recv(1.0), s)

    def test_02_config_ack(self):
        s = self.send(Msg.CONFIG, config(max_det=self.hello.max_det))
        self.assertTrue(self.is_ack(self.t.recv(1.0), s, Msg.CONFIG))

    def test_03_invalid_config(self):
        for kw in ({"iou": 0.0}, {"floor_eval": float("nan")},
                   {"floor_eval": 0.6, "floor_deploy": 0.5},
                   {"max_det": self.hello.max_det + 1}):
            with self.subTest(kw):
                s = self.send(Msg.CONFIG, config(**kw))
                self.assertError(self.t.recv(1.0), Err.BAD_CONFIG, seq=s)

    def test_04_cut_header_times_out(self):
        self.t.send(frame(Msg.HELLO_REQ, 5)[:10])
        time.sleep(0.3)
        s = self.send(Msg.HELLO_REQ)
        self.assertHello(self.t.recv(1.0), s)
        self.assertIsNone(self.t.recv(0.3), "an extra reply")

    def test_05_junk_before_magic(self):
        junk = bytes(range(0x55, 0x55 + 60))
        s = self.seq()
        self.t.send(junk + frame(Msg.HELLO_REQ, s))
        self.assertHello(self.t.recv(1.0), s)

    def test_06_bad_header_crc(self):
        s = self.seq()
        self.t.send(frame(Msg.HELLO_REQ, s + 1, header_crc_xor=1) +
                    frame(Msg.HELLO_REQ, s))
        self.assertError(self.t.recv(1.0), Err.HDR_CRC, seq=wire.SEQ_UNSOLICITED)
        self.assertHello(self.t.recv(1.0), s)

    def test_07_wrong_version_skips_payload(self):
        s = self.seq()
        self.t.send(frame(Msg.CONFIG, s, config(), version=1) +
                    frame(Msg.HELLO_REQ, s + 1))
        self.assertError(self.t.recv(1.0), Err.BAD_VERSION, seq=s, detail=1)
        self.assertHello(self.t.recv(1.0), s + 1)

    def test_08_unknown_type_and_payload_crc(self):
        s = self.seq()
        self.t.send(frame(0x55, s))
        self.assertError(self.t.recv(1.0), Err.BAD_TYPE, seq=s, detail=0x55)
        s = self.seq()
        self.t.send(frame(Msg.CONFIG, s, config(), payload_crc=0x12345678))
        self.assertError(self.t.recv(1.0), Err.PAYLOAD_CRC, seq=s)

    def test_09_two_requests_in_one_write(self):
        s = self.seq()
        self.t.send(frame(Msg.HELLO_REQ, s) +
                    frame(Msg.CONFIG, s + 1, config(max_det=self.hello.max_det)))
        self.assertHello(self.t.recv(1.0), s)
        self.assertTrue(self.is_ack(self.t.recv(1.0), s + 1, Msg.CONFIG))

    def test_10_rx_timeout_is_configurable(self):
        def split_request(pause):
            s = self.seq()
            req = frame(Msg.HELLO_REQ, s)
            self.t.send(req[:10])
            time.sleep(pause)
            self.t.send(req[10:])
            return s, self.t.recv(0.4)

        self.assertTrue(self.configure(rto=20))
        _, got = split_request(0.06)        # 60 ms gap > 20 ms: dropped
        self.assertIsNone(got, describe(got))
        self.assertTrue(self.configure(rto=200))
        s, got = split_request(0.15)        # 150 ms gap < 200 ms: kept
        self.assertHello(got, s)

    def test_11_image_hdr_without_tensor(self):
        # READY, then, with no tensor, ERROR(RX_TIMEOUT, 0).
        t = self.tensor_bytes
        s, iid = self.image_hdr(t)
        rdy = self.t.recv(1.0)
        self.assertTrue(rdy and rdy.type == Msg.READY and rdy.seq == s,
                        describe(rdy))
        self.assertError(self.t.recv(2.0), Err.RX_TIMEOUT, seq=s, detail=0)
        s = self.send(Msg.HELLO_REQ)                # back in IDLE
        self.assertHello(self.t.recv(1.0), s)


if __name__ == "__main__":
    unittest.main()
