"""Image transfers: tensor DMA, CRC, NPU, RESULT, and the abort paths.

Ported from tools/harness_probe.py case set r5.  Works on any harness build.
Set TIKU_HW_IMAGE to a photo with a COCO object to also check the detections.
"""
import unittest

from support import BoardCase, PHOTO, describe
from tikuharness import timing, wire

Msg, Err = wire.Msg, wire.Err


class ImageTest(BoardCase):
    def test_01_full_image(self):
        self.assertTrue(self.configure(rto=500))
        s, iid, pkt, dt, why = self.run_image(self.tensor_bytes)
        res = self.assertResult(pkt, s, why)
        self.assertEqual(res.hdr.image_id, iid)
        self.assertEqual(res.timing.cpu_hz, self.hello.cpu_hz)
        ts = timing.reduce(res.timing, self.hello.prof_overhead,
                           self.hello.irq_counted)
        self.assertEqual(res.timing.valid & 3, 3)
        self.assertTrue(1000.0 < ts.us["npu"] < 2_000_000.0, ts.us)
        self.assertFalse(ts.flagged, ts)
        for d in res.dets:
            self.assertTrue(all(abs(v) < 1e6 for v in (d.x1, d.y1, d.x2, d.y2)))
            self.assertTrue(d.x2 > d.x1 and d.y2 > d.y1 and 0 <= d.score <= 1
                            and d.cls < 80, d)
        if PHOTO:
            self.assertTrue(res.dets, "no detections in %s" % PHOTO)
        print("\n     %d detections, NPU %.2f ms, %.2f s transfer+run" %
              (len(res.dets), ts.us["npu"] / 1000.0, dt))

    def test_02_same_image_three_times(self):
        # Informational: the NPU output once depended on the run count.
        runs = []
        for _ in range(3):
            s, iid, pkt, dt, why = self.run_image(self.tensor_bytes)
            runs.append(self.assertResult(pkt, s, why).dets)
        if not all(r == runs[0] for r in runs):
            print("\n     detections DIFFER between runs: %s" %
                  [len(r) for r in runs])

    def test_03_profiling_off(self):
        self.assertTrue(self.configure(rto=500, flags=0))
        s, iid, pkt, dt, why = self.run_image(self.tensor_bytes)
        res = self.assertResult(pkt, s, why)
        self.assertEqual(res.timing.valid, 0)
        self.assertEqual(tuple(res.timing.cyc), (0,) * 5)

    def test_04_half_tensor_then_silence(self):
        half = len(self.tensor_bytes) // 2 + 1
        s, iid = self.image_hdr(self.tensor_bytes)
        rdy = self.t.recv(1.0)
        self.assertTrue(rdy and rdy.type == Msg.READY, describe(rdy))
        self.t.send_tensor(self.tensor_bytes[:half])
        self.assertError(self.t.recv(2.0), Err.RX_TIMEOUT, seq=s, detail=half)

    def test_05_recovery_after_abort(self):
        s, iid = self.image_hdr(self.tensor_bytes)      # no tensor: RX_TIMEOUT
        self.assertEqual(self.t.recv(1.0).type, Msg.READY)
        self.assertError(self.t.recv(2.0), Err.RX_TIMEOUT, seq=s, detail=0)
        s = self.send(Msg.HELLO_REQ)
        self.assertHello(self.t.recv(1.0), s)
        self.assertTrue(self.configure(rto=500))
        s, iid, pkt, dt, why = self.run_image(self.tensor_bytes)
        self.assertResult(pkt, s, why)

    def test_06_corrupted_tensor(self):
        bad = bytearray(self.tensor_bytes)
        bad[len(bad) // 3] ^= 0x40
        s, iid, pkt, dt, why = self.run_image(
            bytes(bad), crc=wire.crc32(self.tensor_bytes))
        self.assertError(pkt, Err.TENSOR_CRC, seq=s,
                         detail=wire.crc32(bytes(bad)))
        s, iid, pkt, dt, why = self.run_image(self.tensor_bytes)
        self.assertResult(pkt, s, why)                  # recovers

    def test_07_rejected_headers_leave_idle(self):
        h = self.hello
        for kw, err in (({"width": h.in_width - 1}, Err.BAD_SHAPE),
                        ({"channels": 1}, Err.BAD_SHAPE),
                        ({"fmt": 2}, Err.BAD_FORMAT)):
            with self.subTest(kw):
                s, iid = self.image_hdr(self.tensor_bytes, **kw)
                self.assertError(self.t.recv(1.0), err, seq=s)
        s = self.send(Msg.HELLO_REQ)
        self.assertHello(self.t.recv(1.0), s)

    def test_08_junk_after_tensor(self):
        s, iid, pkt, dt, why = self.run_image(self.tensor_bytes,
                                              extra=b"\xAA" * 8)
        self.assertResult(pkt, s, why)
        s = self.send(Msg.HELLO_REQ)
        self.assertHello(self.t.recv(1.0), s)

    def test_09_soak(self):
        times = []
        for i in range(10):
            s, iid, pkt, dt, why = self.run_image(self.tensor_bytes)
            self.assertResult(pkt, s, "image %d: %s" % (i, why or describe(pkt)))
            times.append(dt)
        print("\n     %.2f s per image (the tensor alone is %.2f s at %d baud)"
              % (sum(times) / len(times),
                 len(self.tensor_bytes) * 10 / 921600, 921600))


if __name__ == "__main__":
    unittest.main()
