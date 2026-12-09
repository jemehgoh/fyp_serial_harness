import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tikuharness import tensor, timing, wire


class TensorTest(unittest.TestCase):
    def test_tables(self):
        self.assertTrue(tensor.is_xor80(tensor.quant_table(1.0, -128)))
        self.assertTrue(tensor.is_xor80(
            tensor.quant_table(1 / 255, -128, tensor.unit)))
        self.assertFalse(tensor.is_xor80(tensor.quant_table(2.0, 0)))

    def test_planar_layout(self):
        h, w = 2, 3
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[1, 2] = (10, 20, 30)
        b = tensor.to_wire(rgb, "HWC", tensor.quant_table(1.0, -128))
        self.assertEqual(len(b), h * w * 3)
        q = np.frombuffer(b, np.int8)
        for c, v in enumerate((10, 20, 30)):            # (c*H + y)*W + x
            self.assertEqual(q[(c * h + 1) * w + 2], v - 128)

    def test_int8_kept_and_uint8_needs_table(self):
        a = np.arange(-9, 9, dtype=np.int8).reshape(1, 2, 3, 3)
        self.assertEqual(tensor.to_wire(a),
                         a[0].transpose(2, 0, 1).tobytes())
        with self.assertRaises(ValueError):
            tensor.to_wire(a.astype(np.uint8))

    def test_npz_header_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.npz"
            np.savez(p, x=np.zeros((4, 192, 192, 3), np.uint8))
            arrays = tensor.npz_arrays(p)
        shape, dtype = arrays["x"]
        self.assertEqual(shape, (4, 192, 192, 3))
        self.assertEqual(dtype, np.uint8)
        self.assertEqual(tensor.hw_of(shape, "NHWC"), (192, 192))


class TimingTest(unittest.TestCase):
    def test_overhead_and_valid(self):
        t = wire.Timing(800_000_000, 0, (800_000 + 50, 8_050, 0, 0, 0),
                        500, 500_000, 0, 0b11)
        s = timing.reduce(t, prof_overhead=50, irq_counted=True)
        self.assertAlmostEqual(s.us["npu"], 1000.0)
        self.assertAlmostEqual(s.us["nms"], 10.0)
        self.assertIsNone(s.us["feat"])
        self.assertFalse(s.flagged)

    def test_xcheck_and_irq(self):
        # CYCCNT says 1 ms, the reference timer 2 ms: use the reference.
        t = wire.Timing(800_000_000, 0, (800_000, 0, 0, 0, 0), 1000,
                        500_000, 2, 0b1)
        s = timing.reduce(t, 0, irq_counted=True)
        self.assertTrue(s.xcheck_failed and s.npu_from_ref and s.irq_flagged)
        self.assertAlmostEqual(s.us["npu"], 2000.0)
        s = timing.reduce(t, 0, irq_counted=False)
        self.assertFalse(s.irq_flagged)
        self.assertTrue(s.irq_unknown)


if __name__ == "__main__":
    unittest.main()
