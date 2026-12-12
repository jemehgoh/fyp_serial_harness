import json
import os
import tempfile
import unittest
from pathlib import Path

from tikuharness import board

TIKU_ROOT = Path(os.environ.get("TIKU_ROOT", Path(__file__).resolve().parents[2]))
DATA = TIKU_ROOT / "data" / "npu"


def c_info(size=192, rows=None, channel_first=True, h=None, fmt="STAI_FORMAT_S8"):
    rows = board.edge_pp_rows(size) if rows is None else rows
    return {"graphs": [{"inputs": [1], "outputs": [2]}], "buffers": [
        {"id": 1, "shape": [1, 3, h or size, size], "format": fmt,
         "channel_first": channel_first, "size_bytes": 3 * size * (h or size),
         "intq": {"scales": [1.0], "offsets": [-128]}},
        {"id": 2, "shape": [1, rows, 85], "format": fmt, "channel_first": True,
         "size_bytes": rows * 85}]}


def model_input(info):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c_info.json"
        p.write_text(json.dumps(info))
        return board.model_input(p)


class RowsTest(unittest.TestCase):
    def test_rows(self):
        self.assertEqual([board.edge_pp_rows(s) for s in (192, 256, 320)],
                         [756, 1344, 2100])

    def test_bad_sizes(self):
        for s in (0, 16, 100, 200, 250):
            with self.assertRaises(ValueError):
                board.edge_pp_rows(s)


class ModelInputTest(unittest.TestCase):
    def test_synthetic_sizes(self):
        for size in (192, 256, 320):
            m = model_input(c_info(size))
            self.assertEqual((m["in_width"], m["in_height"], m["n_rows"]),
                             (size, size, board.edge_pp_rows(size)))

    def test_refuses(self):
        for what, info in (
                ("non-square", c_info(256, h=192)),
                ("not a multiple of 32", c_info(200, rows=1)),
                ("wrong output rows", c_info(256, rows=756)),
                ("channels-last", c_info(256, channel_first=False)),
                ("not int8", c_info(256, fmt="STAI_FORMAT_U8"))):
            with self.subTest(what), self.assertRaises(board.BoardError):
                model_input(info)

    @unittest.skipUnless(DATA.exists(), "no data/npu")
    def test_real_models(self):
        for size in (192, 320):
            p = DATA / ("st_yolodv2milli_%d" % size) / "network_c_info.json"
            if not p.exists():
                continue
            m = board.model_input(p)
            self.assertEqual((m["in_width"], m["n_rows"]),
                             (size, board.edge_pp_rows(size)))


@unittest.skipUnless((TIKU_ROOT / "tools" / "npu" / "stm32n6_relpack.py").exists()
                     and (DATA / "network_rel.bin").exists(),
                     "no relpack or data/npu/network_rel.bin")
class ModelHeaderTest(unittest.TestCase):
    def test_header_follows_the_blob(self):
        import zlib
        blob = DATA / "network_rel.bin"
        image = blob.read_bytes()
        with tempfile.TemporaryDirectory() as d:
            h = Path(d) / "sub" / "manifest.h"
            self.assertTrue(board.write_model_header(TIKU_ROOT, blob, h))
            text = h.read_text()
            self.assertIn("TIKU_NPU_MODEL_FILE_BYTES %dU" % len(image), text)
            self.assertIn("UINT32_C(%d)" % zlib.crc32(image), text)
            self.assertIn('TIKU_NPU_MODEL_NAME "network_rel.bin"', text)
            stamp = h.stat().st_mtime_ns
            self.assertFalse(board.write_model_header(TIKU_ROOT, blob, h))
            self.assertEqual(h.stat().st_mtime_ns, stamp)   # not touched

    def test_a_stale_header_is_replaced(self):
        blob = DATA / "network_rel.bin"
        with tempfile.TemporaryDirectory() as d:
            h = Path(d) / "manifest.h"
            h.write_text("#define TIKU_NPU_MODEL_FILE_BYTES 1U\n")
            self.assertTrue(board.write_model_header(TIKU_ROOT, blob, h))
            self.assertNotIn("FILE_BYTES 1U", h.read_text())

    def test_a_bad_blob_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "network_rel.bin"
            bad.write_bytes(b"\0" * 4096)
            with self.assertRaises(board.BoardError):
                board.write_model_header(TIKU_ROOT, bad, Path(d) / "m.h")
            self.assertFalse((Path(d) / "m.h").exists())

    def test_missing_packer(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(board.BoardError):
                board.write_model_header(d, DATA / "network_rel.bin")


if __name__ == "__main__":
    unittest.main()
