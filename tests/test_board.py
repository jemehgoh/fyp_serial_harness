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


class _FakeBoard(board.Board):
    """Board whose make step is recorded instead of run."""

    def __init__(self, root, build_dir):
        from tikuharness.config import HostConfig
        cfg = HostConfig()
        cfg.tiku_root, cfg.build_dir = Path(root), Path(build_dir)
        super().__init__(cfg)
        self.calls = []
        self.run_kw = []

    def _run(self, script, *args, **kw):
        self.calls.append((script, args))
        self.run_kw.append(kw)


class BenchFlagsTest(unittest.TestCase):
    def test_flags(self):
        self.assertEqual(board.bench_flags(10, 500, True),
                         ["-DEDGE_BENCH_RUNS=10U", "-DEDGE_BENCH_PERIOD_MS=500U",
                          "-DEDGE_BENCH_KEEP_STREAMING=1"])
        self.assertEqual(board.bench_flags(100, 1000, False)[2],
                         "-DEDGE_BENCH_KEEP_STREAMING=0")

    def test_period_warning_scales_with_size(self):
        self.assertEqual(board.warn_bench_period_ms(192), 250)
        self.assertEqual(board.warn_bench_period_ms(320), 695)
        with self.assertLogs(board.log, "WARNING"):
            board.bench_flags(10, 500, False, 320)
        with self.assertNoLogs(board.log, "WARNING"):
            board.bench_flags(10, 500, False, 192)

    def test_refuses(self):
        for runs, period in ((0, 1000), (board.MAX_BENCH_RUNS + 1, 1000),
                             (10, 0), (10, board.MAX_BENCH_PERIOD_MS + 1)):
            with self.subTest(runs=runs, period=period), \
                    self.assertRaises(board.BoardError):
                board.bench_flags(runs, period, False)

    def test_manifest_check(self):
        board.require_bench_manifest({"app": "edge-bench"})
        with self.assertRaises(board.BoardError):
            board.require_bench_manifest({"build_flags": 3})


class BuildTest(unittest.TestCase):
    def setUp(self):
        import unittest.mock as mock
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        self.blob = d / "network_rel.bin"
        self.blob.write_bytes(b"model")
        self.info = d / "network_c_info.json"
        self.board = _FakeBoard(d / "root", d / "build")
        p = mock.patch.object(board, "write_model_header", return_value=True)
        self.header = p.start()
        self.addCleanup(p.stop)
        self.meta = {"exec_ram_xip": 320192, "ext_ram_bytes": 0}
        p = mock.patch.object(board, "model_meta",
                              side_effect=lambda root, blob: dict(self.meta))
        p.start()
        self.addCleanup(p.stop)

    def write_info(self, size):
        self.info.write_text(json.dumps(c_info(size)))

    def test_bench_build(self):
        self.write_info(192)
        out = Path(self.tmp.name) / "out"
        out.mkdir()
        m = self.board.build_bench(self.info, self.blob, runs=10, period_ms=500,
                                   keep_stream=True, out_dir=out,
                                   extra_cflags="-DEDGE_BENCH_FORCE_TIMEOUT_ROUND=1U")
        script, args = self.board.calls[0]
        self.assertEqual(script, "build.sh")
        self.assertEqual(args[2], "edge-bench")
        self.assertEqual(args[3], "-DEDGE_BENCH_RUNS=10U "
                         "-DEDGE_BENCH_PERIOD_MS=500U "
                         "-DEDGE_BENCH_KEEP_STREAMING=1 "
                         "-DEDGE_BENCH_FORCE_TIMEOUT_ROUND=1U")
        self.assertNotIn("HS_", args[3])
        self.assertNotIn("EDGE_PP_", args[3])
        self.assertEqual(args[4:], ("TIKU_NPU_EXEC_PSRAM=1",
                                    "TIKU_NPU_EXT_PSRAM=0"))
        self.assertEqual(self.board.run_kw[0], {"clean_env": True})
        saved = board.read_manifest(out / board.BENCH_MANIFEST_NAME)
        self.assertEqual(saved, m)
        board.require_bench_manifest(saved)
        self.assertEqual(saved["in_width"], 192)
        self.assertEqual(saved["bench"], {"runs": 10, "period_ms": 500,
                                          "keep_stream": True})
        self.assertEqual(saved["image"], str((out / "main.signed.bin").resolve()))
        self.assertEqual(self.board.image, Path(saved["image"]))

    def test_default_out_dir(self):
        import zlib
        self.write_info(192)
        out = (Path(self.tmp.name) / "build"
               / ("bench_192_%08x" % zlib.crc32(b"model")))
        out.mkdir(parents=True)
        m = self.board.build_bench(self.info, self.blob)
        self.assertEqual(Path(m["image"]).parent, out.resolve())

    def test_supported_sizes(self):
        for size in (192, 256, 320):
            self.write_info(size)
            out = Path(self.tmp.name) / ("out%d" % size)
            out.mkdir()
            m = self.board.build_bench(self.info, self.blob, out_dir=out)
            self.assertEqual((m["in_width"], m["n_rows"]),
                             (size, board.edge_pp_rows(size)))
        self.assertEqual(len(self.board.calls), 3)

    def test_other_sizes_refused(self):
        # 160: below the Pipe1 8x downsize limit; 352: above the frame buffer.
        for size in (board.BENCH_MIN_NN - 32, board.BENCH_MAX_NN + 32):
            self.write_info(size)
            with self.assertRaises(board.BoardError):
                self.board.build_bench(self.info, self.blob)
        self.assertEqual(self.board.calls, [])

    def test_harness_build_is_unchanged(self):
        import zlib
        self.write_info(192)
        out = Path(self.tmp.name) / "hout"
        out.mkdir()
        self.board.build(self.info, self.blob, out_dir=out)
        _, args = self.board.calls[0]
        self.assertEqual(args[2], "harness")
        self.assertEqual(args[3], "-DHS_MODEL_CRC=0x%08XUL -DEDGE_PP_MAX_CAND=756"
                         % zlib.crc32(b"model"))
        self.assertEqual(args[4:], ("TIKU_NPU_EXEC_PSRAM=1",
                                    "TIKU_NPU_EXT_PSRAM=0"))

    def test_ext_model_gets_the_ext_part(self):
        self.write_info(192)
        self.meta["ext_ram_bytes"] = 589824
        for name, call in (
                ("bench", lambda out: self.board.build_bench(
                    self.info, self.blob, out_dir=out)),
                ("harness", lambda out: self.board.build(
                    self.info, self.blob, out_dir=out))):
            with self.subTest(name):
                out = Path(self.tmp.name) / ("ext_" + name)
                out.mkdir()
                self.board.calls.clear()
                m = call(out)
                _, args = self.board.calls[0]
                self.assertEqual(args[4:], ("TIKU_HSPI_NPU_EXT_BYTES=3145728",
                                            "TIKU_NPU_EXEC_PSRAM=1",
                                            "TIKU_NPU_EXT_PSRAM=1"))
                self.assertEqual(m["make_vars"], {
                    "TIKU_NPU_EXEC_PSRAM": "1", "TIKU_NPU_EXT_PSRAM": "1",
                    "TIKU_HSPI_NPU_EXT_BYTES": "3145728"})
                self.assertEqual(m["memory"], {
                    "exec_ram_xip": 320192, "ext_ram_bytes": 589824,
                    "exec_in_psram": True, "ext_in_psram": True,
                    "ext_part_bytes": 3145728})

    def test_make_vars_are_passed_and_recorded(self):
        self.write_info(192)
        out = Path(self.tmp.name) / "mv"
        out.mkdir()
        m = self.board.build_bench(self.info, self.blob, out_dir=out,
                                   make_vars={"TIKU_PROF_ENABLE": "1"})
        _, args = self.board.calls[0]
        self.assertIn("TIKU_PROF_ENABLE=1", args[4:])
        self.assertEqual(board.read_manifest(out / board.BENCH_MANIFEST_NAME)
                         ["make_vars"]["TIKU_PROF_ENABLE"], "1")

    def test_a_refused_layout_builds_nothing(self):
        self.write_info(192)
        self.meta["ext_ram_bytes"] = 4 << 20       # over the 3 MB ext part
        with self.assertRaises(board.BoardError):
            self.board.build_bench(self.info, self.blob)
        with self.assertRaises(board.BoardError):
            self.board.build(self.info, self.blob)
        self.meta["ext_ram_bytes"] = 0
        with self.assertRaises(board.BoardError):
            self.board.build_bench(self.info, self.blob,
                                   extra_cflags="-DTIKU_NPU_EXT_PSRAM=1")
        self.assertEqual(self.board.calls, [])
        self.header.assert_not_called()


class LayoutTest(unittest.TestCase):
    EXT = 589824            # the tiny 192 model's external RAM

    def layout(self, ext=0, exec_ram=320192, **make_vars):
        return board.memory_layout(
            {"exec_ram_xip": exec_ram, "ext_ram_bytes": ext}, make_vars)

    def test_no_ext_ram(self):
        v, m = self.layout()
        self.assertEqual(v, {"TIKU_NPU_EXEC_PSRAM": "1",
                             "TIKU_NPU_EXT_PSRAM": "0"})
        self.assertTrue(m["exec_in_psram"])
        self.assertFalse(m["ext_in_psram"])
        self.assertEqual(m["ext_part_bytes"], 0)

    def test_ext_ram_turns_the_ext_part_on(self):
        v, m = self.layout(self.EXT)
        self.assertEqual(v["TIKU_NPU_EXT_PSRAM"], "1")
        self.assertEqual(v["TIKU_HSPI_NPU_EXT_BYTES"], str(3 << 20))
        self.assertTrue(m["ext_in_psram"])

    def test_ext_part_size(self):
        v, m = self.layout(self.EXT, TIKU_HSPI_NPU_EXT_BYTES="0x100000")
        self.assertEqual(v["TIKU_HSPI_NPU_EXT_BYTES"], "1048576")
        self.assertEqual(m["ext_part_bytes"], 1 << 20)
        for bad in ("524288", "1000", "0", "-4096", "lots"):
            with self.subTest(bad), self.assertRaises(board.BoardError):
                self.layout(self.EXT, TIKU_HSPI_NPU_EXT_BYTES=bad)
        with self.assertRaises(board.BoardError):
            self.layout((3 << 20) + 1)

    def test_overrides(self):
        with self.assertLogs(board.log, "WARNING"):
            v, m = self.layout(self.EXT, TIKU_NPU_EXT_PSRAM="0")
        self.assertEqual(v["TIKU_NPU_EXT_PSRAM"], "0")
        self.assertNotIn("TIKU_HSPI_NPU_EXT_BYTES", v)
        self.assertFalse(m["ext_in_psram"])
        v, m = self.layout(TIKU_NPU_EXT_PSRAM="1")   # allowed, unused
        self.assertEqual(v["TIKU_NPU_EXT_PSRAM"], "1")
        self.assertFalse(m["ext_in_psram"])
        with self.assertLogs(board.log, "WARNING"):
            v, m = self.layout(self.EXT, TIKU_NPU_EXEC_PSRAM="0")
        self.assertEqual(v, {"TIKU_NPU_EXEC_PSRAM": "0",
                             "TIKU_NPU_EXT_PSRAM": "0"})
        self.assertFalse(m["exec_in_psram"])

    def test_refused_overrides(self):
        for kw in ({"TIKU_NPU_EXEC_PSRAM": "0", "TIKU_NPU_EXT_PSRAM": "1"},
                   {"TIKU_NPU_EXT_PSRAM": "2"},
                   {"TIKU_NPU_EXEC_PSRAM": "yes"},
                   {"TIKU_HSPI_NPU_EXT_BYTES": "1048576"}):
            with self.subTest(kw), self.assertRaises(board.BoardError):
                self.layout(**kw)

    def test_big_working_ram_falls_back(self):
        with self.assertLogs(board.log, "WARNING"):
            _, m = self.layout(exec_ram=(1 << 20) + 1)
        self.assertFalse(m["exec_in_psram"])

    def test_parse_make_vars(self):
        self.assertEqual(board.parse_make_vars(
            ["A=1", "TIKU_X=a=b", "A=2", "EMPTY="]),
            {"A": "2", "TIKU_X": "a=b", "EMPTY": ""})
        self.assertEqual(board.parse_make_vars(None), {})
        for bad in ("NOEQ", "lower=1", "1X=1", "=1", "A=b c",
                    "EXTRA_CFLAGS=-DX", "MCU=stm32n6"):
            with self.subTest(bad), self.assertRaises(board.BoardError):
                board.parse_make_vars([bad])

    def test_extra_cflags_check(self):
        board.check_extra_cflags("-DEDGE_BENCH_RUNS=1U -DTIKU_NPU_EXT_PSRAMX=1")
        board.check_extra_cflags("")
        for bad in ("-DTIKU_NPU_EXT_PSRAM=1", "-D TIKU_NPU_EXEC_PSRAM=0",
                    "-DA=1 -DTIKU_HSPI_NPU_EXT_BYTES=4096UL"):
            with self.subTest(bad), self.assertRaises(board.BoardError):
                board.check_extra_cflags(bad)


class CleanEnvTest(unittest.TestCase):
    def test_tiku_vars_are_not_passed_to_make(self):
        import unittest.mock as mock
        from tikuharness.config import HostConfig
        b = board.Board(HostConfig())
        done = mock.Mock(returncode=0, stdout="")
        with mock.patch.dict(os.environ, {"TIKU_NPU_EXT_PSRAM": "1",
                                          "tiku_lower": "x", "KEEP_ME": "1"}), \
                mock.patch.object(board.subprocess, "run",
                                  return_value=done) as run:
            with self.assertLogs(board.log, "WARNING"):
                b._run("build.sh", "a", clean_env=True)
            env = run.call_args.kwargs["env"]
            self.assertNotIn("TIKU_NPU_EXT_PSRAM", env)
            self.assertNotIn("tiku_lower", env)
            self.assertEqual(env["KEEP_ME"], "1")
            b._run("load.sh", "a")
            self.assertEqual(run.call_args.kwargs["env"]["TIKU_NPU_EXT_PSRAM"],
                             "1")


@unittest.skipUnless((TIKU_ROOT / "tools" / "npu" / "stm32n6_relpack.py").exists()
                     and (DATA / "st_yolodv2tiny_192" / "network_rel.bin").exists(),
                     "no relpack or the tiny 192 model")
class RealLayoutTest(unittest.TestCase):
    def test_tiny_192_needs_the_ext_part(self):
        meta = board.model_meta(TIKU_ROOT,
                                DATA / "st_yolodv2tiny_192" / "network_rel.bin")
        self.assertEqual(meta["ext_ram_bytes"], 589824)
        v, m = board.memory_layout(meta)
        self.assertEqual(v["TIKU_NPU_EXT_PSRAM"], "1")
        self.assertTrue(m["exec_in_psram"] and m["ext_in_psram"])


if __name__ == "__main__":
    unittest.main()
