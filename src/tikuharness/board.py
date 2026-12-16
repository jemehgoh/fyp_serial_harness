"""Board control: build, load and reset through the scripts in host/scripts,
and the build manifest the run checks HELLO against.

The scripts run in an MSYS2 login shell (make is only on PATH there).  They
are called with an argument list, never through PowerShell, which strips
embedded quotes and drops make variables.
"""
from __future__ import annotations

import datetime as _dt
import importlib.util
import json
import logging
import os
import subprocess
import zlib
from pathlib import Path
from typing import Optional

from . import wire
from .config import HostConfig

log = logging.getLogger(__name__)

MANIFEST_NAME = "harness_manifest.json"
DEFAULT_MAX_DET = 15            # HS_MAX_DET = EDGE_PP_MAX_OUT - 1 in the firmware
# The head: three grids at strides 8, 16 and 32 of the square input, 85 values
# per cell (edge_postprocess.h).
STRIDES = (8, 16, 32)
ROW_VALUES = 85


def edge_pp_rows(size: int) -> int:
    """Output rows of a model with this input side (edge_pp_rows in the
    firmware): 192 -> 756, 256 -> 1344, 320 -> 2100."""
    if size < STRIDES[-1] or size % STRIDES[-1]:
        raise ValueError("input size %r is not a positive multiple of %d"
                         % (size, STRIDES[-1]))
    return sum((size // s) ** 2 for s in STRIDES)


class BoardError(RuntimeError):
    pass


def file_crc32(path: Path) -> int:
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def model_input(c_info_path: Path) -> dict:
    """Input shape and quantisation from stedgeai's network_c_info.json.

    Refuses a model the protocol can't feed: not int8, not planar (CHW),
    or not 3 channels (sections 6.1, 6.2)."""
    with open(c_info_path) as f:
        info = json.load(f)
    graph = info["graphs"][0]
    if len(graph["inputs"]) != 1:
        raise BoardError("model has %d inputs" % len(graph["inputs"]))
    buf = next(b for b in info["buffers"] if b["id"] == graph["inputs"][0])
    if buf["format"] != "STAI_FORMAT_S8":
        raise BoardError("model input is %s, the protocol needs int8" % buf["format"])
    if not buf.get("channel_first"):
        raise BoardError("model input is channels-last; the protocol needs CHW")
    n, c, h, w = buf["shape"]
    if (n, c) != (1, 3):
        raise BoardError("model input shape %r" % (buf["shape"],))
    if h != w:
        raise BoardError("model input is %dx%d; the decoder needs a square "
                         "input" % (w, h))
    try:
        rows = edge_pp_rows(w)
    except ValueError as e:
        raise BoardError("model input: %s" % e) from None
    if len(graph["outputs"]) != 1:
        raise BoardError("model has %d outputs" % len(graph["outputs"]))
    out = next(b for b in info["buffers"] if b["id"] == graph["outputs"][0])
    if list(out["shape"]) != [1, rows, ROW_VALUES]:
        raise BoardError("model output shape %r, expected %r for a %d input"
                         % (out["shape"], [1, rows, ROW_VALUES], w))
    q = buf["intq"]
    if len(q["scales"]) != 1 or len(q["offsets"]) != 1:
        raise BoardError("model input is quantised per channel")
    return {"in_width": w, "in_height": h, "in_scale": float(q["scales"][0]),
            "in_zero_point": int(q["offsets"][0]),
            "n_rows": rows, "tensor_len": buf["size_bytes"]}


MODEL_HEADER = Path("arch/stm32n6/tiku_n6_model_manifest.h")
MODEL_NAME = "network_rel.bin"        # the one name the firmware's store knows


def write_model_header(tiku_root: Path, model_blob: Path,
                       header: Optional[Path] = None) -> bool:
    """Make the firmware's compiled-in model manifest describe model_blob.

    The firmware checks the model in the NOR slot against the length and CRC in
    arch/stm32n6/tiku_n6_model_manifest.h (generated, git-ignored) and refuses
    anything else (model setup fails with an IO error, -10), so the header has
    to be that of the model being loaded.  It is written with the tikuOS
    packer's own validator and writer (tools/npu/stm32n6_relpack.py), in the
    default XIP load mode.  Returns True if the file changed (the build then
    recompiles what depends on it); an unchanged header is not touched."""
    tiku_root = Path(tiku_root)
    packer = tiku_root / "tools" / "npu" / "stm32n6_relpack.py"
    header = Path(header) if header else tiku_root / MODEL_HEADER
    if not packer.exists():
        raise BoardError("no %s; set paths.tiku_root in harness.toml" % packer)
    spec = importlib.util.spec_from_file_location("stm32n6_relpack", packer)
    relpack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relpack)
    try:
        meta = relpack.validate(Path(model_blob).read_bytes(), "xip")
    except ValueError as e:
        raise BoardError("%s: %s" % (model_blob, e)) from None
    text = relpack.manifest_header(meta, MODEL_NAME)
    old = header.read_text(encoding="utf-8") if header.exists() else None
    if old == text:
        return False
    header.parent.mkdir(parents=True, exist_ok=True)
    with open(header, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    log.info("wrote %s for model crc 0x%08x (%d bytes)", header,
             meta["crc32"], meta["bytes"])
    return True


def read_manifest(path: Path | str) -> dict:
    with open(path) as f:
        return json.load(f)


BENCH_APP = "edge-bench"
BENCH_MANIFEST_NAME = "manifest.json"
# Model sides the camera pipe supports (edge_pipeline.h): NN_MIN_SIZE (the
# Pipe1 8x downsize limit from the 1536 crop) to EDGE_NN_MAX_SIZE (the frame
# buffer), in steps of 32 (edge_pp_rows enforces those).  The firmware reads
# the side from the model and refuses others at boot (code -24).
BENCH_MIN_NN = 192
BENCH_MAX_NN = 320
DEFAULT_BENCH_RUNS = 100
DEFAULT_BENCH_PERIOD_MS = 1000
MAX_BENCH_RUNS = 100_000
MAX_BENCH_PERIOD_MS = 600_000
WARN_BENCH_PERIOD_MS = 250          # about the slowest 192 cycle plus margin


def warn_bench_period_ms(size: int = BENCH_MIN_NN) -> int:
    """The period below which a cycle may outlast it.  Measured at 192; other
    sizes scale it by area (preprocessing and the NPU grow about with the
    pixel count), an estimate until a run at that size replaces it."""
    return -(-WARN_BENCH_PERIOD_MS * size * size
             // (BENCH_MIN_NN * BENCH_MIN_NN))


def bench_flags(runs: int, period_ms: int, keep_stream: bool,
                size: int = BENCH_MIN_NN) -> list:
    """The -D settings of the bench firmware (EDGE_BENCH_* in the app)."""
    if not 1 <= runs <= MAX_BENCH_RUNS:
        raise BoardError("runs %r is outside 1..%d" % (runs, MAX_BENCH_RUNS))
    if not 1 <= period_ms <= MAX_BENCH_PERIOD_MS:
        raise BoardError("period_ms %r is outside 1..%d"
                         % (period_ms, MAX_BENCH_PERIOD_MS))
    warn = warn_bench_period_ms(size)
    if period_ms < warn:
        log.warning("period_ms %d is below %d (for a %d model): a cycle may "
                    "outlast the period and be counted as skipped", period_ms,
                    warn, size)
    return ["-DEDGE_BENCH_RUNS=%dU" % runs,
            "-DEDGE_BENCH_PERIOD_MS=%dU" % period_ms,
            "-DEDGE_BENCH_KEEP_STREAMING=%d" % (1 if keep_stream else 0)]


def require_bench_manifest(m: dict) -> None:
    if m.get("app") != BENCH_APP:
        raise BoardError("manifest is not a %s build (app=%r)"
                         % (BENCH_APP, m.get("app")))


class Board:
    def __init__(self, cfg: HostConfig, log_path: Optional[Path] = None):
        self.cfg = cfg
        self.log_path = log_path
        self.image: Optional[Path] = None     # set by build() or use_manifest()

    # --- running the scripts --------------------------------------------

    def _run(self, script: str, *args: str) -> None:
        env = dict(os.environ, MSYSTEM=self.cfg.msystem, CHERE_INVOKING="1")
        if self.cfg.stm32_cube:
            env["STM32N6_CUBE"] = self.cfg.stm32_cube
        cmd = [str(self.cfg.bash), "-l",
               (self.cfg.scripts_dir / script).as_posix(), *args]
        log.info("running %s", " ".join(cmd))
        out = open(self.log_path, "a") if self.log_path else None
        try:
            r = subprocess.run(cmd, env=env, stdout=out or subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
        finally:
            if out:
                out.close()
        if r.returncode != 0:
            tail = "" if out else "\n" + (r.stdout or "")[-2000:]
            raise BoardError("%s exited with %d%s" % (script, r.returncode, tail))

    # --- build ----------------------------------------------------------

    def build(self, c_info: Path, model_blob: Path, out_dir: Optional[Path] = None,
              max_det: Optional[int] = None, extra_cflags: str = "") -> dict:
        """Build the harness for this model and write the manifest.

        The firmware reads the model from the NOR slot at run time; only its
        CRC, max_det and the candidate buffer size (one slot per output row of
        this model, so the deployed list is always the start of the eval list)
        are compiled in.  A build is therefore tied to one input size.  The
        firmware's model manifest header is rewritten from the blob first."""
        c_info, model_blob = Path(c_info), Path(model_blob)
        inp = model_input(c_info)
        crc = file_crc32(model_blob)
        header_changed = write_model_header(self.cfg.tiku_root, model_blob)
        out_dir = Path(out_dir or self.cfg.build_dir / ("model_%08x" % crc))
        flags = ["-DHS_MODEL_CRC=0x%08XUL" % crc,
                 "-DEDGE_PP_MAX_CAND=%d" % inp["n_rows"]]
        if max_det is not None and max_det != DEFAULT_MAX_DET:
            flags += ["-DHS_MAX_DET=%d" % max_det,
                      "-DEDGE_PP_MAX_OUT=%d" % (max_det + 1)]
        if extra_cflags:
            flags.append(extra_cflags)
        cflags = " ".join(flags)
        self._make("harness", out_dir, cflags)
        manifest = {
            "schema": 1,
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "model_crc": crc,
            "model_blob": str(model_blob.resolve()),
            "model_header_rewritten": header_changed,
            "c_info": str(c_info.resolve()),
            **inp,
            "max_det": max_det if max_det is not None else DEFAULT_MAX_DET,
            "n_features": 0,
            "build_flags": wire.BUILD_FLAG_HARNESS | wire.BUILD_FLAG_PROFILING,
            "extra_cflags": cflags,
            "image": str((out_dir / "main.signed.bin").resolve()),
            "elf": str((out_dir / "main.elf").resolve()),
        }
        with open(out_dir / MANIFEST_NAME, "w") as f:
            json.dump(manifest, f, indent=2)
        self.image = Path(manifest["image"])
        return manifest

    def _make(self, app: str, out_dir: Path, cflags: str) -> None:
        self._run("build.sh", self.cfg.tiku_root.as_posix(),
                  Path(out_dir).resolve().as_posix(), app, cflags)

    def build_bench(self, c_info: Path, model_blob: Path,
                    runs: int = DEFAULT_BENCH_RUNS,
                    period_ms: int = DEFAULT_BENCH_PERIOD_MS,
                    keep_stream: bool = False,
                    out_dir: Optional[Path] = None,
                    extra_cflags: str = "") -> dict:
        """Build the pipeline bench firmware (edge_bench_plan.md) and write
        its manifest.

        The model is read from the NOR slot at run time, as for the harness;
        only the model header (checked by the firmware against the NOR copy)
        and the bench settings are compiled in.  The harness's HS_* and
        EDGE_PP_* flags are not passed: the bench uses the postprocessing
        defaults, like edge_detect."""
        c_info, model_blob = Path(c_info), Path(model_blob)
        inp = model_input(c_info)
        if not BENCH_MIN_NN <= inp["in_width"] <= BENCH_MAX_NN:
            raise BoardError(
                "the bench camera pipe takes model sides %d..%d; this model "
                "is %d (EDGE_NN_MAX_SIZE in edge_pipeline.h sets the top)"
                % (BENCH_MIN_NN, BENCH_MAX_NN, inp["in_width"]))
        flags = bench_flags(runs, period_ms, keep_stream, inp["in_width"])
        crc = file_crc32(model_blob)
        header_changed = write_model_header(self.cfg.tiku_root, model_blob)
        out_dir = Path(out_dir or self.cfg.build_dir
                       / ("bench_%d_%08x" % (inp["in_width"], crc)))
        if extra_cflags:
            flags.append(extra_cflags)
        cflags = " ".join(flags)
        self._make(BENCH_APP, out_dir, cflags)
        manifest = {
            "schema": 1,
            "app": BENCH_APP,
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "model_crc": crc,
            "model_blob": str(model_blob.resolve()),
            "model_header_rewritten": header_changed,
            "c_info": str(c_info.resolve()),
            **inp,
            "bench": {"runs": runs, "period_ms": period_ms,
                      "keep_stream": bool(keep_stream)},
            "extra_cflags": cflags,
            "image": str((out_dir / "main.signed.bin").resolve()),
            "elf": str((out_dir / "main.elf").resolve()),
        }
        with open(out_dir / BENCH_MANIFEST_NAME, "w") as f:
            json.dump(manifest, f, indent=2)
        self.image = Path(manifest["image"])
        return manifest

    def use_manifest(self, manifest: dict) -> None:
        self.image = Path(manifest["image"])

    # --- load / reset ---------------------------------------------------

    def load(self, image: Optional[Path] = None) -> None:
        """Load the firmware and leave the board running the harness.

        Does not touch the model: that is load_model(), a separate step."""
        image = Path(image or self.image or "")
        if not image.is_file():
            raise BoardError("no firmware image to load: %s" % image)
        self._run("load.sh", image.resolve().as_posix())

    def load_model(self, model_blob: Path) -> None:
        """Write the model to the NOR slot (verified).

        The harness is gone afterwards and the board usually needs a
        power-cycle before load() can use DFU."""
        model_blob = Path(model_blob)
        if not model_blob.is_file():
            raise BoardError("no model blob: %s" % model_blob)
        self._run("load_model.sh", model_blob.resolve().as_posix())

    def reset(self) -> None:
        """SWD reset.  The RAM-loaded harness is lost: follow with load()."""
        self._run("reset.sh")

    def reload(self) -> None:
        """Recovery's "reset the board": reload the same image."""
        self.load()
