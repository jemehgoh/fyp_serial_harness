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
import re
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


def _relpack(tiku_root: Path):
    """The tikuOS packer (tools/npu/stm32n6_relpack.py), loaded as a module."""
    packer = Path(tiku_root) / "tools" / "npu" / "stm32n6_relpack.py"
    if not packer.exists():
        raise BoardError("no %s; set paths.tiku_root in harness.toml" % packer)
    spec = importlib.util.spec_from_file_location("stm32n6_relpack", packer)
    relpack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relpack)
    return relpack


def model_meta(tiku_root: Path, model_blob: Path) -> dict:
    """The blob's packer metadata in XIP mode: bytes, crc32, exec_ram_xip
    (the working RAM), ext_ram_bytes (the external activation RAM), ...

    The packer's own external-RAM limit is lifted here: memory_layout() checks
    the external RAM against the ext part the build will actually have."""
    relpack = _relpack(tiku_root)
    try:
        return relpack.validate(Path(model_blob).read_bytes(), "xip",
                                max_ext_ram=1 << 32)
    except ValueError as e:
        raise BoardError("%s: %s" % (model_blob, e)) from None


def write_model_header(tiku_root: Path, model_blob: Path,
                       header: Optional[Path] = None,
                       meta: Optional[dict] = None) -> bool:
    """Make the firmware's compiled-in model manifest describe model_blob.

    The firmware checks the model in the NOR slot against the length and CRC in
    arch/stm32n6/tiku_n6_model_manifest.h (generated, git-ignored) and refuses
    anything else (model setup fails with an IO error, -10), so the header has
    to be that of the model being loaded.  It is written with the tikuOS
    packer's own validator and writer (tools/npu/stm32n6_relpack.py), in the
    default XIP load mode.  meta is model_meta() of the blob, read here if not
    given.  Returns True if the file changed (the build then recompiles what
    depends on it); an unchanged header is not touched."""
    tiku_root = Path(tiku_root)
    header = Path(header) if header else tiku_root / MODEL_HEADER
    relpack = _relpack(tiku_root)
    if meta is None:
        meta = model_meta(tiku_root, model_blob)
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


# --- NPU memory layout (make variables) --------------------------------------
#
# Where a model's RAM goes is decided by the firmware at bind time
# (plan_exec_placement() in arch/stm32n6/tiku_npu_llaton.c), but the PSRAM
# areas it can choose from are sized at build time by these make variables
# (Makefile, near TIKU_NPU_EXEC_PSRAM):
#   TIKU_NPU_EXEC_PSRAM      1 MB working-RAM part of the PSRAM NPU slot
#   TIKU_NPU_EXT_PSRAM       the slot's ext part, for the external RAM
#   TIKU_HSPI_NPU_EXT_BYTES  size of the ext part (default 3 MB)
# The harness sets the first two on every build from the model (the external
# RAM can go only in the ext part: the NPU SRAM reservation starts with the
# model's fixed pools, so a bind there fails with -6) and passes them on the
# make command line, which the Makefile's flag guard fingerprints; settings
# from the environment are not, so they are not passed to make at all.
MAKE_EXEC_PSRAM = "TIKU_NPU_EXEC_PSRAM"
MAKE_EXT_PSRAM = "TIKU_NPU_EXT_PSRAM"
MAKE_EXT_BYTES = "TIKU_HSPI_NPU_EXT_BYTES"
LAYOUT_VARS = (MAKE_EXEC_PSRAM, MAKE_EXT_PSRAM, MAKE_EXT_BYTES)
PSRAM_EXEC_BYTES = 1 << 20              # TIKU_HSPI_NPU_EXEC_BYTES
DEFAULT_EXT_BYTES = 3 << 20             # the Makefile's TIKU_HSPI_NPU_EXT_BYTES
# Set by build.sh itself, or carrying the -D flags: not for --make-var.
RESERVED_MAKE_VARS = ("MCU", "BOARD", "STM32N6_CUBE", "EXTRA_CFLAGS")
_MAKE_VAR_NAME = re.compile(r"[A-Z_][A-Z0-9_]*\Z")


def _round32(n: int) -> int:
    return (n + 31) & ~31


def parse_make_vars(items) -> dict:
    """--make-var KEY=VALUE items to a dict (a later KEY wins)."""
    out = {}
    for item in items or ():
        key, sep, value = item.partition("=")
        if not sep or not _MAKE_VAR_NAME.match(key):
            raise BoardError("--make-var %r: expected NAME=VALUE with an "
                             "upper-case make variable name" % item)
        if key in RESERVED_MAKE_VARS:
            raise BoardError("--make-var %s: set by build.sh (use "
                             "--extra-cflags for -D flags)" % key)
        if any(c.isspace() for c in value):
            raise BoardError("--make-var %r: the value has white space" % item)
        out[key] = value
    return out


def check_extra_cflags(extra_cflags: str) -> None:
    """Refuse a -D for a layout variable: the Makefile adds its own -D for
    each, and also uses them itself (MPU regions, the SRAM reservation)."""
    for name in LAYOUT_VARS:
        if re.search(r"-D\s*%s\b" % name, extra_cflags or ""):
            raise BoardError("%s is a make variable, not a C flag: use "
                             "--make-var %s=..." % (name, name))


def _int_var(make_vars: dict, name: str, default: int) -> int:
    value = make_vars.get(name)
    if value is None:
        return default
    try:
        return int(value, 0)
    except ValueError:
        raise BoardError("%s=%r is not a number" % (name, value)) from None


def memory_layout(meta: dict, make_vars: Optional[dict] = None):
    """Choose the NPU layout make variables for a model.

    meta is model_meta() of the blob; make_vars the --make-var overrides,
    which win.  Returns (make_vars, memory): every make variable to pass, the
    layout ones included, and a summary for the build manifest.  Refuses a
    layout the model cannot bind in; warns where the firmware would have to
    fall back to the NPU SRAM reservation."""
    out = dict(make_vars or {})
    exec_bytes = int(meta["exec_ram_xip"])
    ext_bytes = int(meta.get("ext_ram_bytes", 0))
    exec_psram = _int_var(out, MAKE_EXEC_PSRAM, 1)
    ext_psram = _int_var(out, MAKE_EXT_PSRAM,
                         1 if ext_bytes and exec_psram else 0)
    if exec_psram not in (0, 1) or ext_psram not in (0, 1):
        raise BoardError("%s and %s take 0 or 1"
                         % (MAKE_EXEC_PSRAM, MAKE_EXT_PSRAM))
    if ext_psram and not exec_psram:
        raise BoardError("%s=1 needs %s=1: the ext part is the upper part of "
                         "the PSRAM NPU slot" % (MAKE_EXT_PSRAM, MAKE_EXEC_PSRAM))
    out[MAKE_EXEC_PSRAM] = str(exec_psram)
    out[MAKE_EXT_PSRAM] = str(ext_psram)
    ext_part = 0
    if ext_psram:
        ext_part = _int_var(out, MAKE_EXT_BYTES, DEFAULT_EXT_BYTES)
        if ext_part <= 0 or ext_part % 4096:
            raise BoardError("%s=%d must be a positive multiple of 4096"
                             % (MAKE_EXT_BYTES, ext_part))
        out[MAKE_EXT_BYTES] = str(ext_part)
        if _round32(ext_bytes) > ext_part:
            raise BoardError(
                "the model needs %d B of external RAM but the PSRAM ext part "
                "is %d B (%s)" % (ext_bytes, ext_part, MAKE_EXT_BYTES))
    elif MAKE_EXT_BYTES in out:
        raise BoardError("%s without %s=1 has no effect"
                         % (MAKE_EXT_BYTES, MAKE_EXT_PSRAM))
    if ext_bytes and not ext_psram:
        log.warning("the model needs %d B of external RAM and the build has "
                    "no PSRAM ext part: it binds only if the NPU SRAM "
                    "reservation has room beside the fixed pools (usually "
                    "not: bind fails with -6)", ext_bytes)
    exec_in_psram = bool(exec_psram) and _round32(exec_bytes) <= PSRAM_EXEC_BYTES
    if exec_psram and not exec_in_psram:
        log.warning("the model's working RAM (%d B) does not fit the %d B "
                    "PSRAM part: the firmware falls back to the NPU SRAM "
                    "reservation", exec_bytes, PSRAM_EXEC_BYTES)
    memory = {"exec_ram_xip": exec_bytes, "ext_ram_bytes": ext_bytes,
              "exec_in_psram": exec_in_psram,
              "ext_in_psram": bool(ext_bytes) and bool(ext_psram),
              "ext_part_bytes": ext_part}
    return out, memory


def make_var_args(make_vars: dict) -> list:
    """KEY=VALUE arguments for build.sh, in a stable order."""
    return ["%s=%s" % (k, make_vars[k]) for k in sorted(make_vars)]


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

    def _run(self, script: str, *args: str, clean_env: bool = False) -> None:
        env = dict(os.environ, MSYSTEM=self.cfg.msystem, CHERE_INVOKING="1")
        if clean_env:
            # make reads its variables from the environment too, and the
            # flag guard does not fingerprint those: a TIKU_* left in the
            # shell would change a build without a trace.  Use --make-var.
            dropped = sorted(k for k in env if k.upper().startswith("TIKU_"))
            for k in dropped:
                del env[k]
            if dropped:
                log.warning("not passing %s from the environment to make "
                            "(use --make-var)", ", ".join(dropped))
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
              max_det: Optional[int] = None, extra_cflags: str = "",
              make_vars: Optional[dict] = None) -> dict:
        """Build the harness for this model and write the manifest.

        The firmware reads the model from the NOR slot at run time; only its
        CRC, max_det and the candidate buffer size (one slot per output row of
        this model, so the deployed list is always the start of the eval list)
        are compiled in.  A build is therefore tied to one input size.  The
        firmware's model manifest header is rewritten from the blob first.
        make_vars are --make-var overrides; the NPU memory layout is chosen
        from the model (memory_layout())."""
        c_info, model_blob = Path(c_info), Path(model_blob)
        inp = model_input(c_info)
        crc = file_crc32(model_blob)
        header_changed, mvars, memory = self._prepare(model_blob, extra_cflags,
                                                      make_vars)
        out_dir = Path(out_dir or self.cfg.build_dir / ("model_%08x" % crc))
        flags = ["-DHS_MODEL_CRC=0x%08XUL" % crc,
                 "-DEDGE_PP_MAX_CAND=%d" % inp["n_rows"]]
        if max_det is not None and max_det != DEFAULT_MAX_DET:
            flags += ["-DHS_MAX_DET=%d" % max_det,
                      "-DEDGE_PP_MAX_OUT=%d" % (max_det + 1)]
        if extra_cflags:
            flags.append(extra_cflags)
        cflags = " ".join(flags)
        self._make("harness", out_dir, cflags, mvars)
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
            "make_vars": mvars,
            "memory": memory,
            "image": str((out_dir / "main.signed.bin").resolve()),
            "elf": str((out_dir / "main.elf").resolve()),
        }
        with open(out_dir / MANIFEST_NAME, "w") as f:
            json.dump(manifest, f, indent=2)
        self.image = Path(manifest["image"])
        return manifest

    def _prepare(self, model_blob: Path, extra_cflags: str,
                 make_vars: Optional[dict]):
        """Check the build settings against the model, then write the model
        header: (header_changed, make_vars, memory).  Nothing is written if
        the layout is refused."""
        check_extra_cflags(extra_cflags)
        meta = model_meta(self.cfg.tiku_root, model_blob)
        mvars, memory = memory_layout(meta, make_vars)
        log.info("NPU layout: %s (working RAM %d B, external RAM %d B)",
                 " ".join(make_var_args(mvars)), memory["exec_ram_xip"],
                 memory["ext_ram_bytes"])
        changed = write_model_header(self.cfg.tiku_root, model_blob, meta=meta)
        return changed, mvars, memory

    def _make(self, app: str, out_dir: Path, cflags: str,
              make_vars: Optional[dict] = None) -> None:
        self._run("build.sh", self.cfg.tiku_root.as_posix(),
                  Path(out_dir).resolve().as_posix(), app, cflags,
                  *make_var_args(make_vars or {}), clean_env=True)

    def build_bench(self, c_info: Path, model_blob: Path,
                    runs: int = DEFAULT_BENCH_RUNS,
                    period_ms: int = DEFAULT_BENCH_PERIOD_MS,
                    keep_stream: bool = False,
                    out_dir: Optional[Path] = None,
                    extra_cflags: str = "",
                    make_vars: Optional[dict] = None) -> dict:
        """Build the pipeline bench firmware (edge_bench_plan.md) and write
        its manifest.

        The model is read from the NOR slot at run time, as for the harness;
        only the model header (checked by the firmware against the NOR copy)
        and the bench settings are compiled in.  The harness's HS_* and
        EDGE_PP_* flags are not passed: the bench uses the postprocessing
        defaults, like edge_detect.  make_vars and the memory layout as for
        build()."""
        c_info, model_blob = Path(c_info), Path(model_blob)
        inp = model_input(c_info)
        if not BENCH_MIN_NN <= inp["in_width"] <= BENCH_MAX_NN:
            raise BoardError(
                "the bench camera pipe takes model sides %d..%d; this model "
                "is %d (EDGE_NN_MAX_SIZE in edge_pipeline.h sets the top)"
                % (BENCH_MIN_NN, BENCH_MAX_NN, inp["in_width"]))
        flags = bench_flags(runs, period_ms, keep_stream, inp["in_width"])
        crc = file_crc32(model_blob)
        header_changed, mvars, memory = self._prepare(model_blob, extra_cflags,
                                                      make_vars)
        out_dir = Path(out_dir or self.cfg.build_dir
                       / ("bench_%d_%08x" % (inp["in_width"], crc)))
        if extra_cflags:
            flags.append(extra_cflags)
        cflags = " ".join(flags)
        self._make(BENCH_APP, out_dir, cflags, mvars)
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
            "make_vars": mvars,
            "memory": memory,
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
