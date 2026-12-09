"""Board control: build, load and reset through the scripts in host/scripts,
and the build manifest the run checks HELLO against.

The scripts run in an MSYS2 login shell (make is only on PATH there).  They
are called with an argument list, never through PowerShell, which strips
embedded quotes and drops make variables.
"""
from __future__ import annotations

import datetime as _dt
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
    q = buf["intq"]
    if len(q["scales"]) != 1 or len(q["offsets"]) != 1:
        raise BoardError("model input is quantised per channel")
    return {"in_width": w, "in_height": h, "in_scale": float(q["scales"][0]),
            "in_zero_point": int(q["offsets"][0]),
            "tensor_len": buf["size_bytes"]}


def read_manifest(path: Path | str) -> dict:
    with open(path) as f:
        return json.load(f)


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
        CRC and max_det are compiled in."""
        c_info, model_blob = Path(c_info), Path(model_blob)
        inp = model_input(c_info)
        crc = file_crc32(model_blob)
        out_dir = Path(out_dir or self.cfg.build_dir / ("model_%08x" % crc))
        flags = ["-DHS_MODEL_CRC=0x%08XUL" % crc]
        if max_det is not None and max_det != DEFAULT_MAX_DET:
            flags += ["-DHS_MAX_DET=%d" % max_det,
                      "-DEDGE_PP_MAX_OUT=%d" % (max_det + 1)]
        if extra_cflags:
            flags.append(extra_cflags)
        cflags = " ".join(flags)
        self._run("build.sh", self.cfg.tiku_root.as_posix(),
                  out_dir.resolve().as_posix(), cflags)
        manifest = {
            "schema": 1,
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "model_crc": crc,
            "model_blob": str(model_blob.resolve()),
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
