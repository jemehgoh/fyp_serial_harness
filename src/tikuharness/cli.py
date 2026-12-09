"""Command line: tikuharness {build,load,load-model,reset,hello,image}.

The full evaluation run (testcases, COCO, reports) belongs to the caller
(Script 2); these commands cover bring-up and checking a board by hand.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from . import board as board_mod
from . import session as session_mod
from . import tensor as tensor_mod
from . import timing as timing_mod
from . import wire
from .config import HostConfig
from .transport import Transport


def _print_hello(h: wire.Hello) -> None:
    for name, _, _ in wire.Hello.FIELDS:
        v = getattr(h, name)
        if name == "fw_git_sha":
            v = v.hex()
        elif name in ("model_crc", "build_flags"):
            v = "0x%08X" % v
        elif name in ("cpu_hz", "npu_hz"):
            v = "%d (%.1f MHz)" % (v, v / 1e6)
        print("  %-14s %s" % (name, v))


def _session(cfg: HostConfig, args, board=None) -> session_mod.Session:
    t = Transport.open(args.port or cfg.port, cfg.baud)
    to = session_mod.Timeouts(**cfg.timeouts)
    return session_mod.Session(t, reload=board.reload if board else None,
                               timeouts=to)


def cmd_build(cfg, args) -> int:
    b = board_mod.Board(cfg)
    m = b.build(args.c_info, args.model_blob, out_dir=args.out,
                max_det=args.max_det, extra_cflags=args.extra_cflags or "")
    print("built %s\nmanifest %s" % (m["image"],
          Path(m["image"]).with_name(board_mod.MANIFEST_NAME)))
    return 0


def cmd_load(cfg, args) -> int:
    b = board_mod.Board(cfg)
    image = args.image
    if args.manifest:
        image = board_mod.read_manifest(args.manifest)["image"]
    b.load(image)
    return 0


def cmd_load_model(cfg, args) -> int:
    board_mod.Board(cfg).load_model(args.blob)
    print("model written; power-cycle the board before the next firmware load")
    return 0


def cmd_reset(cfg, args) -> int:
    board_mod.Board(cfg).reset()
    return 0


def cmd_hello(cfg, args) -> int:
    expect = None
    if args.manifest:
        expect = session_mod.Expect.from_manifest(board_mod.read_manifest(args.manifest))
    s = _session(cfg, args)
    try:
        if args.boot:
            print("waiting for the boot HELLO ...")
            h = s.wait_boot_hello(args.timeout)
            problems = session_mod.check_hello(h, wire.PROTO_VERSION, expect)
        else:
            try:
                h = s.connect(expect)
                problems = []
            except session_mod.Incompatible as e:
                h, problems = None, e.problems
        if h:
            print("HELLO")
            _print_hello(h)
    finally:
        s.t.close()
    for p in problems:
        print("FAIL: " + p)
    print("PASS" if not problems else "FAIL")
    return 0 if not problems else 1


def cmd_image(cfg, args) -> int:
    """Send one image (PNG/JPEG letterboxed, or an .npz sample) and print RESULT."""
    import numpy as np
    s = _session(cfg, args)
    try:
        h = s.connect()
        s.configure(wire.Config.make(args.floor, max(args.floor, 0.5), args.iou,
                                     min(args.max_det or h.max_det, h.max_det)))
        if args.path.suffix == ".npz":
            data = np.load(args.path)
            sample = data[args.key][args.index]
            table = tensor_mod.quant_table(h.in_scale, h.in_zero_point)
            tensor = tensor_mod.to_wire(sample, "HWC", table)
        else:
            from PIL import Image
            im = Image.open(args.path).convert("RGB")
            r = min(h.in_width / im.width, h.in_height / im.height)
            nw, nh = max(1, round(im.width * r)), max(1, round(im.height * r))
            canvas = Image.new("RGB", (h.in_width, h.in_height), (114, 114, 114))
            canvas.paste(im.resize((nw, nh), Image.BILINEAR),
                         ((h.in_width - nw) // 2, (h.in_height - nh) // 2))
            table = tensor_mod.quant_table(h.in_scale, h.in_zero_point)
            tensor = tensor_mod.to_wire(np.asarray(canvas), "HWC", table)
        t0 = time.monotonic()
        out = s.run_image_recovering(args.image_id, tensor)
        dt = time.monotonic() - t0
    finally:
        s.t.close()
    if out.result is None:
        print("FAIL after %d retries: %s" % (out.retries, out.failure))
        return 1
    r = out.result
    ts = timing_mod.reduce(r.timing, h.prof_overhead, h.irq_counted)
    print("RESULT image %d: %d detections%s, %.2f s round trip, retries %d" %
          (r.hdr.image_id, len(r.dets), " (truncated)" if r.truncated else "",
           dt, out.retries))
    print("  " + ", ".join("%s %s" % (k, "-" if v is None else "%.1f us" % v)
                           for k, v in ts.us.items()))
    if ts.flagged:
        print("  flagged: xcheck %s, irq_npu %d" % (ts.xcheck_failed, ts.irq_npu))
    for d in r.dets:
        print("  cls %2d score %.3f box %.1f,%.1f,%.1f,%.1f" %
              (d.cls, d.score, d.x1, d.y1, d.x2, d.y2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tikuharness", description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="harness.toml (default: host/harness.toml)")
    ap.add_argument("--port", help="serial port (overrides the config)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="build the harness for a model")
    p.add_argument("--c-info", type=Path, required=True,
                   help="network_c_info.json from stedgeai's st_ai_output")
    p.add_argument("--model-blob", type=Path, required=True,
                   help="the relocatable model (network_rel.bin)")
    p.add_argument("--out", type=Path)
    p.add_argument("--max-det", type=int)
    p.add_argument("--extra-cflags")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("load", help="load the harness firmware (not the model)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=Path)
    g.add_argument("--manifest", type=Path)
    p.set_defaults(fn=cmd_load)

    p = sub.add_parser("load-model", help="write the model to the NOR slot "
                       "(then power-cycle the board before `load`)")
    p.add_argument("blob", type=Path, help="the relocatable model (network_rel.bin)")
    p.set_defaults(fn=cmd_load_model)

    p = sub.add_parser("reset", help="SWD reset (the board then waits in DFU)")
    p.set_defaults(fn=cmd_reset)

    p = sub.add_parser("hello", help="connect and run the 9.1 checks")
    p.add_argument("--manifest", type=Path, help="check against a build manifest")
    p.add_argument("--boot", action="store_true",
                   help="wait for the boot HELLO instead of asking")
    p.add_argument("--timeout", type=float, default=60.0)
    p.set_defaults(fn=cmd_hello)

    p = sub.add_parser("image", help="run one image and print the RESULT")
    p.add_argument("path", type=Path, help="an image file, or an .npz")
    p.add_argument("--key", default="x", help=".npz array name")
    p.add_argument("--index", type=int, default=0, help=".npz sample index")
    p.add_argument("--image-id", type=int, default=1)
    p.add_argument("--floor", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--max-det", type=int)
    p.set_defaults(fn=cmd_image)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = HostConfig.load(args.config)
    try:
        return args.fn(cfg, args)
    except (session_mod.HarnessError, board_mod.BoardError, OSError) as e:
        # OSError includes serial.SerialException (port missing or busy).
        print("error: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
