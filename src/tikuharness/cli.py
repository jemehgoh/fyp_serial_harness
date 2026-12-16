"""Command line: tikuharness {build,build-bench,ad2-check,bench,bench-report,load,load-model,reset,hello,image,check-data,sample,run,score,summary-csv}.

The full evaluation run (testcases, COCO, reports) belongs to the caller
(Script 2); these commands cover bring-up and checking a board by hand.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from . import board as board_mod
from . import session as session_mod
from . import tensor as tensor_mod
from . import timing as timing_mod
from . import wire
from .config import HostConfig
from .evalrun.dataset import DatasetError
from .records import RecordLogError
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


def _print_layout(m: dict) -> None:
    mem = m["memory"]
    print("NPU layout %s: working RAM %d B in %s, external RAM %d B%s" % (
        " ".join(board_mod.make_var_args(m["make_vars"])), mem["exec_ram_xip"],
        "PSRAM" if mem["exec_in_psram"] else "SRAM", mem["ext_ram_bytes"],
        (" in the %d B PSRAM ext part" % mem["ext_part_bytes"])
        if mem["ext_in_psram"] else ""))


def cmd_build(cfg, args) -> int:
    b = board_mod.Board(cfg)
    m = b.build(args.c_info, args.model_blob, out_dir=args.out,
                max_det=args.max_det, extra_cflags=args.extra_cflags or "",
                make_vars=board_mod.parse_make_vars(args.make_var))
    _print_layout(m)
    print("built %s\nmanifest %s" % (m["image"],
          Path(m["image"]).with_name(board_mod.MANIFEST_NAME)))
    return 0


def cmd_build_bench(cfg, args) -> int:
    b = board_mod.Board(cfg)
    m = b.build_bench(args.c_info, args.model_blob, runs=args.runs,
                      period_ms=args.period_ms, keep_stream=args.keep_stream,
                      out_dir=args.out, extra_cflags=args.extra_cflags or "",
                      make_vars=board_mod.parse_make_vars(args.make_var))
    _print_layout(m)
    print("built %s\nmanifest %s" % (m["image"],
          Path(m["image"]).with_name(board_mod.BENCH_MANIFEST_NAME)))
    return 0


def cmd_ad2_check(cfg, args) -> int:
    from .bench.check import run_check
    rates = [float(x) for x in args.rates.split(",")] if args.rates \
        else [float(cfg.ad2_rate_hz)]
    manifest = board = None
    if args.manifest:
        manifest = board_mod.read_manifest(args.manifest)
        board_mod.require_bench_manifest(manifest)
        board = board_mod.Board(cfg)
    log_path = args.log or (Path(cfg.build_dir) /
                            time.strftime("ad2check_%Y%m%d_%H%M%S") / "console.log")
    return run_check(cfg, rates, args.rounds, args.timeout,
                     args.port or cfg.port, log_path=log_path,
                     manifest=manifest, board=board)


def cmd_bench(cfg, args) -> int:
    from .bench import report as report_mod
    from .bench.pipeline import run_bench
    manifest = board_mod.read_manifest(args.manifest)
    board_mod.require_bench_manifest(manifest)
    if args.rounds < 1:
        raise board_mod.BoardError("--rounds must be at least 1")
    rate = float(args.rate) if args.rate else float(cfg.ad2_rate_hz)
    out_dir = args.out or (Path(cfg.build_dir) / time.strftime(
        "benchrun_%d_%%Y%%m%%d_%%H%%M%%S" % manifest["in_width"]))
    summary = {}

    def report(d):
        summary.update(report_mod.write(d))
        print(report_mod.format_table(summary))

    res = run_bench(cfg, manifest, board_mod.Board(cfg), args.rounds, rate,
                    out_dir, port=args.port or cfg.port,
                    load_model=args.load_model, load=not args.no_load,
                    retry=not args.no_retry, report=report)
    print("run directory: %s" % res.out_dir)
    return 0 if summary.get("result") == "PASS" else 1


def cmd_bench_report(cfg, args) -> int:
    from .bench import report as report_mod
    s = report_mod.write(args.run_dir)
    print(report_mod.format_table(s))
    return 0 if s["result"] == "PASS" else 1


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


def _testcase(args):
    from .evalrun.dataset import Testcase
    root = args.root or os.environ.get("TIKU_EVAL_ROOT")
    if not root:
        raise SystemExit("give --root (the folder with annot/ and testcases/) "
                         "or set TIKU_EVAL_ROOT")
    return Testcase(root, args.testcase)


def cmd_check_data(cfg, args) -> int:
    from .evalrun import selfcheck
    tc = _testcase(args)
    print("%s: %d rows, input %dx%d, mode %s" % (
        tc.name, len(tc.rows), tc.size, tc.size, tc.meta.get("mode")))
    for label, rows in tc.by_bin().items():
        print("  bin %-5s %5d images" % (label, len(rows)))
    problems = selfcheck.padding_check(tc)
    print("padding check: %d problems" % len(problems))
    for p in problems[:10]:
        print("  " + p)
    ap = selfcheck.gt_roundtrip_ap(tc)
    print("ground-truth round trip: AP %.4f over %d images, %d boxes" %
          (ap["AP"], ap["n_images"], ap["n_dets"]))
    ok = not problems and ap["AP"] > 0.999
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_sample(cfg, args) -> int:
    from .evalrun.dataset import write_sample
    tc = _testcase(args)
    sample = tc.stratified_sample(args.per_bin, args.seed)
    write_sample(args.out, sample)
    counts = {}
    for s in sample:
        counts[s.row.bin] = counts.get(s.row.bin, 0) + 1
    print("%d images -> %s (seed %d); per bin: %s; about %.1f min at 1.3 s each" %
          (len(sample), args.out, args.seed, counts, len(sample) * 1.3 / 60))
    return 0


def cmd_run(cfg, args) -> int:
    from .evalrun.dataset import read_sample
    from .evalrun.runner import run_header, run_sample
    from .records import RecordLog
    tc = _testcase(args)
    sample = read_sample(args.sample, tc)
    m = board_mod.read_manifest(args.manifest)
    b = board_mod.Board(cfg)
    b.use_manifest(m)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sess = _session(cfg, args, b)
    try:
        hello = sess.connect(session_mod.Expect.from_manifest(m))
        tc.check_against_hello(hello)
        if args.max_det > hello.max_det:
            raise session_mod.HarnessError(
                "--max-det %d is above the build's %d: rebuild with --max-det"
                % (args.max_det, hello.max_det))
        c = wire.Config.make(args.floor, args.deploy_floor, args.iou,
                             args.max_det, profile=not args.no_profile,
                             rx_timeout_ms=args.rx_timeout)
        sess.configure(c)
        run_id = args.run_id or "%s-floor%g" % (tc.name, args.floor)
        log = RecordLog(out / "results.pb").open(run_header(hello, c, run_id))
        todo = sum(1 for s in sample if not log.is_done(s.row.row, s.row.image_id))
        print("%d images in the sample, %d to run (about %.1f min)" %
              (len(sample), todo, todo * 1.3 / 60))

        def progress(i, n, sm):
            left = (n - i) * sm.seconds / max(sm.done + sm.failed, 1)
            print("  %d/%d  %d failed  %.0f s left" % (i, n, sm.failed, left),
                  flush=True)

        try:
            sm = run_sample(sess, tc, sample, log, progress)
        finally:
            log.close()
    finally:
        sess.t.close()
    print("ran %d, skipped %d (already done), failed %d, retries %d, %.0f s" %
          (sm.done, sm.skipped, sm.failed, sm.retries, sm.seconds))
    if not args.no_score:
        _score(tc, out / "results.pb", args.sample, out)
    return 0 if sm.failed == 0 else 1


def _score(tc, results, sample, out):
    from .evalrun.score import score_run
    r = score_run(results, tc, out, sample)
    print("scored %d of %d images; wrote %s" % (
        len(r["run"].done), len(r["run"].sample), Path(out) / "report.md"))
    for row in r["accuracy"]:
        print("  %-5s %4d images  AP %s  AP50 %s" % (
            row["scope"], row["images"],
            "-" if row["AP"] is None else "%.4f" % row["AP"],
            "-" if row["AP50"] is None else "%.4f" % row["AP50"]))


def cmd_score(cfg, args) -> int:
    tc = _testcase(args)
    out = args.out or args.results.parent
    _score(tc, args.results, args.sample, out)
    return 0


def cmd_summary_csv(cfg, args) -> int:
    from .evalrun import score
    tc = _testcase(args)
    gt = score._coco(tc)
    results = []
    for path in args.results:
        label = path.parent.name if args.label_from_folder else path.stem
        results.append((label, score.score_tables(path, tc, args.sample, gt)))
    score.write_summary_csv(args.out, results)
    print("wrote %s: %d runs x %d scopes" % (
        args.out, len(results), len(results[0][1]["accuracy"]) if results else 0))
    return 0


def _add_make_var(p) -> None:
    p.add_argument("--make-var", action="append", metavar="NAME=VALUE",
                   help="a make variable for the build, e.g. "
                   "TIKU_HSPI_NPU_EXT_BYTES=1048576 (repeatable).  The NPU "
                   "layout (TIKU_NPU_EXEC_PSRAM, TIKU_NPU_EXT_PSRAM) is chosen "
                   "from the model; a value given here wins.  TIKU_* settings "
                   "in the environment are not passed to make")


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
    _add_make_var(p)
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("build-bench", help="build the pipeline bench firmware "
                       "(edge_bench_plan.md) for a model")
    p.add_argument("--c-info", type=Path, required=True,
                   help="network_c_info.json from stedgeai's st_ai_output")
    p.add_argument("--model-blob", type=Path, required=True,
                   help="the relocatable model (network_rel.bin)")
    p.add_argument("--runs", type=int, default=board_mod.DEFAULT_BENCH_RUNS,
                   help="cycles per round (default %(default)s)")
    p.add_argument("--period-ms", type=int,
                   default=board_mod.DEFAULT_BENCH_PERIOD_MS,
                   help="period between cycle starts (default %(default)s)")
    p.add_argument("--keep-stream", action="store_true",
                   help="leave the sensor streaming between rounds")
    p.add_argument("--out", type=Path)
    p.add_argument("--extra-cflags")
    _add_make_var(p)
    p.set_defaults(fn=cmd_build_bench)

    p = sub.add_parser("ad2-check", help="pulse TRIG, record P1/P2 on the AD2 and "
                       "compare with the serial log (bench image loaded, or "
                       "--manifest to load it)")
    p.add_argument("--manifest", type=Path,
                   help="bench manifest: load its image with the log already "
                   "open and check the ready line against it")
    p.add_argument("--log", type=Path, help="console log file (default "
                   "build/ad2check_<time>/console.log)")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--rates", help="comma list of sample rates in Hz, e.g. "
                   "100000,500000 (default: [bench] ad2_rate_hz)")
    p.add_argument("--timeout", type=float, default=60.0,
                   help="seconds to wait for each round (default %(default)s)")
    p.set_defaults(fn=cmd_ad2_check)

    p = sub.add_parser("bench", help="run the pipeline bench: load the bench "
                       "firmware, pulse TRIG, record the AD2, write the report")
    p.add_argument("--manifest", type=Path, required=True,
                   help="bench manifest from build-bench")
    p.add_argument("--rounds", type=int, default=5,
                   help="valid rounds wanted (default %(default)s)")
    p.add_argument("--rate", type=float, help="AD2 sample rate in Hz "
                   "(default: [bench] ad2_rate_hz)")
    p.add_argument("--out", type=Path, help="run directory (default "
                   "build/benchrun_<nn>_<time>)")
    p.add_argument("--load-model", action="store_true",
                   help="write the model to the NOR slot first (asks for "
                   "power-cycles)")
    p.add_argument("--no-load", action="store_true",
                   help="the bench image is already running: skip the first "
                   "load and the ready check")
    p.add_argument("--no-retry", action="store_true",
                   help="do not repeat a round lost to AD2 sample loss")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("bench-report", help="rebuild cycles.csv, rounds.csv "
                       "and summary.json of a saved bench run (no hardware)")
    p.add_argument("run_dir", type=Path)
    p.set_defaults(fn=cmd_bench_report)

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

    p = sub.add_parser("check-data", help="check a testcase folder against "
                       "its transforms and the ground truth (no board needed)")
    p.add_argument("--root", type=Path, help="folder with annot/ and testcases/ "
                   "(default: $TIKU_EVAL_ROOT)")
    p.add_argument("--testcase", required=True)
    p.set_defaults(fn=cmd_check_data)

    p = sub.add_parser("sample", help="write a stratified sample (rows per count bin)")
    p.add_argument("--root", type=Path)
    p.add_argument("--testcase", required=True)
    p.add_argument("--per-bin", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("run", help="run a sample on the board, then score it "
                       "(resumable: rerun the same command after an interrupt)")
    p.add_argument("--root", type=Path)
    p.add_argument("--testcase", required=True)
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True,
                   help="build manifest of the firmware on the board (also "
                        "used to reload it)")
    p.add_argument("--out", type=Path, required=True,
                   help="folder for results.pb and the report files")
    p.add_argument("--floor", type=float, default=0.001,
                   help="score floor of the returned detections (0.001 for AP; "
                        "the deployed floor for a latency pass)")
    p.add_argument("--deploy-floor", type=float, default=0.5)
    p.add_argument("--iou", type=float, default=0.65)
    p.add_argument("--max-det", type=int, default=100)
    p.add_argument("--rx-timeout", type=int, default=0, help="ms; 0 = 100 ms")
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--no-score", action="store_true")
    p.add_argument("--run-id")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("score", help="score a results.pb (no board needed)")
    p.add_argument("--root", type=Path)
    p.add_argument("--testcase", required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--sample", type=Path)
    p.add_argument("--out", type=Path, help="default: the folder of results.pb")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("summary-csv", help="score several results.pb into ONE "
                       "csv (one row per run and scope: accuracy and latency)")
    p.add_argument("--root", type=Path)
    p.add_argument("--testcase", required=True)
    p.add_argument("--sample", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label-from-folder", action="store_true",
                   help="name each run after the folder of its results.pb")
    p.add_argument("results", type=Path, nargs="+")
    p.set_defaults(fn=cmd_summary_csv)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    cfg = HostConfig.load(args.config)
    from .bench.ad2 import Ad2Error
    from .bench.console import ConsoleError
    from .bench.report import ReportError
    try:
        return args.fn(cfg, args)
    except (session_mod.HarnessError, board_mod.BoardError, RecordLogError,
            DatasetError, Ad2Error, ConsoleError, ReportError, OSError) as e:
        # OSError includes serial.SerialException (port missing or busy).
        print("error: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
