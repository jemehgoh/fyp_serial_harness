"""Tables and summary for a saved bench run (edge_bench_plan.md, step 7 item 4).

Everything is rebuilt from `run.json`, `edges.csv` and `console.log` in the run
directory, so `write(run_dir)` gives the same files with no hardware attached
(`tikuharness bench-report RUN_DIR`).  Outputs: `cycles.csv`, `rounds.csv`,
`summary.json`.  There is no generation time in them, so a re-run is
byte-identical.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np

from . import analysis
from .console import parse_line
from .edges import EDGE_DTYPE, Gap

STAGES = ("capture", "prep", "npu", "post")
FW_STAGE = {"prep": "prep_ms", "npu": "npu_ms", "post": "post_ms"}
OUTLIER_MS = 0.1
ROUND_DIGITS = 6


class ReportError(RuntimeError):
    pass


# -- loading ------------------------------------------------------------

def load_record(run_dir: Path, run: dict):
    """The saved recording as a RecordResult."""
    from .ad2 import RecordResult
    rec = run.get("record")
    if not rec:
        raise ReportError("run.json has no recording (the run never started "
                          "the AD2)")
    rows = []
    with open(run_dir / "edges.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["idx"]), int(r["ch"]), int(r["level"]),
                         int(r["flags"])))
    e = np.zeros(len(rows), EDGE_DTYPE)
    for i, x in enumerate(rows):
        e[i] = x
    return RecordResult(
        e, float(run["rate_hz"]), int(rec["samples"]), int(rec["lost"]),
        int(rec["corrupt"]), [Gap(g["idx"], g["count"]) for g in rec["gaps"]],
        [tuple(x) for x in rec["corrupt_events"]], {})


def load_console(path: Path):
    """Replay console.log the way BenchConsole kept it.

    -> (boots, csi_lines): boots is a list (one per firmware boot that ran a
    round, in order, the last one always present) of {round: {"cycles": [...],
    "end": line or None}}; a line is NS(kind, round, fields)."""
    boots: List[Dict[int, dict]] = []
    cur: Dict[int, dict] = {}
    last = 0
    csi = []

    def new_boot():
        nonlocal cur, last
        if cur:
            boots.append(cur)
            cur = {}
        last = 0

    with open(path, encoding="utf-8") as f:
        for raw in f:
            parts = raw.rstrip("\n").split(" ", 2)
            text = parts[2] if len(parts) == 3 else ""
            if text.startswith("edge: csi_err"):
                csi.append(text)
            kind, rnd, fields = parse_line(text)
            ln = SimpleNamespace(kind=kind, round=rnd, fields=fields)
            if kind == "ready":
                new_boot()
            elif rnd is not None:
                if rnd < last:
                    new_boot()
                last = rnd
                r = cur.setdefault(rnd, {"cycles": [], "end": None})
                if kind in ("done", "failed"):
                    r["end"] = ln
            elif kind == "cycle" and last in cur:
                cur[last]["cycles"].append(ln)
    boots.append(cur)
    return boots, csi


# -- statistics -----------------------------------------------------------

def _r(x):
    return None if x is None else round(float(x), ROUND_DIGITS)


def stats(xs) -> dict:
    a = np.asarray(list(xs), float)
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mean": _r(a.mean()), "median": _r(np.median(a)),
            "p95": _r(np.percentile(a, 95)), "p99": _r(np.percentile(a, 99)),
            "min": _r(a.min()), "max": _r(a.max()),
            "stdev": _r(a.std(ddof=1)) if len(a) > 1 else 0.0}


def _nan_none(x):
    return None if x is None or (isinstance(x, float) and x != x) else x


# -- analysis of a run ----------------------------------------------------

def analyse(run_dir: Path):
    """-> (run, rows) with one row per attempt: the attempt dict plus
    `round_obj`, `verdict`, `fw` (cycle lines), `end` (done/failed line)."""
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text())
    rec = load_record(run_dir, run)
    boots, csi = load_console(run_dir / "console.log")
    ch = run["channels"]
    runs = run["manifest"]["bench"]["runs"]
    atts = run["attempts"]
    rounds = analysis.split_rounds(rec, [a["trig_idx"] for a in atts],
                                   ch["p1"], ch["p2"])
    rows = []
    for a, rnd in zip(atts, rounds):
        end = fw = None
        fw = []
        boot = boots[a["boot"]] if a["boot"] < len(boots) else {}
        if a["end_kind"] in ("done", "failed") and a["fw_round"] in boot:
            r = boot[a["fw_round"]]
            end, fw = r["end"], r["cycles"]
        elif a["end_kind"] in ("fatal", "ready"):
            end = SimpleNamespace(kind=a["end_kind"], fields={})
        verdict = analysis.judge_round(rnd, end, fw, runs)
        rows.append(dict(a=a, rnd=rnd, verdict=verdict, fw=fw, end=end))
    return run, rec, rows, csi


def _cycle_rows(rec, rows):
    """Per-cycle records for every attempt that has cycles."""
    out = []
    for r in rows:
        a, rnd, v = r["a"], r["rnd"], r["verdict"]
        pairs, _ = analysis.match_firmware(rnd.cycles, r["fw"])
        fwmap = {id(c): f for c, f in pairs}
        for i, c in enumerate(rnd.cycles):
            ad = c.stages_ms(rec.rate_hz) if c.valid else [None] * 4
            f = fwmap.get(id(c))
            fw = f.fields if f is not None else {}
            row = {"attempt": a["n"], "boot": a["boot"],
                   "fw_round": a["fw_round"], "cycle": i, "first": int(i == 0),
                   "round_valid": int(v.valid), "valid": int(c.valid),
                   "reason": c.reason,
                   "ad2_capture_ms": ad[0], "ad2_prep_ms": ad[1],
                   "ad2_npu_ms": ad[2], "ad2_post_ms": ad[3],
                   "ad2_e2e_ms": c.e2e_ms(rec.rate_hz) if c.valid else None}
            for k in ("cap_ms", "prep_ms", "npu_ms", "post_ms", "total_ms",
                      "dets", "top_cls", "top_pct"):
                row["fw_" + k] = fw.get(k)
            for s, k in FW_STAGE.items():
                x, y = row["ad2_%s_ms" % s], fw.get(k)
                row["d_" + s] = None if x is None or y is None else x - y
            out.append(row)
    return out


CYCLE_COLS = ["attempt", "boot", "fw_round", "cycle", "first", "round_valid",
              "valid", "reason", "ad2_capture_ms", "ad2_prep_ms", "ad2_npu_ms",
              "ad2_post_ms", "ad2_e2e_ms", "fw_cap_ms", "fw_prep_ms",
              "fw_npu_ms", "fw_post_ms", "fw_total_ms", "fw_dets", "fw_top_cls",
              "fw_top_pct", "d_prep", "d_npu", "d_post"]


def _fmt(x):
    if x is None:
        return ""
    return ("%.6f" % x) if isinstance(x, float) else x


def _write_csv(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])


ROUND_COLS = ["attempt", "round", "boot", "fw_round", "end_kind", "action",
              "valid", "reasons", "p1_count", "log_cycles", "skipped", "stray",
              "ignored_trig", "npu_runs", "trig_to_p1_ms", "clean"]


def _round_rows(rows):
    out = []
    for r in rows:
        a, rnd, v, end = r["a"], r["rnd"], r["verdict"], r["end"]
        f = end.fields if end is not None and end.kind == "done" else {}
        out.append({"attempt": a["n"], "round": a["round"], "boot": a["boot"],
                    "fw_round": a["fw_round"], "end_kind": a["end_kind"],
                    "action": a["action"], "valid": int(v.valid),
                    "reasons": " | ".join(str(x) for x in v.reasons),
                    "p1_count": len(rnd.cycles), "log_cycles": f.get("cycles"),
                    "skipped": f.get("skipped"), "stray": f.get("stray"),
                    "ignored_trig": f.get("ignored_trig"),
                    "npu_runs": f.get("npu_runs"),
                    "trig_to_p1_ms": rnd.delay_ms, "clean": int(rnd.clean)})
    return out


def summarize(run, rec, rows, cycles, csi) -> dict:
    used = [r for r in rows if r["a"]["action"] == "accepted" and r["verdict"].valid]
    used_n = {r["a"]["n"] for r in used}
    cyc = [c for c in cycles if c["attempt"] in used_n and c["valid"]]
    key = {"capture": "ad2_capture_ms", "prep": "ad2_prep_ms",
           "npu": "ad2_npu_ms", "post": "ad2_post_ms", "e2e": "ad2_e2e_ms"}

    def block(cs):
        return {s: stats(c[k] for c in cs) for s, k in key.items()}

    overall = block(cyc)
    e2e_mean = overall["e2e"].get("mean")
    share = {s: (_r(overall[s]["mean"] / e2e_mean) if e2e_mean else None)
             for s in STAGES}
    per_round = [{"attempt": r["a"]["n"], "boot": r["a"]["boot"],
                  "fw_round": r["a"]["fw_round"],
                  "stages": block([c for c in cyc if c["attempt"] == r["a"]["n"]])}
                 for r in used]

    # firmware cross-check: AD2 minus firmware (a warning, never a validity gate)
    cross = {}
    for s, k in FW_STAGE.items():
        d = [c["d_" + s] for c in cyc if c["d_" + s] is not None]
        ad = sum(c["ad2_%s_ms" % s] for c in cyc if c["d_" + s] is not None)
        fw = sum(c["fw_" + k] for c in cyc if c["d_" + s] is not None)
        out = 0
        for n in used_n:
            ds = [c["d_" + s] for c in cyc if c["attempt"] == n
                  and c["d_" + s] is not None]
            if ds:
                med = float(np.median(ds))
                out += sum(abs(x - med) > OUTLIER_MS for x in ds)
        cross[s] = {"diff_ms": stats(d), "ratio_ad2_over_fw": _r(ad / fw) if fw else None,
                    "outliers": out}

    # NPU, first vs last valid round
    runcount = None
    if used:
        def npu(r):
            xs = [c["ad2_npu_ms"] for c in cyc if c["attempt"] == r["a"]["n"]]
            return _r(np.mean(xs)) if xs else None
        first, last = used[0], used[-1]

        def runs_of(r):
            return r["end"].fields.get("npu_runs") if r["end"] is not None else None
        mixed = len({r["a"]["boot"] for r in used}) > 1
        runcount = {"first": {"attempt": first["a"]["n"], "npu_ms": npu(first),
                              "npu_runs": runs_of(first)},
                    "last": {"attempt": last["a"]["n"], "npu_ms": npu(last),
                             "npu_runs": runs_of(last)},
                    "mixed_boots": mixed}
        if npu(first) is not None and npu(last) is not None:
            runcount["diff_ms"] = _r(npu(last) - npu(first))

    action = lambda x: sum(1 for r in rows if r["a"]["action"] == x)
    delays = [r["rnd"].delay_ms for r in used if r["rnd"].delay_ms is not None]
    valid_rounds = len(used)
    status = run.get("status")
    return {
        "result": "PASS" if valid_rounds == run["rounds_wanted"]
        and status == "complete" else "FAIL",
        "status": status,
        "rounds_wanted": run["rounds_wanted"], "valid_rounds": valid_rounds,
        "rate_hz": run["rate_hz"],
        "stages_ms": overall,
        "stages_ms_without_first_cycle": block([c for c in cyc if not c["first"]]),
        "first_cycle_ms": block([c for c in cyc if c["first"]]),
        "share_of_e2e": share,
        "per_round": per_round,
        "trigger_to_first_cycle_ms": stats(delays),
        "run_count": runcount,
        "crosscheck": cross,
        "counts": {"attempts": len(rows), "accepted": action("accepted"),
                   "loss_retries": action("retry-loss"),
                   "reloads": action("reload-retry"), "aborted": action("abort"),
                   "invalid_attempts": [
                       {"attempt": r["a"]["n"],
                        "reasons": [str(x) for x in r["verdict"].reasons]}
                       for r in rows if not r["verdict"].valid],
                   "lost_samples": rec.lost, "corrupt_samples": rec.corrupt},
        "csi_err_lines": csi,
        "manifest": run["manifest"],
    }


def write(run_dir) -> dict:
    """Write cycles.csv, rounds.csv and summary.json; returns the summary."""
    run_dir = Path(run_dir)
    run, rec, rows, csi = analyse(run_dir)
    cycles = _cycle_rows(rec, rows)
    _write_csv(run_dir / "cycles.csv", CYCLE_COLS, cycles)
    _write_csv(run_dir / "rounds.csv", ROUND_COLS, _round_rows(rows))
    summary = summarize(run, rec, rows, cycles, csi)
    with open(run_dir / "summary.json", "w", newline="\n") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    return summary


def format_table(s: dict) -> str:
    lines = ["%s: %d/%d valid rounds (%s)" % (s["result"], s["valid_rounds"],
                                              s["rounds_wanted"], s["status"])]
    st = s["stages_ms"]
    lines.append("%-8s %9s %9s %9s %7s" % ("stage", "mean ms", "p95", "max", "share"))
    for k in STAGES + ("e2e",):
        b = st[k]
        if not b.get("n"):
            lines.append("%-8s no data" % k)
            continue
        sh = s["share_of_e2e"].get(k)
        lines.append("%-8s %9.3f %9.3f %9.3f %7s" % (
            k, b["mean"], b["p95"], b["max"],
            "" if sh is None else "%.1f%%" % (100 * sh)))
    for k, c in s["crosscheck"].items():
        if c["diff_ms"].get("n"):
            lines.append("AD2-fw %-5s mean %+.3f ms, ratio %s, outliers %d" % (
                k, c["diff_ms"]["mean"], c["ratio_ad2_over_fw"], c["outliers"]))
    rc = s["run_count"]
    if rc and rc.get("diff_ms") is not None:
        lines.append("NPU first vs last round: %.3f -> %.3f ms%s" % (
            rc["first"]["npu_ms"], rc["last"]["npu_ms"],
            " (mixed boots)" if rc["mixed_boots"] else ""))
    c = s["counts"]
    lines.append("attempts %d, loss retries %d, reloads %d, lost/corrupt %d/%d"
                 % (c["attempts"], c["loss_retries"], c["reloads"],
                    c["lost_samples"], c["corrupt_samples"]))
    return "\n".join(lines)
