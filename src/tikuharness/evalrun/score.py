"""Score a results log against the COCO ground truth: AP overall and per
object-count bin, latency per region and bin, and the report files.

Boxes are mapped back to the original image with each row's transform.  The
log keeps raw cycle counts; they are turned into microseconds here, minus the
profiler overhead the board reported, and samples flagged by the reference
timer cross-check or the interrupt counter are left out of the latency
statistics (but kept for accuracy), as the protocol says (section 8.2).
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import codec, timing, wire
from ..pb import harness_pb2 as pb
from ..records import latest, read_records
from .dataset import Sampled, Testcase, read_sample
from .geometry import coco_category_ids, detections_to_coco

STATS = ("AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L")
# The firmware's HS_DEPLOY_MAX_OUT (not reported by the board): detections
# kept by the timed deployed stage.
DEPLOY_MAX_OUT = 16
REGIONS = ("npu", "nms", "feat", "disc")


@dataclass
class Run:
    header: pb.RunHeader
    records: dict               # (row, image_id) -> ImageRecord, the latest of each
    tc: Testcase
    sample: list[Sampled]       # the images the run was meant to cover

    @property
    def done(self):
        return [s for s in self.sample if self._rec(s) is not None
                and self._rec(s).HasField("result")]

    @property
    def failed(self):
        return [s for s in self.sample if self._rec(s) is None
                or not self._rec(s).HasField("result")]

    def _rec(self, s: Sampled):
        return self.records.get((s.row.row, s.row.image_id))

    def rec(self, s: Sampled):
        return self._rec(s)


def load_run(results_path, tc: Testcase, sample_path=None) -> Run:
    header, recs = read_records(results_path)
    records = latest(recs)
    if sample_path:
        sample = read_sample(sample_path, tc)
    else:                                    # every image that has a record
        sample = [Sampled(tc.rows[r], 1.0) for r, _ in sorted(records)]
    return Run(header, records, tc, sample)


def protocol_version(run: Run) -> int:
    """Protocol of the firmware that wrote the log (0 in the header = 2)."""
    return run.header.protocol_version or 2


def deployed_detections(result: pb.Result, floor: float,
                        cap: int = DEPLOY_MAX_OUT) -> list:
    """The detections the deployed (timed) stage kept: the eval detections
    scoring above the deployed floor, at most cap.  Exact unless
    result.deploy_differs (protocol section 5.7)."""
    out = []
    for d in result.dets:                   # best score first
        if not d.score > floor or len(out) >= cap:
            break
        out.append(d)
    return out


def coco_detections(run: Run, cat_ids: list[int]) -> list[dict]:
    out = []
    for s in run.done:
        r = run.rec(s).result
        out += detections_to_coco(s.row.image_id, list(r.dets), s.row.tf, cat_ids)
    return out


def _coco(tc: Testcase):
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(tc.annotation_file))


def evaluate(gt, dets: list[dict], image_ids: list[int]) -> dict | None:
    """COCOeval stats over image_ids, or None if they have no ground truth."""
    from pycocotools.cocoeval import COCOeval
    ids = set(image_ids)
    if not any(a for i in ids for a in gt.imgToAnns.get(i, [])
               if not a["iscrowd"]):
        return None
    mine = [d for d in dets if d["image_id"] in ids]
    if not mine:
        return {k: 0.0 for k in STATS}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(mine)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = sorted(ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    # COCOeval reports -1 for a size class with no ground truth: undefined
    return {k: (float(v) if v >= 0 else None)
            for k, v in zip(STATS, ev.stats[:6])}


def accuracy_table(run: Run, gt, dets: list[dict]) -> list[dict]:
    """One row per scope: 'all' (the sample as taken) and each count bin."""
    rows = []
    scopes = [("all", run.done)] + [
        (b, [s for s in run.done if s.row.bin == b]) for b in run.tc.bins]
    n_det = {}
    for d in dets:
        n_det[d["image_id"]] = n_det.get(d["image_id"], 0) + 1
    for label, sel in scopes:
        ids = [s.row.image_id for s in sel]
        row = {"scope": label, "images": len(ids),
               "failed": len([s for s in run.failed
                              if label == "all" or s.row.bin == label]),
               "dets_per_image": (sum(n_det.get(i, 0) for i in ids) / len(ids))
               if ids else 0.0}
        stats = evaluate(gt, dets, ids) if ids else None
        row.update(stats or {k: None for k in STATS})
        rows.append(row)
    return rows


def timing_samples(run: Run) -> dict:
    """(row, image_id) -> TimingSample for every image with a result."""
    h = run.header.hello
    irq_counted = bool(h.build_flags & wire.BUILD_FLAG_IRQ_COUNTED)
    out = {}
    for s in run.done:
        t = codec.timing_from_pb(run.rec(s).result.timing)
        out[(s.row.row, s.row.image_id)] = timing.reduce(
            t, h.prof_overhead, irq_counted)
    return out


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    a = np.asarray(vals)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def latency_table(run: Run, samples: dict) -> list[dict]:
    """Per bin and region: µs statistics over the unflagged images that
    measured the region.  Also counts the flagged and unmeasured images."""
    rows = []
    scopes = [("all", run.done)] + [
        (b, [s for s in run.done if s.row.bin == b]) for b in run.tc.bins]
    for label, sel in scopes:
        flagged = sum(samples[(s.row.row, s.row.image_id)].flagged for s in sel)
        for region in REGIONS:
            vals = []
            for s in sel:
                ts = samples[(s.row.row, s.row.image_id)]
                v = ts.us.get(region)
                if v is not None and not ts.flagged:
                    vals.append(v)
            st = _stats(vals)
            if st["n"] == 0 and region != "npu" and region != "nms":
                continue                    # region not used in this build
            rows.append({"scope": label, "region": region, "flagged": flagged,
                         **st})
    return rows


# --- files ---------------------------------------------------------------

def write_timing_csv(path, run: Run, samples: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "image_id", "bin", "npu_us", "nms_us",
                    "feat_us", "disc_us", "xcheck_failed", "irq_npu",
                    "irq_flagged", "flagged", "retries", "deploy_differs"])
        for s in run.done:
            ts = samples[(s.row.row, s.row.image_id)]
            f_ = lambda v: "" if v is None else "%.1f" % v
            w.writerow([s.row.row, s.row.image_id, s.row.bin,
                        f_(ts.us.get("npu")), f_(ts.us.get("nms")),
                        f_(ts.us.get("feat")), f_(ts.us.get("disc")),
                        int(ts.xcheck_failed),
                        "" if ts.irq_unknown else ts.irq_npu,
                        int(ts.irq_flagged), int(ts.flagged),
                        run.rec(s).retries,
                        int(run.rec(s).result.deploy_differs)])


def write_failed_csv(path, run: Run) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "image_id", "bin", "failure"])
        for s in run.failed:
            r = run.rec(s)
            w.writerow([s.row.row, s.row.image_id, s.row.bin,
                        r.failure if r else "not run"])


def _fmt(v, nd=3):
    return "–" if v is None else ("%.*f" % (nd, v))


def write_report(path, run: Run, acc: list[dict], lat: list[dict],
                 samples: dict, title: str) -> None:
    h, c = run.header.hello, run.header.config
    n_flag = sum(ts.flagged for ts in samples.values())
    version = protocol_version(run)
    n_differs = sum(run.rec(s).result.deploy_differs for s in run.done)
    lines = [
        "# %s" % title, "",
        "Run `%s`, started %s." % (run.header.run_id, run.header.started_utc), "",
        "- testcase `%s` (%dx%d, mode %s), %d images in the sample, %d with a "
        "result, %d failed" % (
            run.tc.name, run.tc.size, run.tc.size, run.tc.meta.get("mode"),
            len(run.sample), len(run.done), len(run.failed)),
        "- board: model CRC `0x%08X`, CPU %.1f MHz (as reported), "
        "profiler overhead %d cycles, interrupts %s" % (
            h.model_crc, h.cpu_hz / 1e6, h.prof_overhead,
            "counted" if h.build_flags & wire.BUILD_FLAG_IRQ_COUNTED
            else "not counted"),
        "- config: score floor %.4g (deployed %.4g), NMS IoU %.2f, max_det %d, "
        "profiling %s" % (c.score_floor_eval, c.score_floor_deploy, c.nms_iou,
                          c.max_det, "on" if c.profile else "off"),
        "- retries used: %d; samples flagged by the timer cross-check or the "
        "interrupt counter: %d (left out of the latency tables)" % (
            sum(r.retries for r in run.records.values()), n_flag),
        "- protocol %d%s" % (version, "" if version < 3 else
            "; images whose deployed detections differ from the start of the "
            "eval list (`DEPLOY_DIFFERS`): %d" % n_differs), "",
        "## Accuracy", "",
        "| scope | images | failed | dets/image | AP | AP50 | AP75 | AP_S | AP_M | AP_L |",
        "|---|---|---|---|---|---|---|---|---|---|"]
    for r in acc:
        lines.append("| %s | %d | %d | %.1f | %s |" % (
            r["scope"], r["images"], r["failed"], r["dets_per_image"],
            " | ".join(_fmt(r[k]) for k in STATS)))
    lines += ["", "Boxes are mapped back to the original images and scored with "
              "COCOeval. `all` is the sample as taken: a stratified sample "
              "over-represents the crowded bins, so its overall AP is not the "
              "dataset's. Per-bin rows are valid on their own (bin sizes in "
              "the full set: %s); bin 0 has no ground truth, so only its "
              "detections per image (false positives) are shown." % ", ".join(
                  "%s: %d" % (b, len(rows)) for b, rows in run.tc.by_bin().items()),
              "", "## Latency (µs, profiler overhead subtracted)", "",
              "| scope | region | n | mean | median | p95 | max | flagged |",
              "|---|---|---|---|---|---|---|---|"]
    for r in lat:
        lines.append("| %s | %s | %d | %s | %s | %s | %s | %d |" % (
            r["scope"], r["region"], r["n"], _fmt(r["mean"], 0),
            _fmt(r["median"], 0), _fmt(r["p95"], 0), _fmt(r["max"], 0),
            r["flagged"]))
    if version >= 3:
        note = ("Regions: `npu` includes the cache work and the wait for the "
                "NPU; `nms` is the deployed post-processing stage, decode plus "
                "NMS at the deployed floor (%.4g), keeping at most %d boxes, as "
                "the live app does. The eval-floor detections scored above "
                "come from a second, untimed stage, so this one run gives both "
                "tables." % (c.score_floor_deploy, DEPLOY_MAX_OUT))
    else:
        note = ("Regions: `npu` includes the cache work and the wait for the "
                "NPU; `nms` is decode plus NMS at the score floor above "
                "(protocol 2 firmware), so it grows with the number of "
                "candidates and a floor of 0.001 inflates it against a "
                "deployed floor.")
    lines += ["", note, ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def score_tables(results_path, tc: Testcase, sample_path=None, gt=None) -> dict:
    """Score a results log in memory: the accuracy and latency tables, plus
    the run, its timing samples and the COCO detections.  Writes nothing."""
    run = load_run(results_path, tc, sample_path)
    gt = gt or _coco(tc)
    cat_ids = coco_category_ids(list(gt.cats.values()))
    dets = coco_detections(run, cat_ids)
    samples = timing_samples(run)
    return {"accuracy": accuracy_table(run, gt, dets),
            "latency": latency_table(run, samples), "run": run,
            "samples": samples, "detections": dets}


def score_run(results_path, tc: Testcase, out_dir, sample_path=None,
              title: str | None = None) -> dict:
    """Score a results log and write report.md, timing.csv, failed_samples.csv
    and detections.json into out_dir.  Returns the tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = score_tables(results_path, tc, sample_path)
    run, acc, lat, samples = r["run"], r["accuracy"], r["latency"], r["samples"]
    write_timing_csv(out_dir / "timing.csv", run, samples)
    write_failed_csv(out_dir / "failed_samples.csv", run)
    (out_dir / "detections.json").write_text(json.dumps(r["detections"]))
    write_report(out_dir / "report.md", run, acc, lat, samples,
                 title or "%s: %s" % (tc.name, run.header.run_id))
    return r


# --- one CSV for several runs ----------------------------------------------

SUMMARY_COLUMNS = (
    ["run", "scope", "images", "failed", "dets_per_image"] + list(STATS) +
    ["npu_n", "npu_mean_us", "npu_median_us", "npu_p95_us", "npu_max_us",
     "nms_n", "nms_mean_us", "nms_median_us", "nms_p95_us", "nms_max_us",
     "flagged", "deploy_differs"])


def summary_rows(label: str, r: dict) -> list[dict]:
    """One row per scope (the whole sample, then each count bin) for a run,
    accuracy and latency side by side.  Undefined values are None."""
    run = r["run"]
    lat = {(x["scope"], x["region"]): x for x in r["latency"]}
    rows = []
    for a in r["accuracy"]:
        scope = a["scope"]
        sel = run.done if scope == "all" else [s for s in run.done
                                                if s.row.bin == scope]
        row = {"run": label, "scope": scope, "images": a["images"],
               "failed": a["failed"], "dets_per_image": a["dets_per_image"]}
        row.update({k: a[k] for k in STATS})
        for region in ("npu", "nms"):
            x = lat.get((scope, region), {})
            row["%s_n" % region] = x.get("n")
            for stat in ("mean", "median", "p95", "max"):
                row["%s_%s_us" % (region, stat)] = x.get(stat)
        row["flagged"] = lat.get((scope, "npu"), {}).get("flagged")
        row["deploy_differs"] = sum(
            run.rec(s).result.deploy_differs for s in sel)
        rows.append(row)
    return rows


def write_summary_csv(path, labelled_results: list[tuple[str, dict]]) -> None:
    """All runs in one CSV, run by run: for a spreadsheet to aggregate."""
    def cell(v):
        if v is None:
            return ""
        return repr(round(v, 6)) if isinstance(v, float) else v

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_COLUMNS)
        for label, r in labelled_results:
            for row in summary_rows(label, r):
                w.writerow([cell(row.get(c)) for c in SUMMARY_COLUMNS])
