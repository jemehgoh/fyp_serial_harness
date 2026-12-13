"""Run a sample of a testcase through the board, one image at a time, into a
results log (records.RecordLog).  Resumable: images with a result are
skipped, failed ones are tried again.
"""
from __future__ import annotations

import datetime as _dt
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .. import codec, session, wire
from ..pb import harness_pb2 as pb
from ..records import RecordLog
from .dataset import Sampled, Testcase


@dataclass
class RunSummary:
    done: int = 0           # images that got a result in this call
    skipped: int = 0        # already in the log
    failed: int = 0         # no result after the retries
    retries: int = 0
    seconds: float = 0.0


def run_header(hello: wire.Hello, cfg: wire.Config, run_id: str) -> pb.RunHeader:
    return pb.RunHeader(
        hello=codec.hello_to_pb(hello), config=codec.config_to_pb(cfg),
        run_id=run_id, protocol_version=wire.PROTO_VERSION,
        started_utc=_dt.datetime.now(_dt.timezone.utc).isoformat())


def image_record(s: Sampled, out: session.ImageOutcome) -> pb.ImageRecord:
    tf = s.row.tf
    rec = pb.ImageRecord(row=s.row.row, image_id=s.row.image_id,
                         retries=out.retries, scale=tf.scale_x,
                         pad_x=tf.pad_x, pad_y=tf.pad_y)
    if out.result is not None:
        rec.result.CopyFrom(codec.result_to_pb(out.result))
    else:
        rec.failure = out.failure or "no result"
    return rec


def run_sample(sess: session.Session, tc: Testcase, sample: list[Sampled],
               log: RecordLog,
               progress: Optional[Callable[[int, int, RunSummary], None]] = None,
               every: int = 10) -> RunSummary:
    """Send every sampled image not yet done and append its record.

    The log is flushed per image, so an interrupt (or a crash) loses at most
    the image in flight."""
    sm = RunSummary()
    t0 = time.monotonic()
    for i, s in enumerate(sample):
        r = s.row
        if log.is_done(r.row, r.image_id):
            sm.skipped += 1
            continue
        out = sess.run_image_recovering(r.image_id, tc.wire_tensor(r.row))
        log.append(image_record(s, out))
        sm.retries += out.retries
        if out.result is None:
            sm.failed += 1
        else:
            sm.done += 1
        sm.seconds = time.monotonic() - t0
        if progress and (i + 1) % every == 0:
            progress(i + 1, len(sample), sm)
    sm.seconds = time.monotonic() - t0
    return sm
