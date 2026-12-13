"""The results log (section 9.5): a RunHeader, then one ImageRecord per image.

Each record is a protobuf message preceded by its length as a varint, so the
file can be appended to and read back record by record.  A record cut short
by a crash is dropped (and truncated away) when the log is reopened.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO, Iterator

from .pb import harness_pb2 as pb


class RecordLogError(Exception):
    pass


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _read_varint(f: BinaryIO) -> int | None:
    """The next varint, or None at a clean end of file."""
    shift = n = 0
    first = True
    while True:
        b = f.read(1)
        if not b:
            if first:
                return None
            raise EOFError
        first = False
        n |= (b[0] & 0x7F) << shift
        if not b[0] & 0x80:
            return n
        shift += 7
        if shift > 63:
            raise RecordLogError("bad varint")


def _frames(f: BinaryIO) -> Iterator[tuple[int, bytes]]:
    """(offset after the record, record bytes); stops at a truncated tail."""
    while True:
        try:
            n = _read_varint(f)
        except EOFError:
            return
        if n is None:
            return
        data = f.read(n)
        if len(data) != n:
            return
        yield f.tell(), data


class RecordLog:
    """Append-only results log with resume."""

    def __init__(self, path: os.PathLike | str):
        self.path = Path(path)
        self.header: pb.RunHeader | None = None
        self.done: set[tuple[int, int]] = set()     # (row, image_id) with a result
        self.failed: set[tuple[int, int]] = set()   # recorded as failed, not since done
        self._f: BinaryIO | None = None

    def open(self, header: pb.RunHeader) -> "RecordLog":
        """Start a new log, or resume one whose RunHeader matches.

        On resume the recorded HELLO must match header.hello in model_crc
        and input parameters (section 9.1 check 5); fw_git_sha is ignored."""
        if self.path.exists() and self.path.stat().st_size:
            good_end = 0
            with open(self.path, "rb") as f:
                for end, data in _frames(f):
                    if self.header is None:
                        self.header = pb.RunHeader.FromString(data)
                    else:
                        self._note(pb.ImageRecord.FromString(data))
                    good_end = end
            if self.header is None:
                raise RecordLogError("%s has no complete RunHeader" % self.path)
            _check_resume(self.header, header)
            self._f = open(self.path, "r+b")
            self._f.truncate(good_end)      # drop a record cut short
            self._f.seek(good_end)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "wb")
            self.header = header
            self._write(header.SerializeToString())
        return self

    def _note(self, rec: pb.ImageRecord) -> None:
        key = (rec.row, rec.image_id)
        if rec.HasField("result"):
            self.done.add(key)
            self.failed.discard(key)
        else:
            self.failed.add(key)

    def is_done(self, row: int, image_id: int) -> bool:
        """True once the image has a result; a failed image is not done, so a
        resumed run tries it again."""
        return (row, image_id) in self.done

    def append(self, rec: pb.ImageRecord) -> None:
        self._write(rec.SerializeToString())
        self._note(rec)

    def _write(self, data: bytes) -> None:
        assert self._f is not None
        self._f.write(_varint(len(data)) + data)
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        if self._f:
            self._f.close()
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def latest(recs) -> dict[tuple[int, int], pb.ImageRecord]:
    """The last record of each (row, image_id): a retry replaces a failure."""
    return {(r.row, r.image_id): r for r in recs}


def read_records(path) -> tuple[pb.RunHeader, list[pb.ImageRecord]]:
    """The header and every complete record of a log."""
    header, recs = None, []
    with open(path, "rb") as f:
        for _, data in _frames(f):
            if header is None:
                header = pb.RunHeader.FromString(data)
            else:
                recs.append(pb.ImageRecord.FromString(data))
    if header is None:
        raise RecordLogError("%s has no RunHeader" % path)
    return header, recs


def _check_resume(old: pb.RunHeader, new: pb.RunHeader) -> None:
    a, b = old.hello, new.hello
    keys = ("model_crc", "in_width", "in_height", "in_scale", "in_zero_point",
            "in_format", "max_det", "n_features")
    diff = [k for k in keys if getattr(a, k) != getattr(b, k)]
    if old.config != new.config:
        diff.append("config")
    if (old.protocol_version or 2) != (new.protocol_version or 2):
        diff.append("protocol version")
    if diff:
        raise RecordLogError("cannot resume %s: %s differ from the recorded "
                             "run" % (old.run_id or "run", ", ".join(diff)))
