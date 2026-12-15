"""The bench firmware's serial log (edge_bench_plan.md, step 6).

`BenchConsole` reads the ST-LINK VCP on a thread, saves every line to a
`console.log` with host timestamps, parses the `bench:` lines of the log
contract and lets the caller wait for `ready` or for the end of a round. Host
time is for the log only: every latency comes from the AD2 recording.
"""
from __future__ import annotations

import datetime as _dt
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

_KV = re.compile(r"(\w+)=(\S+)")
_INT = re.compile(r"-?\d+$")
_FLOAT = re.compile(r"-?\d+\.\d+$")

# The contract's line kinds. Other `bench:` lines are "bench", the rest "other".
KINDS = ("ready", "start", "cycle", "done", "failed", "fatal", "bench", "other")


class ConsoleError(Exception):
    pass


def parse_bench_line(line: str) -> Optional[Dict[str, str]]:
    """'bench: round=1 done cycles=10' -> {'_': 'done', 'round': '1', ...}"""
    line = line.strip()
    if not line.startswith("bench:"):
        return None
    body = line[6:].strip()
    d = dict(_KV.findall(body))
    words = [w for w in body.split() if "=" not in w]
    d["_"] = words[0] if words else ""
    return d


def _number(v: str):
    if _INT.match(v):
        return int(v)
    if _FLOAT.match(v):
        return float(v)
    return v


def parse_line(text: str):
    """-> (kind, round or None, fields). Numbers in fields are converted;
    `top=<cls>:<pct>` also gives `top_cls` and `top_pct`."""
    d = parse_bench_line(text)
    if d is None:
        return "other", None, {}
    word = d.pop("_")
    fields = {k: _number(v) for k, v in d.items()}
    top = d.get("top")
    if top and ":" in top:
        c, p = top.split(":", 1)
        fields["top_cls"], fields["top_pct"] = _number(c), _number(p)
    rnd = fields.get("round") if isinstance(fields.get("round"), int) else None
    if word == "ready":
        kind = "ready"
    elif word == "fatal":
        kind = "fatal"
    elif rnd is not None and word in ("start", "done", "failed"):
        kind = word
    elif isinstance(fields.get("cycle"), int):
        kind = "cycle"
    else:
        kind = "bench"
    return kind, rnd, fields


@dataclass
class BenchLine:
    seq: int
    t_host: float          # s since the console opened; for the log only
    text: str
    kind: str
    round: Optional[int]
    fields: dict


@dataclass
class Round:
    k: int
    start: Optional[BenchLine] = None
    cycles: List[BenchLine] = field(default_factory=list)
    end: Optional[BenchLine] = None      # the done or failed line


def ready_mismatches(line: BenchLine, manifest: dict) -> List[str]:
    """What the ready line disagrees with in a bench manifest."""
    f, b = line.fields, manifest.get("bench", {})
    want = {"nn": manifest.get("in_width"), "runs": b.get("runs"),
            "period_ms": b.get("period_ms"),
            "keep_stream": None if b.get("keep_stream") is None
            else int(bool(b.get("keep_stream")))}
    return ["%s: board %s, manifest %s" % (k, f.get(k), v)
            for k, v in want.items() if v is not None and f.get(k) != v]


Pred = Union[str, "re.Pattern[str]", Callable[[BenchLine], bool]]


class BenchConsole:
    """Reads the bench log. Open it before loading the firmware so the boot
    lines are not missed."""

    def __init__(self, port: str, baud: int, log_path: Optional[Path] = None,
                 serial_factory: Optional[Callable] = None):
        if serial_factory is None:
            import serial

            def serial_factory(p, b):
                return serial.Serial(p, b, timeout=0.1)
        self.ser = serial_factory(port, baud)
        self.lines: List[BenchLine] = []
        self.rounds: Dict[int, Round] = {}       # this boot's
        self.earlier_boots: List[Dict[int, Round]] = []
        self.readies: List[BenchLine] = []
        self.reboots = 0
        self._last_round = 0
        self._error: Optional[BaseException] = None
        self._cv = threading.Condition()
        self._stop = False
        self._t0 = time.monotonic()
        self._buf = b""
        self._log = None
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(log_path, "w", encoding="utf-8", newline="\n")
        self._t = threading.Thread(target=self._run, daemon=True,
                                   name="bench-console")
        self._t.start()

    # -- reader ------------------------------------------------------

    def _run(self):
        try:
            while not self._stop:
                data = self.ser.read(256)
                if not data:
                    continue
                self._buf += data
                while b"\n" in self._buf:
                    raw, self._buf = self._buf.split(b"\n", 1)
                    self._add(raw)
        except BaseException as e:      # surfaced by wait_* and close()
            with self._cv:
                self._error = e
                self._cv.notify_all()

    def _add(self, raw: bytes):
        text = raw.decode("ascii", "replace").rstrip("\r")
        kind, rnd, fields = parse_line(text)
        t = time.monotonic() - self._t0
        if self._log is not None:
            self._log.write("%s +%.3f %s\n" % (
                _dt.datetime.now().isoformat(timespec="milliseconds"), t, text))
            self._log.flush()
        with self._cv:
            ln = BenchLine(len(self.lines), t, text, kind, rnd, fields)
            self.lines.append(ln)
            if kind == "ready":
                if self.readies:
                    self.reboots += 1
                self.readies.append(ln)
                self._new_boot()
            elif rnd is not None:
                if rnd < self._last_round:
                    self.reboots += 1      # a reboot whose ready we missed
                    self._new_boot()
                self._last_round = rnd
                r = self.rounds.setdefault(rnd, Round(rnd))
                if kind == "start":
                    r.start = ln
                elif kind in ("done", "failed"):
                    r.end = ln
            elif kind == "cycle" and self._last_round in self.rounds:
                self.rounds[self._last_round].cycles.append(ln)
            self._cv.notify_all()

    def _new_boot(self):
        if self.rounds:
            self.earlier_boots.append(self.rounds)
            self.rounds = {}
        self._last_round = 0

    def _raise_error(self):
        if self._error is not None:
            raise ConsoleError("serial read failed: %r" % self._error) \
                from self._error

    # -- waiting -----------------------------------------------------

    def mark(self) -> int:
        """The seq of the next line; pass it as `since`."""
        with self._cv:
            return len(self.lines)

    def wait_for(self, pred: Pred, timeout: float,
                 since: Optional[int] = None) -> Optional[BenchLine]:
        """The first line from `since` (default: now) that matches a regex
        (searched in the text) or a predicate; None on timeout."""
        if isinstance(pred, (str, re.Pattern)):
            rx = re.compile(pred)

            def pred(ln, rx=rx):
                return rx.search(ln.text) is not None
        end = time.monotonic() + timeout
        with self._cv:
            i = len(self.lines) if since is None else since
            while True:
                while i < len(self.lines):
                    if pred(self.lines[i]):
                        return self.lines[i]
                    i += 1
                self._raise_error()
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(left)

    def wait_ready(self, timeout: float,
                   since: Optional[int] = None) -> Optional[BenchLine]:
        return self.wait_for(lambda ln: ln.kind == "ready", timeout, since)

    def wait_round_end(self, k: int, timeout: float,
                       since: Optional[int] = None) -> Optional[BenchLine]:
        """Round k's done/failed line, or a fatal or ready (reboot) line, which
        end the wait early: check `.kind`. None on timeout."""
        return self.wait_for(
            lambda ln: ln.kind in ("fatal", "ready") or
            (ln.kind in ("done", "failed") and ln.round == k), timeout, since)

    # -- close -------------------------------------------------------

    def close(self):
        """Stop the reader, keep a trailing partial line, close the port and
        the log. Re-raises a reader error."""
        if self._t is None:
            return
        self._stop = True
        self._t.join(1.0)
        self._t = None
        try:
            if self._buf and self._error is None:
                self._add(self._buf)
                self._buf = b""
        finally:
            try:
                self.ser.close()
            finally:
                if self._log is not None:
                    self._log.close()
                    self._log = None
        self._raise_error()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is not None:
            try:
                self.close()
            except ConsoleError:
                pass            # the original exception wins
        else:
            self.close()
        return False
