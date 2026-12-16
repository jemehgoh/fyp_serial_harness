"""Analog Discovery 2 access for the pipeline bench (edge_bench_plan.md, step 5).

pydwf is imported only when a device is opened, so importing this module works
on a machine without pydwf or WaveForms. The TRIG output and the recorder
share one device handle (a spike on the real AD2 showed static Digital IO and
Digital In record run together).

Channel map: DK TRIG <- AD2 `trig` (an output), DK P1 -> `p1`, DK P2 -> `p2`
(inputs only; this module never drives them).
"""

import threading
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .edges import EDGE_DTYPE, EdgeExtractor, Gap


class Ad2Error(RuntimeError):
    pass


class Ad2:
    def __init__(self, trig: int = 0, p1: int = 1, p2: int = 2, *, _lib=None):
        chans = (trig, p1, p2)
        if len(set(chans)) != 3 or not all(0 <= c <= 7 for c in chans):
            raise ValueError(f"trig/p1/p2 must be three distinct DIO lines "
                             f"in 0..7, got {chans}")
        self.trig, self.p1, self.p2 = chans
        self._lib = _lib            # test hook: a stand-in for DwfLibrary()
        self.device = None
        self._trig_ready = False

    # -- lifecycle ----------------------------------------------------

    def open(self) -> "Ad2":
        if self.device is not None:
            raise Ad2Error("AD2 already open")
        lib = self._lib
        if lib is None:
            try:
                from pydwf import DwfLibrary
            except ImportError as e:
                raise Ad2Error("pydwf is not installed "
                               "(pip install pydwf, needs WaveForms)") from e
            try:
                lib = DwfLibrary()
            except Exception as e:
                raise Ad2Error(f"cannot load the DWF library: {e}") from e
        try:
            self.device = lib.deviceControl.open(-1)
        except Exception as e:
            raise Ad2Error(
                f"cannot open the AD2 ({e}). Is it plugged in, and is the "
                f"WaveForms application closed? It holds the device.") from e
        return self

    def close(self) -> None:
        """Drive TRIG low, release the device. Safe to call twice."""
        dev, self.device = self.device, None
        trig_ready, self._trig_ready = self._trig_ready, False
        if dev is None:
            return
        try:
            if trig_ready:
                dev.digitalIO.outputSet(0)
                dev.digitalIO.configure()
        finally:
            dev.close()

    def __enter__(self) -> "Ad2":
        return self.open() if self.device is None else self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- trigger ------------------------------------------------------

    def _need_device(self):
        if self.device is None:
            raise Ad2Error("AD2 is not open")
        return self.device

    def trigger_init(self) -> None:
        """TRIG line as an output, driven low. The other lines stay inputs."""
        io = self._need_device().digitalIO
        io.outputEnableSet(1 << self.trig)
        io.outputSet(0)
        io.configure()
        self._trig_ready = True

    def _drive(self, high: bool) -> None:
        io = self._need_device().digitalIO
        io.outputSet((1 << self.trig) if high else 0)
        io.configure()

    def pulse(self, width_ms: float = 10.0) -> None:
        """TRIG high, then low. The width is a floor, not a promise: Windows
        sleeps in coarse steps and the USB writes add time. A spike measured
        a 10 ms request as about 3 ms on the wire, so take the real edge time
        from the recording, never from here.
        """
        if not self._trig_ready:
            raise Ad2Error("trigger_init() has not been called")
        self._drive(True)
        try:
            time.sleep(width_ms / 1000.0)
        finally:
            self._drive(False)


DEFAULT_RATE_HZ = 100_000   # 500 kS/s and up corrupt samples (see the plan)


@dataclass
class RecordResult:
    edges: np.ndarray
    rate_hz: float
    samples: int                          # indices covered, lost ones included
    lost: int
    corrupt: int
    gaps: List[Gap]                       # lost samples, by index
    corrupt_events: List[Tuple[int, int]] # (index of the chunk, count)
    initial: dict                         # {channel: level at sample 0}

    def clean(self, idx_from: int = 0, idx_to: int = None) -> bool:
        """True if no sample was lost or corrupted in [idx_from, idx_to).

        A corrupt event is located only to its chunk, so a span that touches
        the chunk counts as affected (the safe direction).
        """
        hi = self.samples if idx_to is None else idx_to
        for g in self.gaps:
            if g.idx < hi and g.idx + g.count > idx_from:
                return False
        return not any(idx_from <= i < hi for i, _ in self.corrupt_events)


def _raise_thread_priority() -> None:
    """Best effort: a stalled reader overflows the AD2's 4096-sample buffer."""
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadPriority(ctypes.c_void_p(k32.GetCurrentThread()), 2)
    except Exception:
        pass                              # not Windows, or not allowed


class Recorder:
    """Digital In record of the three bench lines, kept as edges only.

    The reader thread busy-polls: the AD2 buffer holds 4096 samples (41 ms
    at 100 kS/s, 8 ms at 500 kS/s) and Windows sleeps in ~15 ms steps, so
    sleeping risks overflow.
    Keep the main thread light while this runs.
    """

    def __init__(self, ad2: Ad2, rate_hz: float = DEFAULT_RATE_HZ):
        self.ad2 = ad2
        self.requested_hz = rate_hz
        self.rate_hz = None               # the real rate, set by start()
        self._ex = EdgeExtractor((ad2.trig, ad2.p1, ad2.p2))
        self._parts: List[np.ndarray] = []
        self._corrupt: List[Tuple[int, int]] = []
        self._lost = 0
        self._corrupt_n = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._error = None

    def start(self) -> None:
        if self._thread is not None:
            raise Ad2Error("recorder already started")
        try:
            from pydwf import DwfAcquisitionMode, DwfTriggerSource
        except ImportError as e:
            raise Ad2Error("pydwf is not installed") from e
        din = self.ad2._need_device().digitalIn
        clk = din.internalClockInfo()
        div = max(1, round(clk / self.requested_hz))
        rate = clk / div
        if abs(rate / self.requested_hz - 1) > 0.01:
            raise Ad2Error(f"cannot sample at {self.requested_hz:g} Hz "
                           f"(nearest {rate:g} Hz)")
        din.reset()
        din.acquisitionModeSet(DwfAcquisitionMode.Record)
        din.dividerSet(div)
        din.sampleFormatSet(8)
        din.triggerSourceSet(DwfTriggerSource.None_)
        din.configure(False, True)
        self.rate_hz = rate
        self._thread = threading.Thread(target=self._run, args=(din,),
                                        name="ad2-recorder", daemon=True)
        self._thread.start()

    def _poll(self, din) -> bool:
        """One poll; True if it returned any data or loss report."""
        din.status(True)
        avail, lost, corrupt = din.statusRecord()
        data = din.statusData2(0, avail) if avail else None
        with self._lock:
            if corrupt:
                self._corrupt.append((self._ex.index, corrupt))
                self._corrupt_n += corrupt
            if lost:
                self._lost += lost
            if data is not None or lost:
                e = self._ex.feed(data if data is not None else [], lost)
                if len(e):
                    self._parts.append(e)
        return bool(avail or lost or corrupt)

    def _run(self, din) -> None:
        _raise_thread_priority()
        try:
            while not self._stop.is_set():
                if not self._poll(din):
                    time.sleep(0)         # yield, never sleep for real
            # Drain what is buffered. The device keeps streaming, so this
            # must be bounded or it never sees an empty poll.
            end = time.monotonic() + 0.1
            while self._poll(din) and time.monotonic() < end:
                pass
        except BaseException as e:        # re-raised from stop()
            self._error = e

    def marks(self) -> np.ndarray:
        """Edges captured so far (a snapshot; the recorder keeps running)."""
        with self._lock:
            return (np.concatenate(self._parts) if self._parts
                    else np.empty(0, EDGE_DTYPE))

    def snapshot(self) -> RecordResult:
        """Everything recorded so far, loss counters included (the recorder
        keeps running).  Item 3 of step 7 judges a round with this."""
        with self._lock:
            return RecordResult(
                edges=(np.concatenate(self._parts) if self._parts
                       else np.empty(0, EDGE_DTYPE)),
                rate_hz=self.rate_hz, samples=self._ex.index,
                lost=self._lost, corrupt=self._corrupt_n,
                gaps=list(self._ex.gaps),
                corrupt_events=list(self._corrupt),
                initial=dict(self._ex.initial or {}))

    def stop(self) -> RecordResult:
        if self._thread is None:
            raise Ad2Error("recorder not started")
        self._stop.set()
        self._thread.join(timeout=10)
        alive = self._thread.is_alive()
        try:
            self.ad2._need_device().digitalIn.configure(False, False)
        except Exception:
            pass                          # device gone; the error below says why
        self._thread = None
        if alive:
            raise Ad2Error("recorder thread did not stop")
        if self._error is not None:
            raise Ad2Error(f"recorder failed: {self._error}") from self._error
        return self.snapshot()
