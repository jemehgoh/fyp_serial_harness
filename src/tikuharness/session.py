"""Protocol session: connect (9.1), configure (9.2), one image (9.3), and the
recovery rules of 9.4.

The harness image runs from RAM (loaded over DFU in dev-boot), so any board
reset drops the board into the boot ROM's DFU mode.  "Reset the board"
therefore means "reload it": the session calls the reload callable it was
given (normally board.Board.reload), then waits for the boot HELLO.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Optional

from . import wire
from .transport import Packet, Transport

log = logging.getLogger(__name__)

# Errors that mean the host sent something wrong: retrying can't help.
HOST_BUG_ERRORS = {wire.Err.BAD_SHAPE, wire.Err.BAD_FORMAT, wire.Err.BAD_LEN,
                   wire.Err.BAD_CONFIG, wire.Err.BAD_VERSION, wire.Err.BAD_TYPE}
# Errors after which the same image is simply sent again.
RETRY_ERRORS = {wire.Err.TENSOR_CRC, wire.Err.RX_TIMEOUT}
# Errors after which the link is resynchronised before retrying.
RESYNC_ERRORS = {wire.Err.HDR_CRC, wire.Err.PAYLOAD_CRC, wire.Err.BAD_STATE}
# Errors after which the board is reloaded and the image retried once.
RELOAD_ERRORS = {wire.Err.NPU_FAIL, wire.Err.INTERNAL}

EXPECT_SIZES = {"sz_pkt_hdr": wire.PktHdr.size(),
                "sz_img_hdr": wire.ImgHdr.size(),
                "sz_result_hdr": wire.RESULT_HDR_SIZE,
                "sz_det": wire.Det.size()}


class HarnessError(Exception):
    """Base of the session's errors."""


class NoReply(HarnessError):
    """No matching reply within the timeout."""


class DeviceError(HarnessError):
    """The MCU answered the outstanding request with ERROR."""

    def __init__(self, info: wire.ErrorInfo, seq: int):
        super().__init__("%s, seq 0x%04X" % (info, seq))
        self.info = info
        self.seq = seq

    @property
    def code(self) -> int:
        return self.info.code


class BoardRebooted(HarnessError):
    """A boot HELLO arrived: the board was (re)loaded since the last request."""

    def __init__(self, hello: wire.Hello):
        super().__init__("board sent a boot HELLO")
        self.hello = hello


class Incompatible(HarnessError):
    """HELLO failed the section 9.1 checks."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


class AbortRun(HarnessError):
    """A host-side bug or a board that can't be recovered: stop the run."""


@dataclass
class Timeouts:
    hello: float = 0.5
    ack: float = 0.5
    ready: float = 0.5
    result: float = 10.0
    boot: float = 30.0          # boot HELLO after a reload returns


@dataclass
class Expect:
    """What the run expects the board to report; None skips a check."""
    in_width: Optional[int] = None
    in_height: Optional[int] = None
    in_scale: Optional[float] = None
    in_zero_point: Optional[int] = None
    model_crc: Optional[int] = None
    max_det: Optional[int] = None
    n_features: Optional[int] = None
    build_flags: Optional[int] = None   # bits that must be set
    scale_rel_tol: float = 1e-6

    @classmethod
    def from_manifest(cls, m: dict) -> "Expect":
        return cls(in_width=m.get("in_width"), in_height=m.get("in_height"),
                   in_scale=m.get("in_scale"),
                   in_zero_point=m.get("in_zero_point"),
                   model_crc=m.get("model_crc"), max_det=m.get("max_det"),
                   n_features=m.get("n_features"),
                   build_flags=m.get("build_flags"))


def check_hello(hello: wire.Hello, version: int,
                expect: Optional[Expect]) -> list[str]:
    """The section 9.1 compatibility checks; an empty list means pass.

    fw_git_sha is not checked (it is logged with the run instead)."""
    p = []
    if version != wire.PROTO_VERSION:
        p.append("protocol version %d, expected %d" % (version, wire.PROTO_VERSION))
    for k, v in EXPECT_SIZES.items():
        if getattr(hello, k) != v:
            p.append("%s is %d, codec has %d" % (k, getattr(hello, k), v))
    if hello.in_format != wire.FMT_INT8_RGB_PLANAR or hello.in_channels != 3:
        p.append("input format %d with %d channels, expected planar int8 RGB"
                 % (hello.in_format, hello.in_channels))
    if not hello.build_flags & wire.BUILD_FLAG_HARNESS:
        p.append("not a harness build (build_flags 0x%X)" % hello.build_flags)
    if expect is None:
        return p
    for k in ("in_width", "in_height", "in_zero_point", "model_crc",
              "max_det", "n_features"):
        want = getattr(expect, k)
        if want is not None and getattr(hello, k) != want:
            p.append("%s is %r, expected %r" % (k, getattr(hello, k), want))
    if expect.in_scale is not None:
        tol = abs(expect.in_scale) * expect.scale_rel_tol
        if abs(hello.in_scale - expect.in_scale) > tol:
            p.append("in_scale is %r, expected %r" % (hello.in_scale, expect.in_scale))
    if expect.build_flags is not None and \
            hello.build_flags & expect.build_flags != expect.build_flags:
        p.append("build_flags 0x%X lack 0x%X" % (hello.build_flags, expect.build_flags))
    return p


@dataclass
class ImageOutcome:
    """What happened to one image: a result, or the reason it failed."""
    image_id: int
    result: Optional[wire.Result] = None
    retries: int = 0
    failure: str = ""


class Session:
    """One connection to the harness firmware."""

    def __init__(self, transport: Transport,
                 reload: Optional[Callable[[], None]] = None,
                 timeouts: Optional[Timeouts] = None,
                 on_log: Optional[Callable[[int, str], None]] = None):
        self.t = transport
        self.reload_fn = reload
        self.to = timeouts or Timeouts()
        self.on_log = on_log or (lambda lvl, text: log.info("board LOG[%d] %s", lvl, text))
        self._seq = 0
        self.hello: Optional[wire.Hello] = None
        self.config: Optional[wire.Config] = None
        self.expect: Optional[Expect] = None
        self.dropped = 0            # replies with the wrong seq

    # --- basics ---------------------------------------------------------

    def next_seq(self) -> int:
        s = self._seq
        self._seq = 0 if s >= wire.SEQ_MAX else s + 1
        return s

    @property
    def t_quiet(self) -> float:
        rto = self.config.rx_timeout_s if self.config else 0.1
        return 2.0 * rto

    def _await(self, seq: int, want: int, timeout: float) -> Packet:
        """The reply of type want to request seq.

        Raises DeviceError on an ERROR for seq (or an unsolicited one),
        BoardRebooted on a boot HELLO and NoReply on timeout.  LOGs go to
        on_log; replies to other requests are dropped."""
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            pkt = self.t.recv(max(left, 0.0)) if left > 0 else None
            if pkt is None:
                raise NoReply("no %s for seq 0x%04X within %.1f s" %
                              (wire.Msg(want).name, seq, timeout))
            if pkt.hdr.version != wire.PROTO_VERSION:
                log.warning("dropped %s with version %d", pkt.describe(),
                            pkt.hdr.version)
                continue
            try:
                wire.check_reply_len(pkt.type, len(pkt.payload))
            except wire.WireError as e:
                log.warning("dropped %s: %s", pkt.describe(), e)
                continue
            if pkt.type == wire.Msg.LOG:
                self.on_log(*wire.decode_log(pkt.payload))
                continue
            if pkt.seq == wire.SEQ_UNSOLICITED:
                if pkt.type == wire.Msg.HELLO and pkt.flags & wire.HDR_FLAG_BOOT:
                    raise BoardRebooted(wire.Hello.unpack(pkt.payload))
                if pkt.type == wire.Msg.ERROR:
                    raise DeviceError(wire.ErrorInfo.unpack(pkt.payload), pkt.seq)
                log.warning("ignored unsolicited %s", pkt.describe())
                continue
            if pkt.seq != seq:
                self.dropped += 1
                log.debug("dropped %s (waiting for seq 0x%04X)", pkt.describe(), seq)
                continue
            if pkt.type == wire.Msg.ERROR:
                raise DeviceError(wire.ErrorInfo.unpack(pkt.payload), seq)
            if pkt.type != want:
                log.warning("dropped unexpected %s", pkt.describe())
                continue
            return pkt

    # --- 9.1 connect ----------------------------------------------------

    def hello_req(self) -> tuple[wire.Hello, int]:
        """HELLO_REQ -> (HELLO, protocol version of its packet)."""
        seq = self.next_seq()
        self.t.send_packet(wire.Msg.HELLO_REQ, seq)
        pkt = self._await(seq, wire.Msg.HELLO, self.to.hello)
        return wire.Hello.unpack(pkt.payload), pkt.hdr.version

    def connect(self, expect: Optional[Expect] = None, attempts: int = 3) -> wire.Hello:
        """Open the conversation and run the 9.1 checks (Incompatible if not)."""
        self.expect = expect
        self.t.flush_input()
        self.t.wait_quiet(self.t_quiet, limit=5.0)
        hello = version = None
        for _ in range(attempts):
            try:
                hello, version = self.hello_req()
                break
            except NoReply:
                continue
            except BoardRebooted as e:
                hello, version = e.hello, wire.PROTO_VERSION
                break
        if hello is None:
            hello, version = self._reload_and_wait()
        problems = check_hello(hello, version, expect)
        if problems:
            raise Incompatible(problems)
        self.hello = hello
        return hello

    def wait_boot_hello(self, timeout: Optional[float] = None) -> wire.Hello:
        """Wait for the boot HELLO (flags.BOOT, seq 0xFFFF)."""
        try:
            self._await(wire.SEQ_UNSOLICITED, wire.Msg.HELLO,
                        timeout or self.to.boot)
        except BoardRebooted as e:
            return e.hello
        raise NoReply("no boot HELLO")      # _await can't return here

    def _reload_and_wait(self) -> tuple[wire.Hello, int]:
        if self.reload_fn is None:
            raise AbortRun("board not answering and no reload configured")
        log.warning("reloading the board")
        # The port stays open across the reload, so the boot HELLO is
        # buffered even if it arrives before the loader exits.
        self.reload_fn()
        try:
            return self.wait_boot_hello(), wire.PROTO_VERSION
        except NoReply:
            raise AbortRun("no boot HELLO after reloading the board")

    # --- 9.2 configure --------------------------------------------------

    def configure(self, cfg: wire.Config) -> None:
        seq = self.next_seq()
        self.t.send_packet(wire.Msg.CONFIG, seq, cfg.pack())
        pkt = self._await(seq, wire.Msg.ACK, self.to.ack)
        ack = wire.Ack.unpack(pkt.payload)
        if ack.acked_type != wire.Msg.CONFIG or ack.status != 0:
            raise HarnessError("CONFIG acknowledged as %r" % ack)
        self.config = cfg

    # --- 9.3 one image --------------------------------------------------

    def run_image(self, image_id: int, tensor: bytes, *, inject: int = 0,
                  tensor_crc: Optional[int] = None,
                  send_bytes: Optional[int] = None,
                  width: Optional[int] = None) -> wire.Result:
        """IMAGE_HDR, READY, tensor, RESULT.  No retries.

        The keyword arguments exist for the board tests, to send a faulty
        request on purpose: a wrong tensor_crc, only the first send_bytes of
        the tensor, a wrong width, or a firmware fault injection kind in
        IMAGE_HDR.reserved (debug builds only)."""
        h = self.hello
        if h is None:
            raise HarnessError("not connected")
        if len(tensor) != h.tensor_len:
            raise AbortRun("tensor is %d bytes, the model needs %d" %
                           (len(tensor), h.tensor_len))
        seq = self.next_seq()
        ih = wire.ImgHdr.for_tensor(image_id, h.in_width, h.in_height, tensor)
        ih.reserved = inject
        if tensor_crc is not None:
            ih.tensor_crc = tensor_crc
        if width is not None:
            ih.width = width
        self.t.send_packet(wire.Msg.IMAGE_HDR, seq, ih.pack())
        # The first tensor byte must arrive within rx_timeout_ms of IMAGE_HDR
        # (7.1), so READY's wait must stay well below that in practice.
        pkt = self._await(seq, wire.Msg.READY, self.to.ready)
        rdy = wire.Ready.unpack(pkt.payload)
        if (rdy.image_id, rdy.tensor_len) != (image_id, len(tensor)):
            raise HarnessError("READY echoes %r" % rdy)
        self.t.send_tensor(tensor if send_bytes is None else tensor[:send_bytes])
        pkt = self._await(seq, wire.Msg.RESULT, self.to.result)
        res = wire.decode_result(pkt.payload)
        if res.hdr.image_id != image_id:
            raise HarnessError("RESULT for image %d, sent %d" %
                               (res.hdr.image_id, image_id))
        return res

    # --- 9.4 recovery ---------------------------------------------------

    def resync(self) -> None:
        """Wait out any transfer in progress, then HELLO_REQ (twice); reload
        the board if both fail."""
        self.t.flush_input()
        self.t.wait_quiet(self.t_quiet, limit=5.0)
        for _ in range(2):
            try:
                self.hello_req()
                return
            except NoReply:
                continue
            except BoardRebooted as e:
                self._after_reboot(e.hello)
                return
        self._recover_board()

    def _after_reboot(self, hello: wire.Hello) -> None:
        """The board rebooted: check it is the same build, then reconfigure."""
        problems = check_hello(hello, wire.PROTO_VERSION, self.expect)
        if self.hello is not None and hello.model_crc != self.hello.model_crc:
            problems.append("model_crc changed across the reboot")
        if problems:
            raise Incompatible(problems)
        self.hello = hello
        if self.config is not None:
            self.configure(self.config)

    def _recover_board(self) -> None:
        hello, _ = self._reload_and_wait()
        self._after_reboot(hello)

    def run_image_recovering(self, image_id: int, tensor: bytes,
                             max_retries: int = 2,
                             faults: Optional[Callable[[int], dict]] = None
                             ) -> ImageOutcome:
        """run_image with the 9.4 rules.  Failure is returned, not raised,
        except AbortRun (host bug, or a board that can't be brought back).

        faults, for the board tests, maps the attempt number (0 for the
        first) to the keyword arguments of run_image for that attempt."""
        out = ImageOutcome(image_id)
        reloaded = False
        attempt = -1
        while True:
            why = ""
            attempt += 1
            try:
                out.result = self.run_image(
                    image_id, tensor, **(faults(attempt) if faults else {}))
                return out
            except DeviceError as e:
                why = str(e)
                code = e.code
                if code in HOST_BUG_ERRORS:
                    raise AbortRun("host bug: " + why) from e
                if code in RELOAD_ERRORS:
                    if reloaded:
                        out.failure = why
                        return out
                    log.warning("%s on image %d: reloading", why, image_id)
                    self._recover_board()
                    reloaded = True
                    continue        # the retry after a reload is its own budget
                if code in RESYNC_ERRORS:
                    self.resync()
            except BoardRebooted as e:
                why = str(e)
                self._after_reboot(e.hello)
            except (NoReply, HarnessError, wire.WireError) as e:
                if isinstance(e, (AbortRun, Incompatible)):
                    raise
                why = str(e)
                self.resync()
            if out.retries >= max_retries:
                out.failure = why
                return out
            out.retries += 1
            log.info("retrying image %d (%d): %s", image_id, out.retries, why)
