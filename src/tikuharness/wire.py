"""Wire format of the serial harness, protocol version 3.

Mirrors apps/stm32n6/harness_proto.h in tikuOS, which defines the protocol
(harness_protocol.md, Appendix A).  tests/test_layout.py compiles that header
against the offsets computed here, so the two cannot drift apart unnoticed.

Every struct is little-endian and packed.  Each class lists its fields as
(name, struct code, count) in wire order; count > 1 is an array that unpacks
to a tuple.
"""
from __future__ import annotations

import enum
import struct
import zlib
from dataclasses import dataclass, field
from typing import ClassVar

MAGIC = 0x4B54                  # bytes 0x54 0x4B, "TK"
MAGIC_BYTES = b"\x54\x4B"
PROTO_VERSION = 3
SEQ_UNSOLICITED = 0xFFFF
SEQ_MAX = 0xFFFE                # the host wraps from SEQ_MAX to 0
MAX_CTRL_PAYLOAD = 64
FMT_INT8_RGB_PLANAR = 1
PROF_N_REGIONS = 5
LOG_MAX_TEXT = 240


class Msg(enum.IntEnum):
    HELLO_REQ = 0x01
    CONFIG = 0x02
    IMAGE_HDR = 0x03
    HELLO = 0x81
    ACK = 0x82
    READY = 0x83
    RESULT = 0x84
    LOG = 0x8E
    ERROR = 0x8F


class Err(enum.IntEnum):
    HDR_CRC = 0x01
    BAD_VERSION = 0x02
    BAD_TYPE = 0x03
    BAD_STATE = 0x04
    BAD_LEN = 0x05
    PAYLOAD_CRC = 0x06
    BAD_SHAPE = 0x07
    BAD_FORMAT = 0x08
    RX_TIMEOUT = 0x09
    TENSOR_CRC = 0x0A
    BAD_CONFIG = 0x0B
    NPU_FAIL = 0x0C
    INTERNAL = 0x0D


class State(enum.IntEnum):
    IDLE = 0
    RX_TENSOR = 1
    RUN = 2


HDR_FLAG_BOOT = 1 << 0
CFG_FLAG_PROFILE = 1 << 0
CFG_FLAG_FEATURES = 1 << 1
CFG_FLAG_DISC = 1 << 2
RES_STATUS_TRUNC = 1 << 0
RES_STATUS_DEPLOY_DIFFERS = 1 << 1    # deployed detections aren't the eval list's start
RES_FLAG_DISC_VALID = 1 << 0
BUILD_FLAG_PROFILING = 1 << 0
BUILD_FLAG_DISC = 1 << 1
BUILD_FLAG_HARNESS = 1 << 2
BUILD_FLAG_IRQ_COUNTED = 1 << 3


class WireError(ValueError):
    """Bytes that don't decode as the protocol says they must."""


def crc32(data: bytes) -> int:
    """CRC-32/ISO-HDLC, as the protocol uses it (check value 0xCBF43926)."""
    return zlib.crc32(data) & 0xFFFFFFFF


class Packed:
    """Base of the fixed-size wire structs."""

    C_NAME: ClassVar[str]
    FIELDS: ClassVar[tuple[tuple[str, str, int], ...]]
    STRUCT: ClassVar[struct.Struct]

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        fmt = "<" + "".join(("%d%s" % (n, c) if n > 1 else c)
                            for _, c, n in cls.FIELDS)
        cls.STRUCT = struct.Struct(fmt)

    @classmethod
    def size(cls) -> int:
        return cls.STRUCT.size

    @classmethod
    def offsets(cls) -> dict[str, int]:
        """Byte offset of each field, for the layout check against C."""
        out, off = {}, 0
        for name, code, n in cls.FIELDS:
            out[name] = off
            off += struct.calcsize("<%d%s" % (n, code) if n > 1 else "<" + code)
        return out

    def pack(self) -> bytes:
        vals = []
        for name, _, n in self.FIELDS:
            v = getattr(self, name)
            if n > 1 and not isinstance(v, (bytes, bytearray)):
                if len(v) != n:
                    raise WireError("%s.%s needs %d values" %
                                    (self.C_NAME, name, n))
                vals.extend(v)
            else:
                vals.append(v)
        return self.STRUCT.pack(*vals)

    @classmethod
    def unpack(cls, buf: bytes, offset: int = 0, exact: bool = True):
        """Decode from buf at offset; with exact, buf must hold only this."""
        need = cls.STRUCT.size
        have = len(buf) - offset
        if have < need or (exact and have != need):
            raise WireError("%s needs %d bytes, got %d" % (cls.C_NAME, need, have))
        raw = cls.STRUCT.unpack_from(buf, offset)
        vals, i = [], 0
        for _, code, n in cls.FIELDS:
            if n > 1 and code != "s":
                vals.append(tuple(raw[i:i + n]))
                i += n
            else:
                vals.append(raw[i])
                i += 1
        return cls(*vals)


@dataclass
class PktHdr(Packed):
    C_NAME = "pkt_hdr_t"
    FIELDS = (("magic", "H", 1), ("version", "B", 1), ("type", "B", 1),
              ("seq", "H", 1), ("flags", "H", 1), ("payload_len", "I", 1),
              ("payload_crc", "I", 1), ("header_crc", "I", 1))
    magic: int
    version: int
    type: int
    seq: int
    flags: int
    payload_len: int
    payload_crc: int
    header_crc: int


@dataclass
class Hello(Packed):
    C_NAME = "hello_t"
    FIELDS = (("fw_git_sha", "s", 20), ("model_crc", "I", 1),
              ("build_flags", "I", 1), ("cpu_hz", "I", 1), ("npu_hz", "I", 1),
              ("in_width", "H", 1), ("in_height", "H", 1),
              ("in_channels", "B", 1), ("in_format", "B", 1),
              ("max_det", "H", 1), ("in_scale", "f", 1),
              ("in_zero_point", "i", 1), ("prof_overhead", "I", 1),
              ("sz_pkt_hdr", "H", 1), ("sz_img_hdr", "H", 1),
              ("sz_result_hdr", "H", 1), ("sz_det", "H", 1),
              ("n_features", "H", 1), ("n_regions", "H", 1))
    fw_git_sha: bytes
    model_crc: int
    build_flags: int
    cpu_hz: int
    npu_hz: int
    in_width: int
    in_height: int
    in_channels: int
    in_format: int
    max_det: int
    in_scale: float
    in_zero_point: int
    prof_overhead: int
    sz_pkt_hdr: int
    sz_img_hdr: int
    sz_result_hdr: int
    sz_det: int
    n_features: int
    n_regions: int

    @property
    def tensor_len(self) -> int:
        return self.in_width * self.in_height * 3

    @property
    def irq_counted(self) -> bool:
        return bool(self.build_flags & BUILD_FLAG_IRQ_COUNTED)


@dataclass
class Config(Packed):
    C_NAME = "config_t"
    FIELDS = (("score_floor_eval", "f", 1), ("score_floor_deploy", "f", 1),
              ("nms_iou", "f", 1), ("max_det", "H", 1), ("flags", "H", 1),
              ("rx_timeout_ms", "I", 1))
    score_floor_eval: float
    score_floor_deploy: float
    nms_iou: float
    max_det: int
    flags: int = CFG_FLAG_PROFILE
    rx_timeout_ms: int = 0

    @classmethod
    def make(cls, score_floor_eval, score_floor_deploy, nms_iou, max_det, *,
             profile=True, features=False, disc=False, rx_timeout_ms=0):
        flags = ((CFG_FLAG_PROFILE if profile else 0) |
                 (CFG_FLAG_FEATURES if features else 0) |
                 (CFG_FLAG_DISC if disc else 0))
        return cls(score_floor_eval, score_floor_deploy, nms_iou, max_det,
                   flags, rx_timeout_ms)

    @property
    def rx_timeout_s(self) -> float:
        """The receive timeout in force: 0 on the wire means 100 ms."""
        return (self.rx_timeout_ms or 100) / 1000.0


@dataclass
class Ack(Packed):
    C_NAME = "ack_t"
    FIELDS = (("acked_type", "B", 1), ("reserved", "B", 1), ("status", "H", 1))
    acked_type: int
    reserved: int
    status: int


@dataclass
class ImgHdr(Packed):
    C_NAME = "img_hdr_t"
    FIELDS = (("image_id", "I", 1), ("width", "H", 1), ("height", "H", 1),
              ("channels", "B", 1), ("format", "B", 1), ("reserved", "H", 1),
              ("tensor_len", "I", 1), ("tensor_crc", "I", 1))
    image_id: int
    width: int
    height: int
    channels: int
    format: int
    reserved: int
    tensor_len: int
    tensor_crc: int

    @classmethod
    def for_tensor(cls, image_id: int, width: int, height: int, tensor: bytes):
        return cls(image_id, width, height, 3, FMT_INT8_RGB_PLANAR, 0,
                   len(tensor), crc32(tensor))


@dataclass
class Ready(Packed):
    C_NAME = "ready_t"
    FIELDS = (("image_id", "I", 1), ("tensor_len", "I", 1))
    image_id: int
    tensor_len: int


@dataclass
class Timing(Packed):
    C_NAME = "timing_t"
    FIELDS = (("cpu_hz", "I", 1), ("npu_hz", "I", 1),
              ("cyc", "I", PROF_N_REGIONS), ("tim_npu", "I", 1),
              ("tim_hz", "I", 1), ("irq_npu", "H", 1), ("valid", "H", 1))
    cpu_hz: int
    npu_hz: int
    cyc: tuple
    tim_npu: int
    tim_hz: int
    irq_npu: int
    valid: int


@dataclass
class ResultHdr(Packed):
    """result_hdr_t up to its timing_t, which follows at offset 16."""
    C_NAME = "result_hdr_t"
    FIELDS = (("image_id", "I", 1), ("status", "H", 1), ("n_det", "H", 1),
              ("n_features", "H", 1), ("flags", "H", 1),
              ("disc_score", "f", 1))
    image_id: int
    status: int
    n_det: int
    n_features: int
    flags: int
    disc_score: float


RESULT_HDR_SIZE = 56            # ResultHdr + Timing


@dataclass
class Det(Packed):
    C_NAME = "det_t"
    FIELDS = (("x1", "f", 1), ("y1", "f", 1), ("x2", "f", 1), ("y2", "f", 1),
              ("score", "f", 1), ("cls", "H", 1), ("reserved", "H", 1))
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls: int
    reserved: int = 0


@dataclass
class ErrorInfo(Packed):
    C_NAME = "error_t"
    FIELDS = (("code", "H", 1), ("state", "B", 1), ("reserved", "B", 1),
              ("detail", "I", 1))
    code: int
    state: int
    reserved: int
    detail: int

    def __str__(self) -> str:
        try:
            name = Err(self.code).name
        except ValueError:
            name = "0x%02X" % self.code
        return "%s(state %d, detail 0x%X)" % (name, self.state, self.detail)


# The structs harness_proto.h defines, with the sizes it asserts.
STRUCTS = {PktHdr: 20, Hello: 68, Config: 20, Ack: 4, ImgHdr: 20, Ready: 8,
           Timing: 40, ResultHdr: 16, Det: 24, ErrorInfo: 8}

# Fixed payload sizes of the MCU's replies; RESULT and LOG are variable.
REPLY_SIZES = {Msg.HELLO: Hello.size(), Msg.ACK: Ack.size(),
               Msg.READY: Ready.size(), Msg.ERROR: ErrorInfo.size()}


@dataclass
class Result:
    """A decoded RESULT payload."""
    hdr: ResultHdr
    timing: Timing
    dets: list[Det] = field(default_factory=list)
    features: tuple = ()

    @property
    def truncated(self) -> bool:
        return bool(self.hdr.status & RES_STATUS_TRUNC)

    @property
    def disc_valid(self) -> bool:
        return bool(self.hdr.flags & RES_FLAG_DISC_VALID)

    @property
    def deploy_differs(self) -> bool:
        """The timed (deployed) stage's detections are not the eval
        detections above the deployed floor (protocol section 5.7)."""
        return bool(self.hdr.status & RES_STATUS_DEPLOY_DIFFERS)


def pack_packet(msg_type: int, seq: int, payload: bytes = b"",
                flags: int = 0, version: int = PROTO_VERSION) -> bytes:
    """A complete packet: header with both CRCs, then the payload."""
    if not 0 <= seq <= 0xFFFF:
        raise ValueError("seq out of range: %r" % seq)
    pcrc = crc32(payload) if payload else 0
    head = struct.pack("<HBBHHII", MAGIC, version, msg_type, seq, flags,
                       len(payload), pcrc)
    return head + struct.pack("<I", crc32(head)) + payload


def parse_header(raw: bytes) -> PktHdr:
    """Decode a 20-byte header; WireError if the magic or header CRC is wrong.

    The version is not checked here: the caller decides what to do with a
    packet of another version."""
    hdr = PktHdr.unpack(raw)
    if hdr.magic != MAGIC:
        raise WireError("bad magic 0x%04X" % hdr.magic)
    if crc32(raw[:16]) != hdr.header_crc:
        raise WireError("header CRC mismatch")
    return hdr


def payload_crc_ok(hdr: PktHdr, payload: bytes) -> bool:
    return (crc32(payload) if payload else 0) == hdr.payload_crc


def check_reply_len(msg_type: int, n: int) -> None:
    """WireError if n isn't a possible payload length for this reply type."""
    if msg_type in REPLY_SIZES:
        if n != REPLY_SIZES[msg_type]:
            raise WireError("%s payload is %d bytes, expected %d" %
                            (Msg(msg_type).name, n, REPLY_SIZES[msg_type]))
    elif msg_type == Msg.LOG:
        if not 4 <= n <= 4 + LOG_MAX_TEXT:
            raise WireError("LOG payload is %d bytes" % n)
    elif msg_type == Msg.RESULT:
        if n < RESULT_HDR_SIZE:
            raise WireError("RESULT payload is %d bytes" % n)
    else:
        raise WireError("not an MCU reply type: 0x%02X" % msg_type)


def decode_result(payload: bytes) -> Result:
    """Decode RESULT, checking its length before reading any detection."""
    if len(payload) < RESULT_HDR_SIZE:
        raise WireError("RESULT payload shorter than result_hdr_t")
    rh = ResultHdr.unpack(payload, 0, exact=False)
    want = RESULT_HDR_SIZE + Det.size() * rh.n_det + 4 * rh.n_features
    if len(payload) != want:
        raise WireError("RESULT payload is %d bytes; n_det %d and n_features "
                        "%d need %d" % (len(payload), rh.n_det,
                                        rh.n_features, want))
    timing = Timing.unpack(payload, ResultHdr.size(), exact=False)
    off = RESULT_HDR_SIZE
    dets = [Det.unpack(payload, off + i * Det.size(), exact=False)
            for i in range(rh.n_det)]
    off += Det.size() * rh.n_det
    feats = struct.unpack_from("<%df" % rh.n_features, payload, off)
    return Result(rh, timing, dets, feats)


def encode_result(res: Result) -> bytes:
    """The RESULT payload for res (the inverse of decode_result, for tests)."""
    rh = res.hdr
    if rh.n_det != len(res.dets) or rh.n_features != len(res.features):
        raise WireError("n_det / n_features don't match the lists")
    return (rh.pack() + res.timing.pack() +
            b"".join(d.pack() for d in res.dets) +
            struct.pack("<%df" % len(res.features), *res.features))


def decode_log(payload: bytes) -> tuple[int, str]:
    """(level, text) of a LOG payload."""
    check_reply_len(Msg.LOG, len(payload))
    return payload[0], payload[4:].decode("utf-8", errors="replace")
