"""Shared pieces of the on-board tests (host/hw).

These need a DK running the harness firmware.  Environment:

  TIKU_HW_PORT      serial port of the ST-LINK VCP, e.g. COM7 (tests skip without it)
  TIKU_HW_BAUD      default 921600
  TIKU_HW_MANIFEST  harness_manifest.json of the loaded build; needed by the
                    tests that reload the board
  TIKU_HW_IMAGE     a photo for the detection check (default: the synthetic scene)
  TIKU_HW_NPU_KILL  1 to also run the test that leaves the NPU marked dead

Run from host/:  python -m unittest discover -s hw -v
test_faults needs the debug build (tikuharness build --extra-cflags
"-DHS_DEBUG_STATS=1 -DHS_FAULT_INJECT=1"); without it those tests skip.
"""
from __future__ import annotations

import os
import re
import struct
import time
import unittest
from pathlib import Path

import numpy as np

from tikuharness import board, session, tensor, wire
from tikuharness.config import HostConfig
from tikuharness.transport import Packet, Transport

PORT = os.environ.get("TIKU_HW_PORT")
BAUD = int(os.environ.get("TIKU_HW_BAUD", "921600"))
MANIFEST = os.environ.get("TIKU_HW_MANIFEST")
PHOTO = os.environ.get("TIKU_HW_IMAGE")


def frame(typ, seq, payload=b"", version=wire.PROTO_VERSION, flags=0,
          payload_crc=None, header_crc_xor=0) -> bytes:
    """A request packet, optionally with a deliberately wrong CRC or version."""
    pcrc = (wire.crc32(payload) if payload else 0) if payload_crc is None \
        else payload_crc
    head = struct.pack("<HBBHHII", wire.MAGIC, version, typ, seq, flags,
                       len(payload), pcrc)
    return head + struct.pack("<I", wire.crc32(head) ^ header_crc_xor) + payload


def config(rto_ms=100, floor_eval=0.001, floor_deploy=0.5, iou=0.45,
           max_det=15, flags=wire.CFG_FLAG_PROFILE) -> bytes:
    return wire.Config(floor_eval, floor_deploy, iou, max_det, flags,
                       rto_ms).pack()


def make_scene(w, h) -> np.ndarray:
    """A synthetic RGB scene: gradient, noise and some rectangles."""
    rs = np.random.RandomState(1)
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 255 // w, y * 255 // h, (x + y) * 255 // (w + h)],
                   axis=2).astype(np.int32)
    img += rs.randint(-12, 13, img.shape)
    for _ in range(4):
        x0, y0 = rs.randint(0, w // 2), rs.randint(0, h // 2)
        img[y0:y0 + h // 4, x0:x0 + w // 4] = rs.randint(0, 256, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def load_scene(path, w, h) -> np.ndarray:
    """The image letterboxed into w x h on gray 114."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    r = min(w / im.width, h / im.height)
    nw, nh = max(1, round(im.width * r)), max(1, round(im.height * r))
    out = Image.new("RGB", (w, h), (114, 114, 114))
    out.paste(im.resize((nw, nh), Image.BILINEAR), ((w - nw) // 2, (h - nh) // 2))
    return np.asarray(out, dtype=np.uint8)


def stats_from(pkts) -> dict | None:
    """The counters of the first 'stats:' LOG in pkts, or None."""
    for pk in pkts:
        if pk.type == wire.Msg.LOG and len(pk.payload) >= 4:
            text = pk.payload[4:].decode(errors="replace")
            if text.startswith("stats:"):
                return {k: int(v, 0) for k, v in
                        re.findall(r"(\w+) (0x[0-9a-fA-F]+|\d+)", text[6:])}
    return None


def error_of(pkt: Packet | None):
    """(Err code, detail) of an ERROR packet, else None."""
    if pkt is None or pkt.type != wire.Msg.ERROR or \
            len(pkt.payload) != wire.ErrorInfo.size():
        return None
    e = wire.ErrorInfo.unpack(pkt.payload)
    return e.code, e.detail


def describe(pkt: Packet | None) -> str:
    return "nothing" if pkt is None else pkt.describe()


@unittest.skipUnless(PORT, "set TIKU_HW_PORT to run the on-board tests")
class BoardCase(unittest.TestCase):
    """One port per test class; every test starts from a settled link."""

    @classmethod
    def setUpClass(cls):
        cls.t = Transport.open(PORT, BAUD)
        cls._seq = 100
        cls.t.flush_input()
        time.sleep(0.5)
        cls.t.flush_input()
        pkts = cls.hello_exchange()
        cls.hello = next((wire.Hello.unpack(p.payload) for p in pkts
                          if p.type == wire.Msg.HELLO), None)
        if cls.hello is None:
            cls.t.close()
            raise unittest.SkipTest("no HELLO: is the harness loaded?")
        cls.debug_stats = stats_from(pkts) is not None
        cls.tensor_bytes = cls.make_tensor()

    @classmethod
    def tearDownClass(cls):
        cls.t.close()

    @classmethod
    def make_tensor(cls) -> bytes:
        h = cls.hello
        rgb = load_scene(PHOTO, h.in_width, h.in_height) if PHOTO \
            else make_scene(h.in_width, h.in_height)
        table = tensor.quant_table(h.in_scale, h.in_zero_point)
        return tensor.to_wire(rgb, "HWC", table)

    @classmethod
    def seq(cls) -> int:
        cls._seq = cls._seq % wire.SEQ_MAX + 1
        return cls._seq

    @classmethod
    def hello_exchange(cls, window=0.5) -> list[Packet]:
        s = cls.seq()
        cls.t.send(frame(wire.Msg.HELLO_REQ, s))
        return cls.collect(window)

    @classmethod
    def collect(cls, window) -> list[Packet]:
        pkts = []
        while (p := cls.t.recv(window)) is not None:
            pkts.append(p)
        return pkts

    def setUp(self):
        self.t.flush_input()
        self.t.wait_quiet(0.3, limit=5.0)
        self.configure()

    # --- request helpers ------------------------------------------------

    def send(self, typ, payload=b"", **kw) -> int:
        s = self.seq()
        self.t.send(frame(typ, s, payload, **kw))
        return s

    def configure(self, rto=100, flags=wire.CFG_FLAG_PROFILE, floor_eval=0.3,
                  floor_deploy=0.5) -> bool:
        s = self.send(wire.Msg.CONFIG, config(
            rto_ms=rto, floor_eval=floor_eval, floor_deploy=floor_deploy,
            max_det=self.hello.max_det, flags=flags))
        return self.is_ack(self.t.recv(1.0), s, wire.Msg.CONFIG)

    def image_hdr(self, tensor_bytes, crc=None, width=None, channels=3, fmt=1,
                  reserved=0, image_id=None):
        """Send IMAGE_HDR; returns (seq, image_id)."""
        h = self.hello
        type(self)._image_id = getattr(type(self), "_image_id", 1000) + 1
        iid = image_id or self._image_id
        s = self.send(wire.Msg.IMAGE_HDR, wire.ImgHdr(
            iid, width or h.in_width, h.in_height, channels, fmt, reserved,
            len(tensor_bytes),
            wire.crc32(tensor_bytes) if crc is None else crc).pack())
        return s, iid

    def run_image(self, tensor_bytes, extra=b"", crc=None, timeout=12.0):
        """IMAGE_HDR, READY, tensor -> (seq, image_id, next packet, seconds,
        why) where why is non-empty if READY didn't come."""
        s, iid = self.image_hdr(tensor_bytes, crc=crc)
        rdy = self.t.recv(1.0)
        if not (rdy and rdy.type == wire.Msg.READY and rdy.seq == s and
                wire.Ready.unpack(rdy.payload) == wire.Ready(iid, len(tensor_bytes))):
            return s, iid, rdy, 0.0, "no READY: " + describe(rdy)
        t0 = time.monotonic()
        self.t.send_tensor(tensor_bytes + extra)
        pkt = self.t.recv(timeout)
        return s, iid, pkt, time.monotonic() - t0, ""

    # --- predicates -----------------------------------------------------

    def is_ack(self, pkt, seq, acked) -> bool:
        return (pkt is not None and pkt.type == wire.Msg.ACK and pkt.seq == seq
                and len(pkt.payload) == wire.Ack.size()
                and wire.Ack.unpack(pkt.payload).acked_type == acked)

    def is_hello(self, pkt, seq) -> bool:
        return (pkt is not None and pkt.type == wire.Msg.HELLO and
                pkt.seq == seq and not pkt.flags & wire.HDR_FLAG_BOOT and
                len(pkt.payload) == wire.Hello.size())

    def assertError(self, pkt, err, seq=None, detail=None):
        got = error_of(pkt)
        self.assertIsNotNone(got, "expected ERROR(%s), got %s" %
                             (err.name, describe(pkt)))
        self.assertEqual(got[0], err, "got %s" % describe(pkt))
        if seq is not None:
            self.assertEqual(pkt.seq, seq, describe(pkt))
        if detail is not None:
            self.assertEqual(got[1], detail, describe(pkt))

    def assertHello(self, pkt, seq):
        self.assertTrue(self.is_hello(pkt, seq),
                        "expected HELLO seq %d, got %s" % (seq, describe(pkt)))

    def assertResult(self, pkt, seq=None, why=""):
        self.assertTrue(pkt is not None and pkt.type == wire.Msg.RESULT and
                        (seq is None or pkt.seq == seq),
                        why or describe(pkt))
        return wire.decode_result(pkt.payload)


def default_manifest() -> dict | None:
    if not MANIFEST:
        return None
    return board.read_manifest(MANIFEST)
