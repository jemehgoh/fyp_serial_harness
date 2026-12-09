"""Byte transport: the ST-LINK virtual COM port, packet framing and sync.

Finds packets in the byte stream the way the MCU does (harness_protocol.md
7.3): scan for the magic number, then check the header CRC before trusting
payload_len, then the payload CRC.  Bytes that don't start a valid packet,
such as the 115200-baud boot text, are counted and dropped.

Never call send_break() on this port: the ST-LINK resets the board on a
break, and the RAM-loaded harness image is then gone.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import wire

# A sanity cap on payload_len once the header CRC has passed.
MAX_REPLY_PAYLOAD = 1 << 20
DEFAULT_BAUD = 921600


@dataclass
class Packet:
    hdr: wire.PktHdr
    payload: bytes

    @property
    def type(self) -> int:
        return self.hdr.type

    @property
    def seq(self) -> int:
        return self.hdr.seq

    @property
    def flags(self) -> int:
        return self.hdr.flags

    def describe(self) -> str:
        try:
            name = wire.Msg(self.type).name
        except ValueError:
            name = "0x%02X" % self.type
        extra = ""
        if self.type == wire.Msg.ERROR and len(self.payload) == wire.ErrorInfo.size():
            extra = " " + str(wire.ErrorInfo.unpack(self.payload))
        return "%s seq 0x%04X flags 0x%X len %d%s" % (
            name, self.seq, self.flags, len(self.payload), extra)


@dataclass
class Stats:
    skipped: int = 0            # bytes discarded while looking for a magic
    bad_hdr: int = 0            # header CRC failures
    bad_payload: int = 0        # payload CRC failures
    extra: dict = field(default_factory=dict)


class Transport:
    """Packet I/O over a pyserial port (or anything with read/write/flush)."""

    def __init__(self, port):
        self.port = port
        self.stats = Stats()
        self._pending = bytearray()     # bytes pushed back for rescanning

    @classmethod
    def open(cls, name: str, baud: int = DEFAULT_BAUD) -> "Transport":
        import serial
        port = serial.Serial()
        port.port = name
        port.baudrate = baud
        port.timeout = 0.05
        port.write_timeout = 30.0
        # The ST-LINK VCP stays silent unless DTR and RTS are asserted.
        port.dtr = True
        port.rts = True
        port.open()
        return cls(port)

    def close(self) -> None:
        self.port.close()

    # --- sending --------------------------------------------------------

    def send(self, data: bytes) -> None:
        self.port.write(data)
        self.port.flush()

    def send_packet(self, msg_type: int, seq: int, payload: bytes = b"") -> None:
        self.send(wire.pack_packet(msg_type, seq, payload))

    def send_tensor(self, tensor: bytes, chunk: int = 4096) -> None:
        """The raw tensor, in one go (section 9.3 rule 2)."""
        view = memoryview(tensor)
        for i in range(0, len(view), chunk):
            self.port.write(view[i:i + chunk])
        self.port.flush()

    # --- receiving ------------------------------------------------------

    def flush_input(self) -> None:
        self._pending.clear()
        self.port.reset_input_buffer()

    def wait_quiet(self, quiet: float, limit: float) -> bool:
        """Discard input until none arrives for quiet seconds.

        False if limit seconds pass first (the board keeps talking)."""
        self._pending.clear()
        end = time.monotonic() + limit
        last = time.monotonic()
        while time.monotonic() < end:
            got = self.port.read(4096)
            now = time.monotonic()
            if got:
                last = now
            elif now - last >= quiet:
                return True
        return False

    def _read(self, n: int, deadline: float) -> bytes:
        out = bytearray()
        if self._pending:
            take = self._pending[:n]
            del self._pending[:n]
            out += take
        while len(out) < n:
            if time.monotonic() > deadline:
                # Keep what was read for the next call.
                self._pending[:0] = out
                raise TimeoutError
            out += self.port.read(n - len(out))
        return bytes(out)

    def recv(self, timeout: float) -> Packet | None:
        """The next packet with valid CRCs, or None after timeout seconds."""
        deadline = time.monotonic() + timeout
        try:
            return self._next_packet(deadline)
        except TimeoutError:
            return None

    def _next_packet(self, deadline: float) -> Packet:
        while True:
            b = self._read(1, deadline)
            if b != wire.MAGIC_BYTES[:1]:
                self.stats.skipped += 1
                continue
            b = self._read(1, deadline)
            if b != wire.MAGIC_BYTES[1:]:
                self.stats.skipped += 1
                self._pending[:0] = b       # it may start the next magic
                continue
            raw = wire.MAGIC_BYTES + self._read(wire.PktHdr.size() - 2, deadline)
            try:
                hdr = wire.parse_header(raw)
            except wire.WireError:
                # Not a real header: rescan from the byte after this magic,
                # in case a real packet starts inside these 20 bytes.
                self.stats.bad_hdr += 1
                self._pending[:0] = raw[1:]
                continue
            if hdr.payload_len > MAX_REPLY_PAYLOAD:
                self.stats.bad_hdr += 1
                continue
            payload = self._read(hdr.payload_len, deadline)
            if not wire.payload_crc_ok(hdr, payload):
                self.stats.bad_payload += 1
                continue
            return Packet(hdr, payload)
