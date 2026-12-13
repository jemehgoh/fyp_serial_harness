import struct
import unittest

from tikuharness import wire


class WireTest(unittest.TestCase):
    def test_crc_check_value(self):
        self.assertEqual(wire.crc32(b"123456789"), 0xCBF43926)

    def test_struct_sizes(self):
        for cls, size in wire.STRUCTS.items():
            self.assertEqual(cls.size(), size, cls.C_NAME)
        self.assertEqual(wire.RESULT_HDR_SIZE,
                         wire.ResultHdr.size() + wire.Timing.size())

    def test_hello_req_example(self):
        # harness_protocol.md, Appendix B
        want = bytes.fromhex("544B0301000000000000000000000000" "6BEE2B45")
        self.assertEqual(wire.pack_packet(wire.Msg.HELLO_REQ, 0), want)

    def test_header_round_trip_and_crc(self):
        pkt = wire.pack_packet(wire.Msg.CONFIG, 7, b"x" * 20)
        hdr = wire.parse_header(pkt[:20])
        self.assertEqual((hdr.version, hdr.type, hdr.seq, hdr.payload_len),
                         (wire.PROTO_VERSION, wire.Msg.CONFIG, 7, 20))
        self.assertTrue(wire.payload_crc_ok(hdr, pkt[20:]))
        bad = bytearray(pkt[:20])
        bad[8] ^= 1
        with self.assertRaises(wire.WireError):
            wire.parse_header(bytes(bad))

    def test_hello_round_trip(self):
        h = wire.Hello(b"\x01" * 20, 0x44EA5DCA, 0b1101, 800_000_000,
                       1_000_000_000, 192, 192, 3, 1, 15, 1.0, -128, 42,
                       20, 20, 56, 24, 0, 5)
        self.assertEqual(wire.Hello.unpack(h.pack()), h)
        self.assertEqual(h.tensor_len, 110_592)
        self.assertTrue(h.irq_counted)

    def test_result_round_trip(self):
        t = wire.Timing(800_000_000, 1_000_000_000, (1, 2, 3, 4, 0), 100,
                        500_000, 0, 0b111)
        dets = [wire.Det(1.0, 2.0, 30.0, 40.0, 0.5, 39),
                wire.Det(5.0, 6.0, 7.0, 8.0, 0.25, 0)]
        res = wire.Result(wire.ResultHdr(9, 1, 2, 3, 1, 0.75), t, dets,
                          (0.5, 1.5, -2.0))
        payload = wire.encode_result(res)
        self.assertEqual(len(payload), 56 + 2 * 24 + 3 * 4)
        back = wire.decode_result(payload)
        self.assertEqual(back, res)
        self.assertTrue(back.truncated and back.disc_valid)

    def test_result_length_checked_first(self):
        t = wire.Timing(1, 1, (0,) * 5, 0, 0, 0, 0)
        payload = wire.ResultHdr(1, 0, 3, 0, 0, 0.0).pack() + t.pack()
        with self.assertRaises(wire.WireError):     # claims 3 dets, has none
            wire.decode_result(payload)
        with self.assertRaises(wire.WireError):
            wire.decode_result(payload[:40])

    def test_config_flags(self):
        c = wire.Config.make(0.001, 0.5, 0.45, 100, features=True)
        self.assertEqual(c.flags, wire.CFG_FLAG_PROFILE | wire.CFG_FLAG_FEATURES)
        self.assertEqual(c.rx_timeout_s, 0.1)
        self.assertEqual(struct.unpack("<fffHHI", c.pack())[3], 100)

    def test_reply_lengths(self):
        wire.check_reply_len(wire.Msg.ACK, 4)
        for typ, n in ((wire.Msg.ACK, 5), (wire.Msg.LOG, 3),
                       (wire.Msg.LOG, 245), (wire.Msg.RESULT, 55)):
            with self.assertRaises(wire.WireError):
                wire.check_reply_len(typ, n)

    def test_status_bits(self):
        t = wire.Timing(1, 1, (0,) * 5, 0, 0, 0, 0)
        for status, trunc, differs in ((0, False, False), (1, True, False),
                                       (2, False, True), (3, True, True)):
            r = wire.Result(wire.ResultHdr(1, status, 0, 0, 0, 0.0), t)
            self.assertEqual((r.truncated, r.deploy_differs), (trunc, differs))

    def test_decode_log(self):
        self.assertEqual(wire.decode_log(b"\x01\x00\x00\x00hi"), (1, "hi"))


if __name__ == "__main__":
    unittest.main()
