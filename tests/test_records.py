import tempfile
import unittest
from pathlib import Path

from tikuharness import codec, records, wire
from tikuharness.pb import harness_pb2 as pb


def header(model_crc=0x1234):
    h = wire.Hello(b"\0" * 20, model_crc, 5, 1, 1, 192, 192, 3, 1, 15, 1.0,
                   -128, 40, 20, 20, 56, 24, 0, 5)
    c = wire.Config.make(0.001, 0.5, 0.45, 15)
    return pb.RunHeader(hello=codec.hello_to_pb(h), config=codec.config_to_pb(c),
                        run_id="t")


def record(row, image_id):
    t = wire.Timing(1, 1, (1, 2, 0, 0, 0), 0, 0, 0, 3)
    r = wire.Result(wire.ResultHdr(image_id, 0, 1, 0, 0, 0.0), t,
                    [wire.Det(1, 2, 3, 4, 0.5, 7)])
    return pb.ImageRecord(row=row, image_id=image_id, result=codec.result_to_pb(r))


class RecordsTest(unittest.TestCase):
    def test_append_resume_and_truncated_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "results.pb"
            with records.RecordLog(p).open(header()) as log:
                log.append(record(0, 139))
                log.append(record(1, 285))
            with open(p, "ab") as f:            # a record cut short by a crash
                f.write(b"\x40\x01\x02")
            with records.RecordLog(p).open(header()) as log:
                self.assertTrue(log.is_done(0, 139) and log.is_done(1, 285))
                self.assertFalse(log.is_done(2, 632))
                log.append(record(2, 632))
            hdr, recs = records.read_records(p)
            self.assertEqual([r.image_id for r in recs], [139, 285, 632])
            self.assertEqual(recs[0].result.dets[0].cls, 7)
            # float32 on the wire and in the log: compare the packed bytes
            self.assertEqual(codec.config_from_pb(hdr.config).pack(),
                             wire.Config.make(0.001, 0.5, 0.45, 15).pack())

    def test_resume_refuses_another_model(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "results.pb"
            records.RecordLog(p).open(header()).close()
            with self.assertRaises(records.RecordLogError):
                records.RecordLog(p).open(header(model_crc=0x9999))


if __name__ == "__main__":
    unittest.main()
