"""Check wire.py against apps/stm32n6/harness_proto.h, the protocol's single
source of truth (harness_protocol.md section 10).

Writes a C file of _Static_asserts, one per struct size and field offset as
wire.py computes them, and compiles it with the firmware's own compiler
(arm-none-eabi-gcc, -fsyntax-only).  Skipped when the compiler or the header
can't be found; set TIKU_ROOT if host/ isn't inside the tikuOS checkout, and
CC to use another compiler.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tikuharness import board, wire

HOST = Path(__file__).resolve().parents[1]
TIKU_ROOT = Path(os.environ.get("TIKU_ROOT", HOST.parent))
HEADER = TIKU_ROOT / "apps" / "stm32n6" / "harness_proto.h"
CC = os.environ.get("CC") or shutil.which("arm-none-eabi-gcc")

CONSTANTS = {"PROTO_MAGIC": wire.MAGIC, "PROTO_VERSION": wire.PROTO_VERSION,
             "SEQ_UNSOLICITED": wire.SEQ_UNSOLICITED,
             "MAX_CTRL_PAYLOAD": wire.MAX_CTRL_PAYLOAD,
             "FMT_INT8_RGB_PLANAR": wire.FMT_INT8_RGB_PLANAR,
             "PROF_N_REGIONS": wire.PROF_N_REGIONS,
             "HDR_FLAG_BOOT": wire.HDR_FLAG_BOOT,
             "CFG_FLAG_PROFILE": wire.CFG_FLAG_PROFILE,
             "CFG_FLAG_FEATURES": wire.CFG_FLAG_FEATURES,
             "CFG_FLAG_DISC": wire.CFG_FLAG_DISC,
             "RES_STATUS_TRUNC": wire.RES_STATUS_TRUNC,
             "RES_STATUS_DEPLOY_DIFFERS": wire.RES_STATUS_DEPLOY_DIFFERS,
             "RES_FLAG_DISC_VALID": wire.RES_FLAG_DISC_VALID,
             "BUILD_FLAG_PROFILING": wire.BUILD_FLAG_PROFILING,
             "BUILD_FLAG_DISC": wire.BUILD_FLAG_DISC,
             "BUILD_FLAG_HARNESS": wire.BUILD_FLAG_HARNESS,
             "BUILD_FLAG_IRQ_COUNTED": wire.BUILD_FLAG_IRQ_COUNTED}


def c_source() -> str:
    lines = ['#include <stddef.h>', '#include "harness_proto.h"',
             '#include "edge_postprocess.h"',
             '#define CHECK(e, m) _Static_assert(e, m)']
    for cls, size in wire.STRUCTS.items():
        if cls is wire.ResultHdr:
            continue
        lines.append('CHECK(sizeof(%s) == %d, "sizeof %s");' %
                     (cls.C_NAME, cls.size(), cls.C_NAME))
    # edge_postprocess.h: the row count of the decoder's head, per input side
    for size in range(32, 641, 32):
        lines.append('CHECK(EDGE_PP_ROWS_FOR(%d) == %d, "EDGE_PP_ROWS_FOR(%d)");'
                     % (size, board.edge_pp_rows(size), size))
    lines.append('CHECK(EDGE_PP_SIZE_OK(192) && EDGE_PP_SIZE_OK(320), "ok");')
    lines.append('CHECK(!EDGE_PP_SIZE_OK(0) && !EDGE_PP_SIZE_OK(200) && '
                 '!EDGE_PP_SIZE_OK(16), "bad");')
    for cls in wire.STRUCTS:
        for name, off in cls.offsets().items():
            lines.append('CHECK(offsetof(%s, %s) == %d, "%s.%s");' %
                         (cls.C_NAME, name, off, cls.C_NAME, name))
    lines.append('CHECK(sizeof(result_hdr_t) == %d, "sizeof result_hdr_t");'
                 % wire.RESULT_HDR_SIZE)
    lines.append('CHECK(offsetof(result_hdr_t, timing) == %d, "timing");'
                 % wire.ResultHdr.size())
    for k, v in CONSTANTS.items():
        lines.append('CHECK(%s == %du, "%s");' % (k, v, k))
    for e in wire.Msg:
        lines.append('CHECK(MSG_%s == %d, "MSG_%s");' % (e.name, e.value, e.name))
    for e in wire.Err:
        lines.append('CHECK(ERR_%s == %d, "ERR_%s");' % (e.name, e.value, e.name))
    for e in wire.State:
        lines.append('CHECK(ST_%s == %d, "ST_%s");' % (e.name, e.value, e.name))
    return "\n".join(lines) + "\n"


@unittest.skipUnless(CC, "no C compiler (arm-none-eabi-gcc or $CC)")
@unittest.skipUnless(HEADER.exists(), "no %s" % HEADER)
class LayoutTest(unittest.TestCase):
    def test_c_header_matches_codec(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "layout_check.c"
            src.write_text(c_source())
            r = subprocess.run([CC, "-std=c11", "-fsyntax-only",
                                "-I", str(HEADER.parent), str(src)],
                               capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
