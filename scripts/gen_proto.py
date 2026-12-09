#!/usr/bin/env python3
"""Regenerate src/tikuharness/pb/harness_pb2.py from proto/harness.proto.

Needs grpcio-tools (pip install -e .[dev]).  Pinned to 1.62.x: its protoc 25
writes code that also runs on protobuf 3.20, while later versions add a
runtime version check that needs protobuf 5 or later.
"""
import sys
from pathlib import Path

from grpc_tools import protoc

root = Path(__file__).resolve().parents[1]
out = root / "src" / "tikuharness" / "pb"
rc = protoc.main(["protoc", "-I", str(root / "proto"),
                  "--python_out=" + str(out), str(root / "proto" / "harness.proto")])
sys.exit(rc)
