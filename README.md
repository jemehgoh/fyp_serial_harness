# tikuharness: host side of the STM32N6 serial harness

Python package for the host PC end of the serial harness protocol
(`harness_protocol.md` in tikuOS, protocol version 2). It talks to the
STM32N6570-DK running the harness build (`apps/stm32n6/stm32n6570_dk_harness.c`).
The package sends int8 planar tensors and receives detections and per-region
cycle counts.

This repo is cloned into `host/` inside the tikuOS checkout and versioned
separately; tikuOS ignores the folder. It doesn't depend on the tikuOS
Makefile. Its scripts call the existing build line and the programmer CLI.
Its only other link to tikuOS is `apps/stm32n6/harness_proto.h`, which
`tests/test_layout.py` checks the codec against.

## Scope

`tikuharness` covers the protocol: the codec, the transport, the session with
the recovery rules, board control, timing reduction and the results log. The
evaluation run (testcases, COCO mapping, AP, reports) belongs to the caller,
which imports this package.

| Module | What it does | Protocol section |
|---|---|---|
| `wire.py` | Structs, constants, CRC, packet packing, RESULT decoding | 2, 4, 5, App. A/B |
| `transport.py` | Serial port, magic sync, CRC-checked packet reader | 3, 7.3 |
| `session.py` | Connect and compatibility checks, CONFIG, one image, recovery | 9.1–9.4 |
| `board.py` | Runs `scripts/*.sh`; reads the model input from `network_c_info.json`; writes the build manifest | — |
| `tensor.py` | NHWC/CHW → planar int8, the uint8 quantisation table, `.npz` header peek | 6 |
| `timing.py` | Cycles → µs minus overhead, reference-timer cross-check, IRQ flags | 8.2 |
| `codec.py`, `records.py` | Wire ↔ protobuf, the `results.pb` log with resume | 9.5, App. C |

## Setup

```
cd host
pip install -e .            # add [images] for PNG/JPEG input
copy harness.toml.example harness.toml     # then set port and paths
python -m unittest discover -s tests
```

`tests/test_layout.py` compiles `harness_proto.h` against the codec's
offsets with `arm-none-eabi-gcc -fsyntax-only` (from STM32CubeCLT). It is
skipped if the compiler or the header is missing. Set `TIKU_ROOT` if `host/`
isn't inside the tikuOS checkout.

`src/tikuharness/pb/harness_pb2.py` is generated and committed. After you
change `proto/harness.proto`, run `pip install -e .[dev]` and then
`python scripts/gen_proto.py`.

## Board scripts

`scripts/build.sh`, `load.sh` and `reset.sh` run in an MSYS2 MINGW64 login
shell, because make is only on PATH there. `board.Board` calls them with an
argument list and never through PowerShell, which strips embedded quotes.

- **Build** (`tikuharness build --c-info … --model-blob … [--max-det N]`)
  builds `main.signed.bin` with `HS_MODEL_CRC` set to the CRC-32 of the model
  blob, and with `HS_MAX_DET` set if `--max-det` is given. It writes
  `build/model_<crc>/harness_manifest.json`, which contains `model_crc`, the
  input W/H/scale/zero point (from `network_c_info.json`), `max_det`,
  `n_features` and the required `build_flags`. `session.Expect.from_manifest`
  turns the manifest into the HELLO checks. `fw_git_sha` is not checked.
  Changing the flags causes a full rebuild of about 2.5 min.
- **Load** (`tikuharness load --manifest …`) loads the firmware only: it
  resets the board over SWD into the boot ROM, then downloads and starts the
  image over USB DFU. DFU needs the USB1 cable and the boot switches in the
  DFU position (with dev boot no DFU device appears and `load.sh` stops with
  status 3).
- **Load model** (`tikuharness load-model network_rel.bin`) is a separate
  step, never part of `load`. It writes the model to the NOR slot and verifies
  it (about 40 s). It first resets the board into the boot ROM, because the
  external loader can't write while the harness is running. It's needed only
  when the model changes, since the model survives resets. Afterwards the
  harness is gone and the board usually needs a **power-cycle** before DFU
  works again, so run `load` after that.

  Tested 2026-12-09: after a power-cycle `load-model` wrote the model and
  verified it (34 s; a NOR readback matched the file's CRC). After it, `load`
  found no DFU device in 30 s, on two tries, so a power-cycle is needed
  before `load`, as said above.

  **Known problem:** the external loader failed every read and erase while
  the boot ROM's USB DFU device was present (the state right after a
  successful `load`). So run `load-model` from a power-cycled board, not
  straight after `load`. The cause isn't understood.
- **Reset** (`tikuharness reset`) does an SWD reset.

**The firmware doesn't survive a reset.** It runs from RAM, so any reset
leaves the board in DFU mode without the harness. To the session, "reset the
board" (§9.4) therefore means `Board.reload()`, which runs the full load
again (about 45 s, measured) and then waits for the boot HELLO. The model in NOR
survives a reset.

Never send a serial break: the ST-LINK resets the board on a break.

## Using it from a run script

```python
from tikuharness import board, session, tensor, wire, codec, records, timing
from tikuharness.config import HostConfig
from tikuharness.transport import Transport

cfg = HostConfig.load()
b = board.Board(cfg, log_path="logs/model.log")
m = b.build(c_info, model_blob, max_det=100)
b.load()
s = session.Session(Transport.open(cfg.port, cfg.baud), reload=b.reload)
hello = s.connect(session.Expect.from_manifest(m))      # raises Incompatible
s.configure(wire.Config.make(0.001, 0.5, 0.45, 100, profile=True))
table = tensor.quant_table(hello.in_scale, hello.in_zero_point)   # x = p for the COCO model
out = s.run_image_recovering(image_id, tensor.to_wire(sample, "HWC", table))
```

`run_image_recovering` returns an `ImageOutcome`, which holds either a result
or a failure reason. It raises `AbortRun` on host bugs (`BAD_SHAPE`,
`BAD_FORMAT`, `BAD_LEN`, `BAD_CONFIG`, …) or when the board can't be
recovered.

## Board tests (`hw/`)

These need a DK with the harness firmware. They are the cases of tikuOS
`tools/harness_probe.py` (r3, r5, r6), rewritten on this package, plus tests
of the session's retry paths. They skip unless `TIKU_HW_PORT` is set.

```
set TIKU_HW_PORT=COM7
set TIKU_HW_MANIFEST=build\model_44ea2eca\harness_manifest.json
set PYTHONPATH=src
python -m unittest discover -s hw -v
```

| File | Build | Covers |
|---|---|---|
| `test_idle.py` | normal | framing, CRC and version errors, `CONFIG` validation, receive timeout (r3) |
| `test_images.py` | normal | full image, profiling off, aborts, corrupted tensor, rejected headers, soak (r5) |
| `test_session.py` | normal | `TENSOR_CRC` and `RX_TIMEOUT` retried, retries running out, host-bug abort, resync, wrong-seq drop, manifest check |
| `test_faults.py` | **debug** | baud mismatch, receiver overrun, injected DMA faults (r6); `INTERNAL` error → reload → retry |

The debug build is
`tikuharness build … --extra-cflags "-DHS_DEBUG_STATS=1 -DHS_FAULT_INJECT=1" --out build/debug`
(a full rebuild, then `load --manifest build/debug/harness_manifest.json`).
On a normal build the fault tests skip. `TIKU_HW_NPU_KILL=1` also runs the
test that leaves the NPU marked dead; reload afterwards. `TIKU_HW_IMAGE` takes
a photo, so `test_images` can check that detections come back.

Last run (2026-12-09): 11 + 9 + 7 + 9 tests pass (one skipped without
`TIKU_HW_NPU_KILL`; it also passed on its own).

## Not done yet

- The results log has been tested on files only, not in a real run.
- `Session` doesn't yet handle a boot `HELLO` that arrives in the middle of an
  image on the board: that path (`BoardRebooted`) is untested.
- `HELLO.npu_hz` is 0 and `cpu_hz` reads about 150 MHz: firmware issues, not
  host issues.
- `HELLO.model_crc` is the compiled-in `HS_MODEL_CRC`, not a CRC of the blob
  actually in NOR. It shows which model the build was made for, not what was
  flashed.
