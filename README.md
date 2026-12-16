# tikuharness: host side of the STM32N6 serial harness

Python package for the host PC end of the serial harness protocol
(`harness_protocol.md` in tikuOS, protocol version 3). It talks to the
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

## Image runs (`tikuharness.evalrun`)

For an evaluation run over a testcase folder (COCO val2017 inputs already
preprocessed into an `.npz`). Install with `pip install -e .[eval]`.

| Module | What it does |
|---|---|
| `dataset.py` | `Testcase`: rows joined from `testcase_index.csv`, `transform_params.csv` and `image_manifest.csv`; the inputs memory-mapped from the `.npz`; `wire_tensor(row)` gives the planar int8 bytes to send; `stratified_sample(per_bin, seed)` with weights; `check_against_hello` |
| `geometry.py` | model-input ↔ original-image box maps (scale and pad), COCO category table, device detections → COCO result dicts |
| `npz.py` | memory map of one array of an uncompressed `.npz` (needs `np.savez`, not `savez_compressed`) |
| `selfcheck.py` | padding check against the real tensors, and the ground-truth round trip through COCOeval |

The inputs are sent unchanged: the testcase's int8 values are `p − 128`
(pad 114 is stored as −14), which is the input quantisation of the deployed
model (scale 1.0, zero point −128). `check_against_hello` refuses a board
whose model has a different input size or quantisation. `off_x/off_y` (a crop
offset) must be 0 for now; nonzero is refused.

```
set TIKU_EVAL_ROOT=C:/Users/jerem/Downloads/work
tikuharness check-data --testcase 192_fit_int8      # no board needed
tikuharness sample --testcase 192_fit_int8 --per-bin 40 --seed 1 --out build/sample_192_n40_s1.csv
```

`check-data` on `192_fit_int8` (2026-12-09): all 5,000 rows have the pad value
outside the image rectangle and none have an all-pad image area; the
ground-truth boxes mapped to model space, through float32 and back, score
AP 1.000 over 36,335 boxes. The sample file lists `row_index, image_id, bin,
weight`; weight is bin size over rows taken, to re-weight overall numbers (a
stratified sample isn't representative on its own; per-bin numbers don't need
it). The default of 40 per bin is 200 images, about 4.3 min on the board.

`refdecode.py` is a host copy of the firmware decoder (flat grid, per-class
NMS) with the candidate cap as a parameter. It is the reference for checking
the board against the onnxruntime model on the same tensors.

### Settings for a run (settled 2026-12-10, protocol 3)

- **One pass gives both accuracy and latency.** The firmware post-processes
  twice. A timed deployed stage decodes and runs NMS at the deployed floor
  (0.5), keeping at most 16 boxes, as the live edge app does; `REGION_NMS`
  times only that. An untimed eval stage then decodes at the eval floor
  (0.001), and its detections are the ones returned. Before protocol 3 the
  single timed call ran at the eval floor, which inflated the NMS region 5 to
  10 times, so accuracy and latency needed two passes.
- **CONFIG:** `Config.make(0.001, 0.5, 0.65, 100, profile=True)`: eval floor
  0.001, deployed floor 0.5, NMS IoU 0.65 (also the firmware default and the
  value in the model's `decode_config.yaml`), `max_det` 100. `run` sends it.
- **Build:** `tikuharness build … --max-det 100 --out build/maxdet100`. It
  adds `-DHS_MAX_DET=100 -DEDGE_PP_MAX_OUT=101` and always
  `-DEDGE_PP_MAX_CAND=<rows>` (one candidate slot per output row of the model: 756 at 192, 1344 at 256, 2100 at 320). The deployed
  cap `HS_DEPLOY_MAX_OUT` stays 16 whatever `max_det` is.
- **Model header.** `build` first rewrites `arch/stm32n6/tiku_n6_model_manifest.h` (generated, git-ignored) from the model blob, with `tools/npu/stm32n6_relpack.py`'s own validator and writer. The firmware checks the NOR model against that header, so a stale one makes model setup fail (-10). An unchanged header is not touched; the build manifest records `model_header_rewritten`. A blob the packer rejects (wrong runtime, too much external RAM) stops the build.
- **Why the candidate buffer holds every row.** The deployed list must be the
  start of the eval list, so the host can derive it instead of receiving it.
  With the default buffer of 128, a full buffer replaces its weakest entry,
  which reorders equal scores, and the firmware's `DEPLOY_DIFFERS` check
  fired on 29 of 200 images (a Python port of the firmware logic on the
  onnxruntime outputs gave 28; with a buffer of 256 it gives 12, with 756 it
  gives 0). With 756 it was 0 of 200 on the board. It also removes the small
  AP cost of the cap (0.0002 AP on onnxruntime outputs). The eval stage is
  untimed, so the larger sort costs no measured latency.
- **Board against onnxruntime (192, 200-image stratified sample):** AP 0.1743
  on the board with the 128 buffer, 0.1796 for ONNX plus the host decoder: a
  gap of 0.5 AP points, inside the ±1 point tolerance. Per bin the gap goes
  both ways, so it looks like NPU-versus-QDQ arithmetic, not a decoder bug.
  Matched detections have board scores about +0.05 higher.

### Running a sample

```
set TIKU_EVAL_ROOT=C:/Users/jerem/Downloads/work
tikuharness sample --testcase 192_fit_int8 --per-bin 40 --seed 1 --out build/sample_192_n40_s1.csv

tikuharness run --testcase 192_fit_int8 --sample build/sample_192_n40_s1.csv ^
    --manifest build/maxdet100/harness_manifest.json --out build/run_final_192

tikuharness score --testcase 192_fit_int8 --results build/run_final_192/results.pb --sample build/sample_192_n40_s1.csv
```

`run` sends each image, appends one `ImageRecord` to `results.pb` (flushed per
image) and scores at the end. It is resumable: after an interrupt or a crash,
rerun the same command and finished images are skipped; images that failed are
tried again, and the log refuses to resume with a different model, CONFIG or
protocol version. If the board isn't running the firmware, `run` reloads it
(about 45 s) before starting. Outputs in the `--out` folder: `results.pb`,
`report.md` (accuracy overall and per count bin, latency per region and bin,
flags), `timing.csv`, `failed_samples.csv`, `detections.json` (COCO results in
original-image coordinates). `score` re-scores a log without the board.
`score.deployed_detections(result, floor)` gives the deployed list of an
image (the returned detections above the deployed floor, at most 16).

First one-pass run (192 model, 200-image stratified sample, 2026-12-10):
0 failures, 0 retries, 0 flagged samples, 0 of 200 images with
`DEPLOY_DIFFERS`. A run interrupted after 14 images resumed and skipped them
(on the earlier two-pass firmware).

| bin (images in the full set) | AP | AP50 | NMS µs (deployed stage) | NMS µs before protocol 3, floor 0.001 |
|---|---|---|---|---|
| 0 (48) | – | – | 235 | 1113 |
| 1 (593) | 0.520 | 0.708 | 276 | 1411 |
| 2–5 (2176) | 0.315 | 0.512 | 333 | 2095 |
| 6–15 (1541) | 0.156 | 0.271 | 431 | 4164 |
| 16+ (642) | 0.096 | 0.189 | 620 | 5777 |

The NPU region is 58.89 ms in every bin. AP per bin is valid on its own; the
sample's overall AP (0.174) is not the dataset's, because the sample
over-weights the rare bins (the full 5,000-image run gives the true figure).
The NMS column equals what the earlier separate latency pass at floor 0.5
measured, to the microsecond.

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
- **NPU memory layout** (`build` and `build-bench`). The firmware places a
  model's working RAM and external activation RAM at bind time, but the PSRAM
  areas it can use are sized by make variables. The harness reads what the
  blob needs (`exec_ram_xip`, `ext_ram_bytes`, through the tikuOS packer) and
  always sets `TIKU_NPU_EXEC_PSRAM=1`, plus `TIKU_NPU_EXT_PSRAM=1` with
  `TIKU_HSPI_NPU_EXT_BYTES` (3 MB) when the model has external RAM. External
  RAM can only go in that ext part: the NPU SRAM reservation starts with the
  model's fixed pools, so without the ext part the bind fails with -6 (the
  tiny 192 model, 576 KB). A model whose external RAM is larger than the ext
  part is refused before anything is built. The chosen variables and sizes
  go in the manifest (`make_vars`, `memory`), and are printed.
- **`--make-var NAME=VALUE`** (repeatable) passes any make variable, and wins
  over the layout choice, e.g. `--make-var TIKU_HSPI_NPU_EXT_BYTES=1048576`
  for a smaller ext part. A setting that cannot bind is refused; one that may
  not bind gets a warning. Make variables are passed on the make command
  line, which the Makefile's flag guard fingerprints. `TIKU_*` variables in
  the environment are not passed to make: the guard doesn't fingerprint them,
  so an exported `TIKU_NPU_EXT_PSRAM=1` could link objects built with
  different settings. A layout variable in `--extra-cflags` is refused.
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

## Pipeline bench (`tikuharness.bench`, edge_bench_plan.md)

`build-bench` builds the edge_bench firmware. `ad2-check` pulses TRIG,
records P1/P2 on the Analog Discovery 2 and compares them with the
firmware's serial log. It needs `pydwf` (the `ad2` extra) and WaveForms
closed. The AD2 lines are set in `[bench]` (`ad2_trig/p1/p2`, default
DIO0/1/2). The log is read at `[bench] baud` (115200) on the board's port.

- `--manifest build/bench_<size>_<crc>/manifest.json` loads the image with
  the log already open, so the boot lines are kept, and checks the
  `bench: ready` line against the manifest. Without it, the image must already
  be running.
- Every line of the log goes to `console.log` with host timestamps (`--log`,
  default `build/ad2check_<time>/console.log`). The host times are for reading
  the log only; every latency comes from the AD2 recording.

### `bench`: the pipeline run

    tikuharness bench --manifest build/bench_192_<crc>/manifest.json
                      [--rounds 5] [--rate HZ] [--out DIR] [--no-retry]
                      [--no-load] [--load-model]
    tikuharness bench-report RUN_DIR

`bench` opens the log, loads the image, starts the AD2 recording and pulses
TRIG once per round, repeating a round lost to AD2 sample loss once
(`--no-retry` turns that off) and reloading the board after a timeout, fatal
error or reboot. It writes the run directory (default
`build/benchrun_<size>_<time>`): `run.json`, `edges.csv`, `console.log`, then
`cycles.csv`, `rounds.csv` and `summary.json`, and prints a table. Exit code 0
only if the wanted number of rounds were valid. `bench-report` rebuilds the
last three files from the first three, with no hardware. `--no-load` uses an
image that is already running; `--load-model` asks for the power-cycles around
the model write. Keep the machine quiet during a run: the recorder busy-polls.

## Not done yet

- The results log has been tested on files only, not in a real run.
- `Session` doesn't yet handle a boot `HELLO` that arrives in the middle of an
  image on the board: that path (`BoardRebooted`) is untested.
- `HELLO.npu_hz` is 0 and `cpu_hz` reads about 150 MHz: firmware issues, not
  host issues.
- `HELLO.model_crc` is the compiled-in `HS_MODEL_CRC`, not a CRC of the blob
  actually in NOR. It shows which model the build was made for, not what was
  flashed.
