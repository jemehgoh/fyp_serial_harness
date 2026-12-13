"""A testcase folder as the host sees it: the packed inputs, the per-row
transform, and the per-image count bins and COCO size counts.

Layout (see the validation spec's folder tree)::

    <root>/annot/instances_val2017.json         COCO ground truth
    <root>/testcases/manifest.json              per-testcase resolution, mode, dtype, layout
    <root>/testcases/image_manifest.csv         image_id, num_objects, n_small/medium/large, bin, ...
    <root>/testcases/bin_definitions.json       the count bins
    <root>/testcases/<name>/<name>.npz          m_inputs_1, (N, H, W, 3) int8, NHWC
    <root>/testcases/<name>/testcase_index.csv  row_index -> image_id
    <root>/testcases/<name>/transform_params.csv  per-row scale and padding

The inputs are already preprocessed: the host sends them as they are.
"""
from __future__ import annotations

import csv
import gc
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import tensor, wire
from .geometry import Transform
from .npz import open_member

INPUT_ARRAY = "m_inputs_1"


class DatasetError(Exception):
    pass


@dataclass(frozen=True)
class Row:
    row: int                    # row in the .npz
    image_id: int
    bin: str                    # object-count bin label
    num_objects: int
    n_small: int
    n_medium: int
    n_large: int
    tf: Transform


class Testcase:
    def __init__(self, root, name: str):
        self.root = Path(root)
        self.name = name
        self.dir = self.root / "testcases" / name
        self.meta = self._load_meta()
        self.rows = self._load_rows()
        self.bins = self._load_bins()
        self._inputs = None

    # --- loading --------------------------------------------------------

    def _load_meta(self) -> dict:
        path = self.root / "testcases" / "manifest.json"
        with open(path) as f:
            manifest = json.load(f)
        if self.name not in manifest:
            raise DatasetError("%s is not in %s" % (self.name, path))
        meta = manifest[self.name]
        if meta.get("layout") != "nhwc":
            raise DatasetError("layout %r, expected nhwc" % meta.get("layout"))
        if meta.get("dtype") != "int8":
            # uint8 testcases need the model's quantisation (tensor.quant_table)
            raise DatasetError("testcase dtype %r; only int8 testcases are "
                               "supported so far" % meta.get("dtype"))
        return meta

    @property
    def size(self) -> int:
        return int(self.meta["resolution"])

    @property
    def annotation_file(self) -> Path:
        return self.root / "annot" / "instances_val2017.json"

    def _load_rows(self) -> list[Row]:
        def read(path):
            with open(path, newline="") as f:
                return list(csv.DictReader(f))

        index = read(self.dir / "testcase_index.csv")
        params = {int(r["row_index"]): r
                  for r in read(self.dir / "transform_params.csv")}
        manifest = {int(r["image_id"]): r
                    for r in read(self.root / "testcases" / "image_manifest.csv")}
        rows = []
        for r in index:
            i, iid = int(r["row_index"]), int(r["image_id"])
            if i not in params or iid not in manifest:
                raise DatasetError("row %d / image %d missing from the "
                                   "transform or image manifest" % (i, iid))
            if int(params[i]["image_id"]) != iid:
                raise DatasetError("row %d: transform_params says image %s, "
                                   "index says %d" % (i, params[i]["image_id"], iid))
            m = manifest[iid]
            rows.append(Row(i, iid, m["bin"], int(m["num_objects"]),
                            int(m["n_small"]), int(m["n_medium"]),
                            int(m["n_large"]), Transform.from_row(params[i])))
        if [r.row for r in rows] != list(range(len(rows))):
            raise DatasetError("testcase_index rows are not 0..N-1 in order")
        if len(rows) != int(self.meta["num_images"]):
            raise DatasetError("%d rows, manifest says %s images" %
                               (len(rows), self.meta["num_images"]))
        return rows

    def _load_bins(self) -> list[str]:
        with open(self.root / "testcases" / "bin_definitions.json") as f:
            bins = [b["label"] for b in json.load(f)["bins"]]
        unknown = {r.bin for r in self.rows} - set(bins)
        if unknown:
            raise DatasetError("rows use bins not in bin_definitions: %s" %
                               sorted(unknown))
        return bins

    # --- inputs ---------------------------------------------------------

    @property
    def inputs(self) -> np.ndarray:
        """The (N, H, W, 3) int8 array, memory-mapped."""
        if self._inputs is None:
            a = open_member(self.dir / (self.name + ".npz"), INPUT_ARRAY)
            want = (len(self.rows), self.size, self.size, 3)
            if a.shape != want or a.dtype != np.int8:
                raise DatasetError("%s is %s %s, expected %s int8" %
                                   (INPUT_ARRAY, a.shape, a.dtype, want))
            self._inputs = a
        return self._inputs

    def close(self) -> None:
        """Release the memory map (Windows can't delete or rewrite a mapped
        file).  Arrays obtained from `inputs` must no longer be in use."""
        if self._inputs is not None:
            mm = getattr(self._inputs, "_mmap", None)
            self._inputs = None
            gc.collect()
            if mm is not None:
                mm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def wire_tensor(self, row: int) -> bytes:
        """Row as the planar int8 bytes the harness protocol sends."""
        return tensor.to_wire(np.asarray(self.inputs[row]), "HWC")

    def check_against_hello(self, hello: wire.Hello) -> None:
        """The board's model must take exactly this testcase's tensors.

        The int8 values are sent unchanged, so the model's input quantisation
        must be the one the testcase was made for: q = p - 128, which is
        scale 1.0 and zero point -128 (the 114 padding is stored as -14)."""
        problems = []
        if (hello.in_width, hello.in_height) != (self.size, self.size):
            problems.append("board model input is %dx%d, testcase is %d" %
                            (hello.in_width, hello.in_height, self.size))
        if hello.in_scale != 1.0 or hello.in_zero_point != -128:
            problems.append("board input quantisation is scale %r, zero point "
                            "%r; the testcase assumes 1.0 and -128" %
                            (hello.in_scale, hello.in_zero_point))
        if problems:
            raise DatasetError("; ".join(problems))

    # --- selection ------------------------------------------------------

    def by_bin(self) -> dict[str, list[Row]]:
        out = {b: [] for b in self.bins}
        for r in self.rows:
            out[r.bin].append(r)
        return out

    def stratified_sample(self, per_bin: int, seed: int = 1) -> list["Sampled"]:
        """per_bin rows from every count bin (all of a smaller bin), chosen
        with a fixed seed so the same sample can be rerun.

        Each row carries a weight, bin size / rows taken, which re-weights the
        sample to the full set: a stratified sample is not representative on
        its own, so overall numbers need the weights, and per-bin numbers don't."""
        rng = random.Random(seed)
        out = []
        for label, rows in self.by_bin().items():
            take = sorted(rng.sample(rows, min(per_bin, len(rows))),
                          key=lambda r: r.row)
            w = len(rows) / len(take) if take else 0.0
            out += [Sampled(r, w) for r in take]
        return sorted(out, key=lambda s: s.row.row)


@dataclass(frozen=True)
class Sampled:
    row: Row
    weight: float


def write_sample(path, sample: list[Sampled]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "image_id", "bin", "weight"])
        for s in sample:
            w.writerow([s.row.row, s.row.image_id, s.row.bin, "%.6g" % s.weight])


def read_sample(path, tc: Testcase) -> list[Sampled]:
    with open(path, newline="") as f:
        recs = list(csv.DictReader(f))
    out = []
    for r in recs:
        row = tc.rows[int(r["row_index"])]
        if row.image_id != int(r["image_id"]):
            raise DatasetError("sample row %s is image %d here, %s in the file"
                               % (r["row_index"], row.image_id, r["image_id"]))
        out.append(Sampled(row, float(r["weight"])))
    return out
