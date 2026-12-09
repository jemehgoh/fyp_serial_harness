"""Host-side tensor preparation (harness_protocol.md section 6).

The wire tensor is int8, planar (CHW: R plane, G plane, B plane), exactly
W x H x 3 bytes.  uint8 pixels are quantised through a 256-entry table built
from the model's input scale and zero point (6.2); "XOR 0x80" is only the
special case where that table equals p - 128.
"""
from __future__ import annotations

import zipfile
from typing import Callable

import numpy as np


def identity(p):
    """x = p: the model takes the raw 0..255 pixel (the deployed COCO model)."""
    return p


def unit(p):
    """x = p / 255."""
    return p / 255.0


def quant_table(in_scale: float, in_zero_point: int,
                f: Callable = identity) -> np.ndarray:
    """q[p] = clamp(round(f(p) / in_scale) + in_zero_point, -128, 127)."""
    p = np.arange(256, dtype=np.float64)
    q = np.round(f(p) / in_scale) + in_zero_point
    return np.clip(q, -128, 127).astype(np.int8)


def is_xor80(table: np.ndarray) -> bool:
    """True if the table is p XOR 0x80 read as int8, i.e. q = p - 128."""
    return bool(np.array_equal(table.view(np.uint8),
                               np.arange(256, dtype=np.uint8) ^ 0x80))


def to_wire(sample: np.ndarray, layout: str = "HWC",
            table: np.ndarray | None = None) -> bytes:
    """One image as wire bytes.

    sample: HxWx3 ("HWC") or 3xHxW ("CHW"), optionally with a leading batch
    axis of 1.  int8 samples are already quantised and only transposed;
    uint8 samples need the quant_table."""
    a = np.asarray(sample)
    if a.ndim == 4:
        if a.shape[0] != 1:
            raise ValueError("batch of %d, expected one sample" % a.shape[0])
        a = a[0]
    if a.ndim != 3:
        raise ValueError("sample has shape %r" % (a.shape,))
    if layout == "HWC":
        if a.shape[2] != 3:
            raise ValueError("HWC sample with %d channels" % a.shape[2])
        a = a.transpose(2, 0, 1)
    elif layout != "CHW" or a.shape[0] != 3:
        raise ValueError("bad layout %r for shape %r" % (layout, a.shape))
    if a.dtype == np.int8:
        q = a
    elif a.dtype == np.uint8:
        if table is None:
            raise ValueError("uint8 sample needs a quant_table")
        q = table[a]
    else:
        raise ValueError("sample dtype %s; expected int8 or uint8" % a.dtype)
    return np.ascontiguousarray(q, dtype=np.int8).tobytes()


def npz_arrays(path) -> dict[str, tuple[tuple, np.dtype]]:
    """{name: (shape, dtype)} of the arrays in an .npz, without loading them."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(f)
                else:
                    shape, _, dtype = np.lib.format.read_array_header_2_0(f)
            out[name[:-4]] = (shape, dtype)
    return out


def hw_of(shape: tuple, layout: str = "NHWC") -> tuple[int, int]:
    """(H, W) of a sample array shape in the given layout."""
    layout = layout.upper()
    if len(shape) != len(layout):
        raise ValueError("shape %r doesn't match layout %s" % (shape, layout))
    return shape[layout.index("H")], shape[layout.index("W")]
