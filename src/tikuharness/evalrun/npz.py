"""Row access to a big uncompressed .npz without loading it.

np.savez stores each array as an uncompressed .npy member of a zip, so the
array's bytes sit contiguously in the file and can be memory-mapped.  A
compressed member (np.savez_compressed) can't be, and raises.
"""
from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import numpy as np


def open_member(path, name: str) -> np.ndarray:
    """A read-only memmap of the array `name` in the .npz at path."""
    path = Path(path)
    member = name if name.endswith(".npy") else name + ".npy"
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("%s:%s is compressed; can't memory-map it" %
                             (path.name, member))
        header_offset = info.header_offset
    with open(path, "rb") as f:
        f.seek(header_offset)
        local = f.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError("bad zip local header in %s" % path)
        name_len, extra_len = struct.unpack("<HH", local[26:30])
        f.seek(header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        data_offset = f.tell()
    if dtype.hasobject:
        raise ValueError("object arrays can't be memory-mapped")
    return np.memmap(path, mode="r", dtype=dtype, shape=shape,
                     offset=data_offset, order="F" if fortran else "C")
