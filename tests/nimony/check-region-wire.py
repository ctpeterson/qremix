#!/usr/bin/env python3
# file: tests/nimony/check-region-wire.py
#
# The MIT License (MIT)
#
# Copyright (c) 2026 Curtis Taylor Peterson
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Check a compiled ttimeslices program against Python's struct and zlib."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("executable", type=Path)
parser.add_argument("--ranks", type=int, default=4)
args = parser.parse_args()
if args.ranks <= 0:
    parser.error("--ranks must be positive")

height = 4 * args.ranks


def sample(x, y, t, order):
    value = float(x + 8 * (y + height * t))
    return struct.pack(order + "ff", value, -value - 0.125)


with tempfile.TemporaryDirectory(prefix="field-region-") as directory:
    path = Path(directory) / "records"
    subprocess.run(
        [os.environ.get("MPIEXEC", "mpiexec"), "-n", str(args.ranks),
         args.executable.resolve(), path],
        env={**os.environ, "REMIX_EXPECT_RANKS": str(args.ranks)}, check=True, timeout=120,
    )
    records = bytearray(b"checksum:")
    for t, order in [(1, "<"), (3, ">")]:
        spatial = b"".join(
            sample(x, y, t, order) for y in range(height) for x in range(8)
        )
        records.extend(spatial)
        records.extend(struct.pack(">I", zlib.crc32(spatial)))
    records.extend(b"end")
    if path.read_bytes() != records:
        raise ValueError("timeslice bytes differ from the spatial wire format")

    region = b"".join(
        sample(x, y, t, "<")
        for t in (1, 2)
        for y in range(1, 3 * args.ranks + 1)
        for x in range(1, 6)
    )
    if path.with_suffix(".region").read_bytes() != region:
        raise ValueError("rectangular field bytes differ from the wire format")
