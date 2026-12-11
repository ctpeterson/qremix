#[
file: tests/io/trngio.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
]#

## Save the state of every random generator, and continue from the file. The
## numbers that follow must not depend on the save.

import qremix

import std/files
import std/paths
import std/syncio

proc getpid(): cint {.importc: "getpid", header: "<unistd.h>".}

proc check[R](
  l: Lattice[RemixLanes];
  algorithm: typedesc[R];
  name: string
) {.untyped, raises.} =
  var
    streams = l.newRNGField(R, 4711'u64)
    values = l.newField(Vector[Real[D], 3])
    expected = l.newField(Vector[Real[D], 3])
  # An odd number of Gaussian values leaves a spare one in some states.
  gaussian(values, streams)
  for format in [SciDAC, NumPy, Binary]:
    sequester IO[Write](name, format): write(streams)
    gaussian(expected, streams)
    var restored = l.newRNGField(R, 1'u64)
    sequester IO[Read](name, if format == Binary: Binary else: Automatic):
      read(restored)
    gaussian(values, restored)
    values = values - expected
    require(norm2(values) == 0.0, "numbers after a restart")
  barrier()
  if worldRank() == 0: removeFile(path(name))
  barrier()

proc run() {.raises.} =
  var id = uint64(getpid())
  broadcast(id)
  let
    name = "/tmp/remix-rngio-" & $id & ".lime"
    l = newLattice([4, 4, 4, 8])
  check(l, RngMilcV6, name)
  check(l, RngFuel, name)
  check(l, RngMilcV7, name)
  check(l, MRG32k3a, name)
  check(l, Philox4x64, name)
  check(l, Threefry4x64, name)
  check(l, Mt19937, name)
  check(l, Ranlux48, name)
  check(l, Sitmo, name)

remix.init()
try: run()
except: panic("RNG I/O failed: " & exc.msg & "\n")
remix.finalize()
