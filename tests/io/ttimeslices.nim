#[
file: tests/io/ttimeslices.nim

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

## Round-trip signed, two-component data through a spatial CRC record.
## The record sits between sentinel bytes to exercise container offsets.

import qremix/backend/execution
import qremix/comms/communicator
import qremix/io/fieldio
import qremix/io/records
import qremix/io/regions

import std/cmdline
import std/files
import std/paths
import std/syncio

proc getpid(): cint {.importc: "getpid", header: "<unistd.h>".}

proc run() {.raises.} =
  let
    ranks = worldSize()
    groups = if ranks mod 2 == 0: 2 else: 1
    grid = newLattice([8, 4*ranks, 4], mpi = [1, ranks div groups, groups],
                      simd = [RemixLanes, 1, 1])
    box = grid.newFieldRegion([1, 1, 1], [5, 3*ranks, 2])
    external = paramCount() > 0
    offset = 9
  var
    id = uint64(getpid())
    src = grid.newField(Vector[Real[S], 2], layout = Lexicographic)
    dst = grid.newField(Vector[Real[S], 2])
    rejected = false

  broadcast(id)
  let
    name = if external: paramStr(1) else: "/tmp/remix-timeslice-" & $id
    blockName = name & ".region"
    length = src.timesliceBytes()

  if worldRank() == 0:
    writeFile(name, "checksum:" & newString(2*length) & "end")
  barrier()

  within Host:
    var v = src.view(WriteDiscard)

    for n in grid.sites(Dense):
      let x = grid.globalLinear(n, UnsetParity)
      var sample = default(Vector[Real[S], 2])

      sample[0] = makeReal[S](x)
      sample[1] = makeReal[S](-x) - makeReal[S](0.125)
      v[n] = sample

  sequester IO[Update](name):
    writeTimeslice(src, 1, offset)
    writeTimeslice(src, 3, offset + length, bigEndian = true)
  sequester IO[Read](name, Binary):
    readTimeslice(dst, 1, offset)
    readTimeslice(dst, 3, offset + length, bigEndian = true)
  within Host:
    let v = dst.view(Read)

    for n in grid.sites(Dense):
      let x = grid.globalCoords(n, UnsetParity)

      if x[2] == 1 or x[2] == 3:
        let expected = makeReal[S](grid.globalLinear(n, UnsetParity))

        require(v[n][0] == expected and
          v[n][1] == -expected - makeReal[S](0.125),
                "timeslice value")
      else:
        require(v[n][0] == makeReal[S](0) and v[n][1] == makeReal[S](0),
                "untouched slice")

  if worldRank() == 0:
    let data = readFile(name)
    var damaged = data

    require(data.len == offset + 2*length + 3, "record file length")
    require(data[0] == 'c' and data[data.len - 1] == 'd', "record bounds")
    damaged[offset + 5] = char(ord(damaged[offset + 5]) xor 1)
    writeFile(name & ".bad", damaged)
  barrier()
  try:
    sequester IO[Read](name & ".bad", Binary): readTimeslice(dst, 1, offset)
  except ErrorCode as code: rejected = code == ValueError
  require(rejected, "timeslice checksum did not detect corruption")

  # A rectangular region
  sequester IO[Update](blockName): writeRegion(src, box)
  sequester IO[Read](blockName, Binary): readRegion(dst, box)
  within Host:
    let v = dst.view(Read)

    for n in grid.sites(Dense):
      let
        x = grid.globalCoords(n, UnsetParity)
        inside = x[0] in 1..5 and x[1] in 1..3*ranks and x[2] in 1..2

      if inside or x[2] == 1 or x[2] == 3:
        require(v[n][0] == makeReal[S](grid.globalLinear(n, UnsetParity)),
                "rectangular read/write")

  barrier()
  if worldRank() == 0:
    removeFile(path(name & ".bad"))
    if not external:
      removeFile(path(name))
      removeFile(path(blockName))

remix.init()
try: run()
except: panic("timeslice I/O failed\n")
remix.finalize()
