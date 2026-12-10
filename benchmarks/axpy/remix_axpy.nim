#[
file: benchmarks/axpy/remix_axpy.nim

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

## One-rank CPU bandwidth of a packed, double-precision lattice AXPY.

import qremix

import std/syncio
import std/cmdline

proc seconds(): float64 {.importc: "omp_get_wtime", header: "omp.h".}

proc axpy(l: Lattice[RemixLanes]; x, y: Field[Real[D]]; z: var Field[Real[D]]) =
  let a = real[D](0.75)

  within Host:
    let
      xv = x.view(Read)
      yv = y.view(Read)
    var zv = z.view(WriteDiscard)

    parallel for i in l.sites(Packed): zv[i] = xv[i]*a+yv[i]

proc bench(side: int) =
  let l = newLattice([side, side, side, side], simd = [1, 1, 2, 2])
  var
    x = l.newField(Real[D])
    y = l.newField(Real[D])
    z = l.newField(Real[D])

  within Host:
    var
      xv = x.view(WriteDiscard)
      yv = y.view(WriteDiscard)

    parallel for i in l.sites(Packed):
      xv[i] = real[D](1.25)
      yv[i] = real[D](0.5)

  axpy(l, x, y, z)
  var reps = 1
  while true:
    let begin = seconds()
    for i in 0..<reps: axpy(l, x, y, z)
    if seconds()-begin >= 0.06: break
    reps *= 2

  for batch in 0..<7:
    let begin = seconds()
    for i in 0..<reps: axpy(l, x, y, z)
    let elapsed = (seconds()-begin)/float64(reps)
    echo "seconds ", elapsed

  let total = sum(z)
  require(total.value == 1.4375*float64(l.globalSites),
          "QrEmiX AXPY checksum failed")

remixInit()
bench(if paramCount() > 0 and paramStr(1) == "48": 48 else: 16)
remixFinalize()
