#[
file: tests/nimony/tslices.nim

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

## Check sums over lattice slices against coordinate-based expectations.

import qremix/field/slices
import qremix/field/expressions
import qremix/comms/communicator
import qremix/field/reductions

import std/assertions
import std/syncio

proc run() =
  let
    l = newLattice([16, 8*worldSize()], mpi = [1, worldSize()], simd = [2, 2])
    cb = l.newCheckerboardLattice()
  var f = cb.newField(Complex[S], layout = Lexicographic)

  f.setParity(Odd)
  within Accelerator:
    var dst = f.view(WriteDiscard)

    parallel for n in cb.sites(Dense):
      let c = cb.globalCoords(n.slot, Odd)

      dst[n] = complex[S](float64(c[0] + c[1]), 1)
  let total = sum(f)

  for axis in 0..1:
    let planes = sliceSum(f, axis)

    assert planes.len == l.geometry.globalDims[axis], "slice count"
    var sumAll = 0.0

    for i in 0..<planes.len:
      var expected = 0

      for j in 0..<l.geometry.globalDims[1-axis]:
        if ((i + j) and 1) == 1: expected += i + j
      assert planes[i].re == float64(expected), "real plane sum"
      assert planes[i].im == float64(l.geometry.globalDims[1-axis] div 2),
        "imag plane sum"
      sumAll += planes[i].re
    assert sumAll == total.re, "total sum"
  var equal = l.newField(int64)

  within Host:
    var dst = equal.view(WriteDiscard)

    parallel for n in l.sites(Dense): dst[n] = 3'i64
    # Close the writing scope before acquiring an independent read.
  within Host:
    let planes = sliceSum(equal, 1)

    for p in planes: assert p == 48, "uniform plane"

remixInit()
run()
if worldRank() == 0: echo "global checkerboard planes passed"
remixFinalize()
