#[
file: tests/field/fixtures/packingpolicy.nim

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

## Exercise source defaults at a non-default lane count and tensor extent.

import qremix

import std/assertions

proc check() =
  let grid = newLattice(
    [4*RemixLanes*worldSize(), 8],
    mpi = [worldSize(), 1],
    simd = [RemixLanes, 1]
  )
  var
    x = grid.newField(Vector[Complex[D], nc])
    y = grid.newField(Vector[Complex[D], nc])

  within Host:
    var w = x.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      var v = default(Vector[Complex[D], nc])

      for c in 0..<nc:
        v[c] = makeComplex[D](
          float64(grid.globalLinear(n, UnsetParity)),
          float64(c)
        )
      w[n] = v

  within Accelerator: y = 2.0*x + x
  let
    total = sum(y)
    sites = float64(grid.globalSites)

  assert sizeof(Vector[Complex[D], nc]) == nc*sizeof(Complex[D])
  assert x.storageLanes == RemixLanes
  for c in 0..<nc:
    assert total[c] == makeComplex[D](
      1.5*sites*(sites - 1.0), 3.0*sites*float64(c)
    )

remix.init()
check()
remix.finalize()
