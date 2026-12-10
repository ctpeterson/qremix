#[
file: tests/grid/solve.nim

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

## Same mathematical source as solve.cpp, sampled in global coordinate order.

import qremix

import std/syncio

type Site = Vector[Complex[D], 2]

proc run() =
  let
    grid = newLattice([16, 8], mpi = [worldSize(), 1], simd = [2, 2])
    op = grid.newShiftedLaplacian(2.0)
  var
    exact = grid.newField(Site)
    rhs = grid.newField(Site)
    solution = grid.newField(Site)

  within Accelerator:
    var v = exact.view(WriteDiscard)
    parallel for n in grid.sites(Dense):
      let x = grid.globalCoords(n.slot, UnsetParity)
      var s = default(Site)

      for c in 0..<2:
        s[c] = complex[D](
          float64((3*x[0]+x[0]*x[1]+2*x[1]+c) mod 19-9),
          float64((2*x[0]+x[1]*x[1]+3*c) mod 13-6)
        )
      v[n] = s

  op.apply(rhs, exact)
  let cg = conjugateGradient(op, solution, rhs, tolerance = 1e-10)
  require(cg.converged, "CG failed to converge")

  var samples = newSeq[float64](8*grid.globalSites)
  within Host:
    let
      b = rhs.view(Read)
      z = solution.view(Read)

    for i in grid.sites(Dense):
      let g = globalLinear(grid, i, UnsetParity)
      for c in 0..<2:
        samples[8*g+4*c] = b[i][c].re
        samples[8*g+4*c+1] = b[i][c].im
        samples[8*g+4*c+2] = z[i][c].re
        samples[8*g+4*c+3] = z[i][c].im

  globalSumInPlace(samples)
  if worldRank() == 0:
    for i in 0..<samples.len: echo "sample ", i, " ", samples[i]
    echo "iterations ", cg.iterations

remixInit()
run()
remixFinalize()
