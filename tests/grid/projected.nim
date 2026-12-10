#[
file: tests/grid/projected.nim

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

## Exchange two 2-spin projections of a 4-spin source. The payload is half
## the source size. Each displacement selects a different projection.

import qremix

import std/syncio

func projector(x: SpinorSite[D, 4]; point: int): SpinorSite[D, 2] =
  result = default(SpinorSite[D, 2])
  if point == 0:
    let i = complex[D](0.0, 1.0)
    result[0] = x[0]+i*x[3]
    result[1] = x[1]+i*x[2]
  else:
    result[0] = x[0]+x[3]
    result[1] = x[1]-x[2]

proc run() =
  let
    grid = newLattice([16, 8], mpi = [worldSize(), 1], simd = [2, 2])
    plan = newNeighbourPlan(grid, [[1, 0], [0, -1]])
  var
    src = grid.DiracFermion()
    samples = newSeq[float64](24*grid.globalSites)

  within Accelerator:
    var w = src.view(WriteDiscard)
    parallel for n in grid.sites(Dense):
      let g = globalLinear(grid, n, UnsetParity)
      var site = default(SpinorSite[D, 4])

      for spin in 0..<4:
        for color in 0..<nc:
          site[spin][color] = complex[D](
            float64((g+2*spin+3*color) mod 19),
            float64((3*g+spin-color+7) mod 11-5)
          )
      w[n] = site

  for leg in 0..<2:
    let token = plan.point(leg)
    var dst = grid.HalfFermion()

    within Accelerator:
      let neighbour = plan.prepare(src, token, SpinorSite[D, 2], projector)
      var w = dst.view(WriteDiscard)
      parallel for n in grid.sites(Packed): w[n] = neighbour[n]

    within Host:
      let v = dst.view(Read)
      for n in grid.sites(Dense):
        let base = 24*globalLinear(grid, n, UnsetParity)+12*leg
        for spin in 0..<2:
          for color in 0..<nc:
            let z = v[n][spin][color]
            samples[base+6*spin+2*color] = z.re
            samples[base+6*spin+2*color+1] = z.im

  globalSumInPlace(samples)
  if worldRank() == 0:
    for i in 0..<samples.len: echo "sample ", i, " ", samples[i]

remixInit()
run()
remixFinalize()
