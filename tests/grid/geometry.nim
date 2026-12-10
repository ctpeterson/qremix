#[
file: tests/grid/geometry.nim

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

## Compare processor ownership, full and half lane maps and a composed shift.

import qremix

import std/syncio

proc run() =
  let
    nx = if worldSize() == 4: 2 else: worldSize()
    full = newLattice([16, 16], mpi = [nx, worldSize() div nx], simd = [2, 2])
    half = full.newCheckerboardLattice(mask = [1, 0], checkerDim = 0)
  var
    src = full.newField(float64)
    shifted = full.newField(float64, layout = Lexicographic)

  within Accelerator:
    var w = src.view(WriteDiscard)
    parallel for n in full.sites(Dense):
      w[n] = float64(globalLinear(full, n, UnsetParity))

  shifted.fill(0.0)
  for p in [Even, Odd]:
    var a = half.newField(float64)
    pickCheckerboard(p, a, src)

    let
      b = Cshift(a, 0, 3)
      c = Cshift(b, 1, -2)
    setCheckerboard(shifted, c)

  var samples = newSeq[float64](7*full.globalSites)
  within Host:
    let v = shifted.view(Read)
    for n in full.sites(Dense):
      let
        g = full.globalCoords(n, UnsetParity)
        h = siteAt(domain(half, ScalarSite), half.localSlot(g))
        base = 7*globalLinear(full, n, UnsetParity)

      samples[base] = float64(worldRank())
      samples[base+1] = float64(n.outer)
      samples[base+2] = float64(n.lane)
      samples[base+3] = float64(h.outer)
      samples[base+4] = float64(h.lane)
      samples[base+5] = float64(half.siteParity(g))
      samples[base+6] = v[n]

  globalSumInPlace(samples)
  if worldRank() == 0:
    for i in 0..<samples.len: echo "sample ", i, " ", samples[i]

remixInit()
run()
remixFinalize()
