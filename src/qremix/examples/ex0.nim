#[
file: src/qremix/examples/ex0.nim

The MIT License (MIT)

Copyright (c) 2017 James C. Osborn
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

## Fill a field by site parity, shift it one site and sum it over all ranks.

import qremix

import std/syncio

proc main() =
  remixInit()

  let grid = newLattice([8, 8, 8, 8])
  var x = grid.newField(Real[D])

  # Set even sites to two and odd sites to three.
  within Accelerator:
    var v = x.view(WriteDiscard)
    parallel for n in grid.sites(All):
      let coords = grid.globalCoords(n, UnsetParity)
      v[n] = real[D](2.0 + float64(grid.siteParity(coords)))

  let
    y = Cshift(x, 0, 1)
    total = sum(y)

  if worldRank() == 0:
    echo "Sum over ", grid.globalSites, " sites: ", total.value

  remixFinalize()

main()
