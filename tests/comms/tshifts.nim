#[
file: tests/comms/tshifts.nim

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

## Check periodic shifts in one through five dimensions, including odd
## extents, different packing grids, and translations longer than a period.

import qremix

proc verify(dimensions: openArray[int]) =
  let lattice = newLattice(dimensions)
  var
    source = lattice.newField(Real[D])
    stride = 1

  within Accelerator:
    var output = source.view(WriteDiscard)

    parallel for site in lattice.sites(Dense):
      output[site] = makeReal[D](lattice.globalLinear(site, UnsetParity))

  for axis in 0..<dimensions.len:
    let period = dimensions[axis]

    for delta in [1, -1, period, period + 1, -period - 2]:
      let shifted = Cshift(source, axis, delta)

      within Host:
        let input = shifted.view(Read)

        for site in lattice.sites(Dense):
          let
            x = lattice.coordinate(site, axis, UnsetParity)
            wrapped = ((x + delta) mod period + period) mod period
            original = lattice.globalLinear(site, UnsetParity)
            expected = original + (wrapped - x)*stride

          require(input[site] == makeReal[D](expected), "periodic shift")
    stride *= period

remix.init()
let width = RemixLanes*worldSize()
verify([width])
verify([3, width])
verify([width, 3, 5])
verify([3, width, 2, 5])
verify([3, 2, width, 2, 3])
remix.finalize()
