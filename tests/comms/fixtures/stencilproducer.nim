#[
file: tests/comms/fixtures/stencilproducer.nim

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

## Export a stencil with named families across a module boundary.

import qremix/backend/execution

const dimensions* = 2

func axial(mu, distance: int): array[dimensions, int] =
  result = default(array[dimensions, int])
  result[mu] = distance

template axialStencil(grid: untyped): untyped {.untyped.} =
  grid.newStencil:
    origin: [0, 0]
    for mu in 0..<dimensions:
      forward[mu]: axial(mu, 1)
      backward[mu]: axial(mu, -1)
    for mu in 0..<dimensions:
      for sign in [-1, 1]:
        longHop[mu, sign]: axial(mu, 3*sign)

# After axialStencil, whose result type this names
type AxialStencil* = typeof(axialStencil(default(Lattice[RemixLanes])))

proc newAxialStencil*(grid: Lattice[RemixLanes]): AxialStencil =
  ## Build the origin, nearest neighbors, and three-hop axial neighbors.
  axialStencil(grid)
