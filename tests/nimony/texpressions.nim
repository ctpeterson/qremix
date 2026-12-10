#[
file: tests/nimony/texpressions.nim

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

## Compare whole-field expressions and their materialized values.

import qremix

import std/assertions

type State = object
  x: Field[float64]

proc updateSource(f: var Field[float64]; calls: var int): Field[float64] =
  inc calls
  f.fill(9.0)
  result = f.newLike()
  result.fill(5.0)

proc main() =
  let grid = newLattice([16, 8])
  var
    state = State(x: grid.newField(float64))
    b = grid.newField(float64, layout = Lexicographic)

  within Host:
    var
      x = state.x.view(WriteDiscard)
      y = b.view(WriteDiscard)

    parallel for i in grid.sites(Dense):
      x[i] = float64(globalLinear(grid, i, UnsetParity))
      y[i] = 1.0
  within Accelerator:
    state.x = 2.0*state.x + b

    let snapshot = state.x*state.x - b
    b = snapshot + b
  within Host:
    let
      x = state.x.view(Read)
      y = b.view(Read)

    for i in grid.sites(Dense):
      let v = 2.0*float64(globalLinear(grid, i, UnsetParity)) + 1.0

      assert x[i] == v
      assert y[i] == v*v

  var assigned = grid.newField(float64)

  within Accelerator:
    assigned = b
    b = 3.0
    # Cshift reads the old source at all sites before the destination changes.
    b = b + Cshift(b, 0, 1)
    assert sum(b) == float64(grid.globalSites)*6.0
    assert norm2(assigned) > norm2(b)

    var calls = 0
    assigned = 2.0*b + updateSource(b, calls)
    assert calls == 1
    assert sum(assigned) == float64(grid.globalSites)*17.0
    assert sum(b) == float64(grid.globalSites)*9.0
    # The existing destination retains its layout across a returned field.
    assert b.fieldLayout == Lexicographic
    b = Cshift(assigned, 0, -1)
    assert b.fieldLayout == Lexicographic
    assert sum(b) == float64(grid.globalSites)*17.0

proc testUnary() =
  type M = Matrix[Complex[D], 2]
  let grid = newLattice([16])
  var
    a = grid.newField(M)
    outField = grid.newField(Complex[D])

  within Host:
    var writer = a.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      let k = float64(globalLinear(grid, n, UnsetParity))
      var m = default(M)

      m[0, 0] = complex[D](k, 1.0)
      m[1, 1] = complex[D](1.0, -2.0)
      m[0, 1] = complex[D](2.0, 3.0)
      writer[n] = m
  within Accelerator:
    let gramTrace = trace(adj(a)*a)

    outField = -conj(gramTrace) + trace(a)
  within Host:
    let v = outField.view(Read)

    for n in grid.sites(Dense):
      let k = float64(globalLinear(grid, n, UnsetParity))

      assert v[n] == complex[D](k + 1.0 - (k*k + 19.0), -1.0)

remixInit()
main()
testUnary()
remixFinalize()
