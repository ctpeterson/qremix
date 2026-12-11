#[
file: tests/field/texpressions.nim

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
  x: Field[Real[D]]

proc updateSource(f: var Field[Real[D]]; calls: var int): Field[Real[D]] =
  inc calls
  f.fill(Real[D](9.0))
  result = f.newLike()
  result.fill(Real[D](5.0))

proc main() =
  let grid = newLattice([16, 8])
  var
    state = State(x: grid.newField(Real[D]))
    b = grid.newField(Real[D], layout = Lexicographic)

  within Host:
    var
      x = state.x.view(WriteDiscard)
      y = b.view(WriteDiscard)

    parallel for i in grid.sites(Dense):
      x[i] = Real[D](grid.globalLinear(i, UnsetParity))
      y[i] = Real[D](1)
  within Accelerator:
    state.x = 2.0*state.x + b

    let snapshot = state.x*state.x - b
    b = snapshot + b
  within Host:
    let
      x = state.x.view(Read)
      y = b.view(Read)

    for i in grid.sites(Dense):
      let v = 2.0*float64(grid.globalLinear(i, UnsetParity)) + 1.0

      assert x[i] == Real[D](v)
      assert y[i] == Real[D](v*v)

  var assigned = grid.newField(Real[D])

  within Accelerator:
    assigned = b
    b = Real[D](3)
    # Cshift reads the old source at all sites before the destination changes.
    b = b + Cshift(b, 0, 1)
    assert sum(b).toDouble == float64(grid.globalSites)*6.0
    assert norm2(assigned) > norm2(b)

    var calls = 0
    assigned = 2.0*b + updateSource(b, calls)
    assert calls == 1
    assert sum(assigned).toDouble == float64(grid.globalSites)*17.0
    assert sum(b).toDouble == float64(grid.globalSites)*9.0
    # The existing destination retains its layout across a returned field.
    assert b.fieldLayout == Lexicographic
    b = Cshift(assigned, 0, -1)
    assert b.fieldLayout == Lexicographic
    assert sum(b).toDouble == float64(grid.globalSites)*17.0

proc testUnary() =
  type M = Matrix[Complex[D], 2]
  let grid = newLattice([16])
  var
    a = grid.newField(M)
    outField = grid.newField(Complex[D])

  within Host:
    var writer = a.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      let k = float64(grid.globalLinear(n, UnsetParity))
      var m = default(M)

      m[0, 0] = Complex[D](k, 1.0)
      m[1, 1] = Complex[D](1.0, -2.0)
      m[0, 1] = Complex[D](2.0, 3.0)
      writer[n] = m
  within Accelerator:
    let gramTrace = trace(adj(a)*a)

    outField = -conj(gramTrace) + trace(a)
  within Host:
    let v = outField.view(Read)

    for n in grid.sites(Dense):
      let k = float64(grid.globalLinear(n, UnsetParity))

      assert v[n] == Complex[D](k + 1.0 - (k*k + 19.0), -1.0)

# Fields and execution contexts draw their identities from one counter.
proc nextIdentity(): int {.importc: "remix_identity".}

proc update(x: var Field[Real[D]]; y: Field[Real[D]]): int =
  let first = nextIdentity()
  within Accelerator: x = 2.0*x + y
  nextIdentity() - first

proc updateGeneric[T](x: var Field[T]; y: Field[T]): int {.untyped.} =
  let first = nextIdentity()
  within Accelerator: x = 2.0*x + y
  nextIdentity() - first

proc testGeneric() =
  ## A statement in a generic procedure fuses and makes no other fields.
  let grid = newLattice([16, 8])
  var
    x = grid.newField(Real[D])
    y = grid.newField(Real[D])

  x.fill(Real[D](3.0))
  y.fill(Real[D](5.0))

  let made = update(x, y)
  assert updateGeneric(x, y) == made
  assert sum(x).toDouble == float64(grid.globalSites)*27.0

remix.init()
main()
testUnary()
testGeneric()
remix.finalize()
