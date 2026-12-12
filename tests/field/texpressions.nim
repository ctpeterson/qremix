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
import qremix/backend/memory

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
    assigned = grid.newField(Real[D])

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

  within Accelerator:
    var calls = 0

    assigned = b
    b = Real[D](3)
    # Cshift reads the old source at all sites before the destination changes.
    b = b + Cshift(b, 0, 1)
    assert sum(b).toDouble == float64(grid.globalSites)*6.0
    assert norm2(assigned) > norm2(b)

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
proc update(x: var Field[Real[D]]; y: Field[Real[D]]): int =
  let first = newIdentity()

  within Accelerator: x = 2.0*x + y
  newIdentity() - first

proc updateGeneric[T](x: var Field[T]; y: Field[T]): int {.untyped.} =
  let first = newIdentity()

  within Accelerator: x = 2.0*x + y
  newIdentity() - first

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

func near(a, b: Complex[D]): bool =
  norm2(a - b).toDouble <= 1e-28*norm2(b).toDouble

proc testDivision() =
  ## Fields by fields and numbers, and numbers by fields
  let
    l = newLattice([8, 4, 4, 8])
    w = 2
  var
    r = l.newField(Real[D])
    r2 = l.newField(Real[D], layout = Lexicographic)
    z = l.newField(Complex[D])
    v = l.newField(Vector[Complex[D], 3])
    m = l.newField(Matrix[Complex[D], 3])

  within Accelerator:
    var
      a = r.view(WriteDiscard)
      a2 = r2.view(WriteDiscard)
      b = z.view(WriteDiscard)
      c = v.view(WriteDiscard)
      d = m.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let k = float64(l.globalLinear(n, UnsetParity))

      a[n] = Real[D](k + 3.0)
      a2[n] = Real[D](k + 7.0)
      b[n] = Complex[D](k + 2.0, 1.0 - k)
      for i in 0..<3:
        c[n][i] = Complex[D](k, float64(i))
        for j in 0..<3: d[n][i, j] = Complex[D](k - float64(j), float64(i))

  within Accelerator:
    let
      p = r/3.0
      p2 = r2/3.0
      p3 = r/r2
      p4 = 1.0/r
      p5 = 2.0*r/(r2 + r)
      p6 = r/w
      p7 = w*r
      s3 = v/w
      q = z/3.0
      q2 = z/Complex[D](1, 2)
      q3 = z/z
      q4 = 1.0/z
      s = v/7.0
      s2 = v/Complex[D](1, 2)
      t = m/7.0
      t2 = m/Real[D](7.0)
    r2 = r2/4.0
    within Host:
      let
        a = r.view(Read)
        b = z.view(Read)
        c = v.view(Read)
        d = m.view(Read)
        e = r2.view(Read)
        f1 = p.view(Read)
        f2 = p2.view(Read)
        f3 = p3.view(Read)
        f4 = p4.view(Read)
        f5 = p5.view(Read)
        f6 = p6.view(Read)
        f7 = p7.view(Read)
        h3 = s3.view(Read)
        g1 = q.view(Read)
        g2 = q2.view(Read)
        g3 = q3.view(Read)
        g4 = q4.view(Read)
        h1 = s.view(Read)
        h2 = s2.view(Read)
        i1 = t.view(Read)
        i2 = t2.view(Read)

      for n in l.sites(Dense):
        let k = float64(l.globalLinear(n, UnsetParity))

        assert f1[n] == Real[D]((k + 3.0)/3.0)
        assert f2[n] == Real[D]((k + 7.0)/3.0)
        assert f3[n] == Real[D]((k + 3.0)/(k + 7.0))
        assert f4[n] == Real[D](1.0/(k + 3.0))
        assert f5[n] == Real[D](2.0*(k + 3.0)/((k + 7.0) + (k + 3.0)))
        assert f6[n] == Real[D]((k + 3.0)/2.0)
        assert f7[n] == Real[D](2.0*(k + 3.0))
        assert h3[n][1] == Complex[D](k/2.0, 0.5)
        assert e[n] == Real[D]((k + 7.0)/4.0)
        assert g1[n] == Complex[D]((k + 2.0)/3.0, (1.0 - k)/3.0)
        assert near(g2[n]*Complex[D](1, 2), b[n])
        assert near(g3[n], Complex[D](1))
        assert near(g4[n]*b[n], Complex[D](1))
        for i in 0..<3:
          assert h1[n][i] == Complex[D](k/7.0, float64(i)/7.0)
          assert near(h2[n][i]*Complex[D](1, 2), c[n][i])
          for j in 0..<3:
            let part = Complex[D]((k - float64(j))/7.0, float64(i)/7.0)
            assert i1[n][i, j] == part
            assert i2[n][i, j] == i1[n][i, j]

proc testPreciseDivision[P: static[int]]() {.untyped.} =
  ## A number is rounded to the precision of the field that it divides.
  let l = newLattice([16, 8])
  var
    x = l.newField(Real[P])
    z = l.newField(Vector[Complex[P], 3])

  within Accelerator:
    var
      a = x.view(WriteDiscard)
      b = z.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let k = float64(l.globalLinear(n, UnsetParity) mod 64)

      a[n] = Real[P](k + 1.0)
      for i in 0..<3: b[n][i] = Complex[P](k + 1.0, float64(i) - k)

  within Accelerator:
    let
      third = x/3.0
      inverse = 2.0/x
      one = x/x
      part = z/3.0
    within Host:
      let
        a = x.view(Read)
        b = z.view(Read)
        c = third.view(Read)
        d = inverse.view(Read)
        e = one.view(Read)
        f = part.view(Read)

      for n in l.sites(Dense):
        assert c[n] == a[n]/Real[P](3.0)
        assert d[n] == Real[P](2.0)/a[n]
        assert e[n] == Real[P](1.0)
        for i in 0..<3: assert f[n][i] == b[n][i]/Real[P](3.0)

remix.init()
main()
testUnary()
testGeneric()
testDivision()
testPreciseDivision[H]()
testPreciseDivision[S]()
testPreciseDivision[D]()
remix.finalize()
