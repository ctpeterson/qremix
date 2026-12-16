#[
file: tests/field/tupdates.nim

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

## Check operators that change fields, and the values of sites, in place.

import qremix
import qremix/backend/memory

import std/assertions

type
  V = Vector[Complex[D], 3]
  M = Matrix[Complex[D], 3]

proc counted(calls: var int; i: int): int =
  inc calls
  i

proc testFields(packed: bool) =
  let l = newLattice([8, 4, 4, 8])
  var
    x =
      if packed: l.newField(Real[D])
      else: l.newField(Real[D], layout = Lexicographic)
    y = l.newField(Real[D])
    v = l.newField(V)
    u = l.newField(M)
    w = v.newLike()

  x.fill(makeReal[D](3))
  y.fill(makeReal[D](5))
  within Accelerator:
    var
      a = v.view(WriteDiscard)
      b = u.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      for i in 0..<3:
        a[n][i] = makeComplex[D](float64(i), 1.0)
        for j in 0..<3: b[n][i, j] = makeComplex[D](float64(i - j), 2.0)
  w.copyField(v)

  within Accelerator:
    x += y
    x -= 0.5*y
    x *= 4.0
    x /= 2.0
    x += 1.0
    x -= 3.0
    v += w
    v *= 0.5
    v -= u*w
    u -= 2.0
    u *= u

  # Outside of a context too
  x += y*y
  x /= y

  within Host:
    let
      a = x.view(Read)
      b = v.view(Read)
      c = u.view(Read)

    for n in l.sites(Dense):
      let first = (3.0 + 5.0 - 2.5)*4.0/2.0 + 1.0 - 3.0
      var
        m = default(M)
        z = default(V)

      for i in 0..<3:
        z[i] = makeComplex[D](float64(i), 1.0)
        for j in 0..<3: m[i, j] = makeComplex[D](float64(i - j), 2.0)
      assert a[n] == makeReal[D]((first + 25.0)/5.0)
      assert b[n] == (z + z)*0.5 - m*z
      for i in 0..<3: m[i, i] = m[i, i] - 2.0
      let square = m*m
      for i in 0..<3:
        for j in 0..<3: assert c[n][i, j] == square[i, j]

proc testElements() =
  # A momentum update reads its own result. Use different values in every
  # element and lane, including in the mask that chooses the next update.
  type Links = Vector[Matrix[Complex[D], 2], 3]
  let
    l = newLattice([16, 8])
    x = l.coordinate(0)
  var
    p = l.newField(Links)
    f = p.newLike()

  within Accelerator:
    var
      a = p.view(WriteDiscard)
      b = f.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let k = float64(l.globalLinear(n, UnsetParity))
      var
        u = default(Links)
        v = default(Links)
      for d in 0..<3:
        for i in 0..<2:
          for j in 0..<2:
            let t = float64(4*d + 2*i + j)
            u.data[d][i, j] = makeComplex[D](k, t)
            v.data[d][i, j] = makeComplex[D](t, k)
      a[n] = u
      b[n] = v

  within Accelerator:
    p = 0.5*f + p*2.0
    p = if x mod 2 == 0: -conj(p) else: p - f/2.0
  within Host:
    let
      a = p.view(Read)
      c = x.view(Read)
    for n in l.sites(Dense):
      let k = float64(l.globalLinear(n, UnsetParity))
      for d in 0..<3:
        for i in 0..<2:
          for j in 0..<2:
            let
              t = float64(4*d + 2*i + j)
              expected =
                if c[n] mod 2 == 0:
                  makeComplex[D](-2.0*k - 0.5*t, 2.0*t + 0.5*k)
                else: makeComplex[D](2.0*k, 2.0*t)
            assert a[n][d][i, j] == expected

  # A constant tensor is a whole branch of a choice. A number added to a
  # matrix changes only its diagonal, including when it is on the left.
  var
    m = default(M)
    q = l.newField(M)
  for i in 0..<3:
    for j in 0..<3: m[i, j] = makeComplex[D](i + 1, j + 1)
  q.fill(m)
  within Accelerator:
    q = if x < 8: q*2.0 else: m
    q = if x mod 2 == 0: q + 3.0 else: 3.0 - q
  within Host:
    let
      a = q.view(Read)
      c = x.view(Read)
    for n in l.sites(Dense):
      let factor = if c[n] < 8: 2.0 else: 1.0
      for i in 0..<3:
        for j in 0..<3:
          let
            v = factor*m[i, j]
            r = if c[n] mod 2 == 0: v else: -v
          assert a[n][i, j] == (if i == j: r + 3.0 else: r)

proc updated(x: var Field[Real[D]]; y: Field[Real[D]]): int =
  let first = newIdentity()

  within Accelerator: x += 2.0*y - x
  newIdentity() - first

proc assigned(x: var Field[Real[D]]; y: Field[Real[D]]): int =
  let first = newIdentity()

  within Accelerator: x = x + 2.0*y - x
  newIdentity() - first

proc testFusion() =
  ## An update makes no fields for what it adds.
  let l = newLattice([8, 8])
  var
    x = l.newField(Real[D])
    y = l.newField(Real[D])

  x.fill(makeReal[D](3))
  y.fill(makeReal[D](5))
  when not defined(remixNoFusion):
    # It has a context of its own.
    assert updated(x, y) == assigned(x, y) + 1
  else: discard updated(x, y) + assigned(x, y)
  assert sum(x).toDouble == 10.0*float64(l.globalSites)

proc testSequence() =
  let l = newLattice([8, 8])
  var
    x: seq[Field[V]] = @[]
    y: seq[Field[V]] = @[]

  for mu in 0..<2:
    x.add l.newField(V)
    y.add l.newField(V)
    within Accelerator:
      var
        a = x[mu].view(WriteDiscard)
        b = y[mu].view(WriteDiscard)

      parallel for n in l.sites(Dense):
        for i in 0..<3:
          a[n][i] = makeComplex[D](float64(i))
          b[n][i] = makeComplex[D](1)

  within Accelerator:
    for mu in 0..<2: x[mu] += 0.5*y[mu]
  for mu in 0..<2: x[mu] *= 2.0

  for mu in 0..<2:
    within Host:
      let a = x[mu].view(Read)

      for n in l.sites(Dense):
        for i in 0..<3: assert a[n][i] == makeComplex[D](2.0*float64(i) + 1.0)

proc testKernels() =
  let l = newLattice([8, 4, 4, 8])
  var
    x = l.newField(Real[D])
    v = l.newField(V)
    u = l.newField(M)
    s = l.newField(Vector[V, 4])

  template check(where, domain: untyped) {.untyped.} =
    within where:
      var
        a1 = x.view(WriteDiscard)
        b1 = v.view(WriteDiscard)
        c1 = u.view(WriteDiscard)
        d1 = s.view(WriteDiscard)

      parallel for n in l.sites(Dense):
        a1[n] = makeReal[D](2)
        for i in 0..<3:
          b1[n][i] = makeComplex[D](float64(i), 1.0)
          for j in 0..<3: c1[n][i, j] = makeComplex[D](float64(i - j), 2.0)
          for k in 0..<4: d1[n][k][i] = makeComplex[D](1.0, float64(k))
    within where:
      var
        a2 = x.view(Write)
        b2 = v.view(Write)
        c2 = u.view(Write)
        d2 = s.view(Write)

      parallel for n in l.sites(domain):
        a2[n] += a2[n]
        a2[n] *= 3.0
        a2[n] -= 2.0
        a2[n] /= 5.0
        b2[n] += b2[n]
        b2[n][1] *= 2.0
        b2[n][(1 + 1) mod 3] -= b2[n][0]
        c2[n][0, 1] += 1.0
        c2[n] -= c2[n]*c2[n]
        d2[n][2][1] += 4.0
        var t = b2[n][0]
        t += t
        t *= 2.0
        b2[n][0] += t
        var total = 0.0
        for k in 0..<4: total += float64(k)
        for k in 1..3: d2[n][k][0] += total
    within Host:
      let
        a3 = x.view(Read)
        b3 = v.view(Read)
        c3 = u.view(Read)
        d3 = s.view(Read)

      for n in l.sites(Dense):
        assert a3[n] == makeReal[D](2)
        assert b3[n][0] == makeComplex[D](0, 10)
        assert b3[n][1] == makeComplex[D](4, 4)
        assert b3[n][2] == makeComplex[D](4, 0)
        var m = default(M)
        for i in 0..<3:
          for j in 0..<3: m[i, j] = makeComplex[D](float64(i - j), 2.0)
        m[0, 1] += 1.0
        m -= m*m
        for i in 0..<3:
          for j in 0..<3: assert norm2(c3[n][i, j] - m[i, j]).toDouble < 1e-24
        assert d3[n][0][0] == makeComplex[D](1, 0)
        assert d3[n][2][0] == makeComplex[D](7, 2)
        assert d3[n][2][1] == makeComplex[D](5, 2)

  check(Accelerator, Packed)
  check(Accelerator, Dense)
  check(Host, Packed)
  check(Host, Dense)

  # An index is evaluated once.
  within Host:
    var
      b = v.view(WriteDiscard)
      list = [1, 2, 3]
      calls = 0

    for n in l.sites(Dense):
      for i in 0..<3: b[n][i] = makeComplex[D](0)
      b[n][counted(calls, 1)] += 1.0
      list[counted(calls, 0)] += 1
      list[2] *= 1
    assert calls == 2*l.localSites
    assert list[0] == 1 + l.localSites
    assert list[2] == 3

proc testNames() =
  var
    target = makeComplex[D](1, 2)
    p = makeComplex[D](1)

  p += target
  target *= target
  target -= p*target
  assert p == makeComplex[D](2, 2)
  assert target ==
    makeComplex[D](-3, 4) - makeComplex[D](2, 2)*makeComplex[D](-3, 4)

remix.init()
testNames()
testFields(true)
testFields(false)
testElements()
testFusion()
testSequence()
testKernels()
remix.finalize()
