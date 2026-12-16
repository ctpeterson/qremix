#[
file: tests/smooth/tfunctors.nim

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

## Named functors, call checkpoints and solver-compatible differentials.

import qremix

import std/assertions

proc cube(x: float64; c {.fixed.}: float64): float64 {.smooth.} =
  result = c*x*x*x

proc product(x, y: float64): float64 {.smooth.} =
  result = x*y

var calls {.threadvar.}: int

proc argument(x: float64): float64 =
  inc calls
  result = x

proc broken(x: float64): float64 {.smooth.} =
  inc calls
  result = x*x
  tangent = 2.0*x*x.tangent
  cotangent = proc (sigma: float64) =
    x.cotangent += x*sigma  # Deliberately missing the factor of two.

proc scalars() =
  var
    x = 2.0
    c = 3.0
    g = newFunctor(Gradient)
    f = newFunctor(Tangent)
  f.tangent(x) = 4.0
  let (y, t) = f.apply cube(x, c)
  assert y == newFunctor(Identity).apply(cube(x, c)) and t == 144.0
  let z = g.apply cube(x, c)
  assert z == y and g.wrt(x) == 36.0
  let l = newFunctor(Linearization)
  let (v, j) = l.apply cube(x, c)
  x = 3.0
  c = 5.0
  assert v == y and j.apply(4.0) == 144.0
  assert adj(j).apply(2.0) == 72.0
  assert newFunctor(Adjoint).apply(j).apply(2.0) == 72.0
  assert normal(j).apply(1.0) == 1296.0

  var r = newFunctor(Checkpoint, Cotangent)
  let point = r.apply broken(x)
  assert point == 9.0 and calls == 1
  r.seed(2.0)
  assert r.cotangent(x) == 6.0 and calls == 2
  var check = newFunctor(AdjointCheck)
  check.tangent(x) = 2.0
  check.seed(3.0)
  let
    report = check.apply cube(x, c)
    alias = check.apply product(x, x)
    bad = check.apply broken(x)
  assert report.passes() and report.lhs == 810.0
  assert alias.passes() and alias.lhs == 36.0
  assert not bad.passes() and bad.relativeError == 0.5

  calls = 0
  let
    held = check.apply product(x, argument(5.0))
    zero = check.apply product(x, 0.0)
  assert calls == 1 and held.passes() and held.lhs == 30.0
  assert zero.passes() and zero.relativeError == 0.0
  assert not remixReport(NaN, 0.0).passes()

type Scalar = Field[Real[D]]

proc copied(x: Scalar): Scalar {.smooth.} =
  result := x

proc energy(x: Scalar): float64 {.smooth.} =
  within Accelerator:
    result = inner(x, x)
    tangent = 2.0*inner(x, x.tangent)
  cotangent = proc (sigma: float64) =
    within Accelerator: x.cotangent += (2.0*sigma)*x

proc square(x: Scalar): Scalar {.smooth.} =
  result = x.newLike()
  within Accelerator:
    result = x*x
    tangent = 2.0*x*x.tangent
  cotangent = proc (sigma: Scalar) =
    within Accelerator: x.cotangent += 2.0*x*sigma

proc multiply[F: LinearField; Op: FieldOperator[F]](
  op: Op; dst: var F; src: F
) {.untyped.} =
  op.apply(dst, src)

proc check(x: Scalar; value: int) =
  within Host:
    let a = x.view(Read)
    for n in x.lattice.sites(Dense):
      assert a[n] == makeReal[D](value)

proc fields() =
  let l = newLattice([32])
  var
    x = l.newField(Real[D])
    dx = x.newLike()
    dst = x.newLike()
    r = newFunctor(Checkpoint)
  x.fill(makeReal[D](3))
  dx.fill(makeReal[D](2))
  block:
    var
      forward = newFunctor(Tangent)
      reverse = newFunctor(Cotangent)
      other = l.newField(Real[D], layout = Lexicographic)
    forward.tangent(x) := dx
    other.fill(makeReal[D](4))
    forward.tangent(x) := other
    assert forward.tangent(x).fieldLayout == x.fieldLayout
    assert not sameStorage(forward.tangent(x), other)
    other.fill(makeReal[D](7))
    let (primal, along) = forward.apply copied(x)
    discard reverse.apply copied(x)
    reverse.seed(dx)
    check(primal, 3)
    check(along, 4)
    check(reverse.cotangent(x), 2)
  block:
    # Different domain and range catch a forward action used as its adjoint.
    let
      (e, row) = newFunctor(Linearization).apply energy(x)
      (v, col) = newFunctor(Adjoint, Linearization).apply energy(x)
      (w, gram) = newFunctor(GaussNewton).apply energy(x)
    assert e == 288.0 and v == e and w == e
    assert row.apply(dx) == 384.0
    check(newFunctor(Adjoint).apply(row).apply(5.0), 30)
    check(col.apply(-1.0), -6)
    check(gram.apply(dx), 2304)
    let recorded = r.apply energy(x)
    r.seed(2.0)
    assert recorded == e
    check(r.cotangent(x), 12)
  let
    (value, j) = newFunctor(Linearization).apply square(x)
    (v, a) = newFunctor(Adjoint, Linearization).apply square(x)
    (w, n) = newFunctor(GaussNewton).apply square(x)
    saved = r.apply square(x)
  r.seed(dx)
  x.fill(makeReal[D](-1))
  check(value, 9)
  check(v, 9)
  check(w, 9)
  check(saved, 9)
  check(r.cotangent(x), 12)
  multiply(j, dst, dx)
  check(dst, 12)
  check(a.apply(dx), 12)
  check(n.apply(dx), 72)
  check(adj(j).apply(dx), 12)

remix.init()
scalars()
fields()
remix.finalize()
