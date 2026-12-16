#[
file: tests/smooth/tlifting.nim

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

## Lifted callables have ordinary procedure types. Directions are arguments
## and reverse seeds are applied in the call, so each call stands alone.

import qremix
import std/assertions

proc product(x, y: float64; scale {.fixed.}: float64): float64 {.smooth.} =
  result = scale*x*y

proc ordinary(x: float64): float64 = x + 1.0

proc exercise(
  df: proc (x, dx, y, dy, scale: float64): (float64, float64)
) =
  let
    (value, slope) = df(2.0, 5.0, 3.0, 7.0, 2.0)
    (again, along) = df(4.0, 0.0, 1.0, 1.0, 2.0)
  assert value == 12.0 and slope == 58.0
  assert again == 8.0 and along == 8.0

proc scalars() =
  let
    identity = newFunctor(Identity)
    unmodified = identity.lift(ordinary)
    plain = identity.lift(product)
    tangent = newFunctor(Tangent)
    forward = tangent.lift(product)
    reverse = newFunctor(Cotangent).lift(product)
    gradient = newFunctor(Gradient).lift(product)
    (v, dx, dy) = reverse(2.0, 3.0, 2.0, 4.0)
    (w, gx, gy) = gradient(2.0, 3.0, 2.0)
    linear = newFunctor(Linearization).lift(product)
    normal = newFunctor(GaussNewton).lift(product)
    adjoint = newFunctor(Adjoint, Linearization).lift(product)
    (a, j) = linear(2.0, 3.0, 2.0)
    (b, jj) = normal(2.0, 3.0, 2.0)
    (c, jt) = adjoint(2.0, 3.0, 2.0)
  assert a == v and b == v and c == v
  assert j.apply(5.0) == 30.0 and jt.apply(5.0) == 30.0
  assert jj.apply(5.0) == 180.0
  exercise(forward)
  assert unmodified(2.0) == 3.0 and plain(2.0, 3.0, 2.0) == 12.0
  assert v == 12.0 and dx == 24.0 and dy == 16.0
  assert w == 12.0 and gx == 6.0 and gy == 4.0

type Scalar = Field[Real[D]]

proc scaleBy(x: Scalar; factor: int): Scalar {.smooth.} =
  let a = float64(factor)
  result = x.newLike()
  within Accelerator:
    result = a*x
    tangent = a*x.tangent
  cotangent = proc (sigma: Scalar) =
    within Accelerator: x.cotangent += a*sigma

proc fields() =
  let
    l = newLattice([32])
    forward = newFunctor(Tangent).lift(scaleBy)
    reverse = newFunctor(Cotangent).lift(scaleBy)
  var
    x = l.newField(Real[D])
    dx = x.newLike()
  x.fill(makeReal[D](2))
  dx.fill(makeReal[D](3))
  let
    (point, along) = forward(x, dx, 5)
    (primal, pull) = reverse(x, 5, dx)
  within Host:
    let
      v = point.view(Read)
      d = along.view(Read)
      w = primal.view(Read)
      g = pull.view(Read)
    for n in l.sites(Dense):
      assert v[n] == makeReal[D](10) and w[n] == v[n]
      assert d[n] == makeReal[D](15) and g[n] == d[n]

remix.init()
scalars()
fields()
remix.finalize()
