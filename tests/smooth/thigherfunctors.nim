#[
file: tests/smooth/thigherfunctors.nim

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

## Taylor coefficients and directional second derivatives.

import qremix

import std/assertions

proc cube(x: float64): float64 {.smooth.} =
  result = x*x*x

proc action(x: float64; coupling {.fixed.}: float64): float64 {.smooth.} =
  result = cube(x) + coupling*x

proc energy(x, y: float64): float64 {.smooth.} =
  result = x*x*y

proc reciprocal(x: float64): float64 {.smooth.} =
  result = 1.0/(1.0 - x)

proc scalars() =
  var
    x = 2.0
    y = 5.0
    jet = newFunctor(Jet, order = 4)
    curvature = newFunctor(Tangent, Gradient)
    mixed = compose(newFunctor(Tangent), newFunctor(Tangent))

  jet.tangent(x) = 3.0
  jet.tangent(y) = 12.0
  let series = jet.apply cube(x)
  assert series[0] == 8.0 and series[1] == 36.0 and series[2] == 54.0
  assert series[3] == 27.0 and series[4] == 0.0
  let r = jet.apply action(x, y)
  assert r[0] == 18.0 and r[1] == 51.0
  assert r[2] == 54.0 and r[3] == 27.0 and r[4] == 0.0

  curvature.tangent(x) = 3.0
  let (gradient, variation) = curvature.apply action(x, 5.0)
  assert gradient == 17.0 and variation == 36.0

  # For x²y, two independently seeded axes give the cross derivative 2x.
  mixed.tangent(x) = 1.0
  mixed.secondTangent(y) = 1.0
  let d = mixed.apply energy(x, y)
  assert d[0][0] == 20.0 and d[0][1] == 20.0
  assert d[1][0] == 4.0 and d[1][1] == 4.0

  let hess = newFunctor(Hessian)
  let (g, h) = hess.apply action(x, y)
  x = 0.0
  assert g == 17.0 and h.apply(2.0) == 24.0
  assert adj(h).apply(-3.0) == -36.0
  jet.tangent(x) = 2.0
  let q = jet.apply reciprocal(x)
  assert q[0] == 1.0 and q[1] == 2.0 and q[2] == 4.0
  assert q[3] == 8.0 and q[4] == 16.0

type Scalar = Field[Real[D]]

proc slope(x: Scalar): Scalar {.smooth.} =
  result = x.newLike()
  within Accelerator:
    result = x*x
    tangent = 2.0*x*x.tangent
  cotangent = proc (sigma: Scalar) =
    within Accelerator: x.cotangent += 2.0*x*sigma

proc squareSeries(x, dx: Scalar): array[3, Scalar] =
  result = [x.newLike(), x.newLike(), x.newLike()]
  within Accelerator:
    result[0] = x*x
    result[1] = 2.0*x*dx
    result[2] = dx*dx

template slope(jet: var JetFunctor[2]; x: Scalar): untyped {.untyped.} =
  squareSeries(x, jet.tangent(x))

proc cross(dx, dy: Scalar): Scalar =
  result = dx.newLike()
  within Accelerator: result = 2.0*dx*dy

template slope(m: var MixedFunctor; x: Scalar): untyped {.untyped.} =
  cross(m.tangent(x), m.secondTangent(x))

proc potential(x: Scalar): float64 {.smooth.} =
  let grad = slope(x)
  within Accelerator:
    result = innerProduct(x, grad)/3.0
    tangent = innerProduct(x.tangent, grad)
  cotangent = proc (sigma: float64) =
    within Accelerator: x.cotangent += sigma*grad

proc potential(
  pass: HessianPass; x: Scalar
): (Scalar, Differential[Scalar, Scalar]) =
  let linearize = newFunctor(Linearization)
  linearize.apply slope(x)

proc fields() =
  let l = newLattice([32])
  var
    x = l.newField(Real[D])
    dx = x.newLike()
    jet = newFunctor(Jet, order = 2)
    mixed = newFunctor(Tangent, Tangent)
    curvature = compose(newFunctor(Tangent), newFunctor(Gradient))
  x.fill(makeReal[D](3))
  dx.fill(makeReal[D](2))
  jet.tangent(x) := dx
  mixed.tangent(x) := dx
  mixed.secondTangent(x) := x
  curvature.tangent(x) := dx
  let
    series = jet.apply slope(x)
    variation = mixed.apply slope(x)
    (g, hv) = curvature.apply potential(x)
    hess = newFunctor(Hessian)
    (grad, h) = hess.apply potential(x)
  x.fill(makeReal[D](-1))
  let image = h.apply(dx)
  within Host:
    let
      a = g.view(Read)
      b = hv.view(Read)
      c = grad.view(Read)
      d = image.view(Read)
      constant = series[0].view(Read)
      linear = series[1].view(Read)
      quadratic = series[2].view(Read)
      both = variation.view(Read)
    for n in l.sites(Dense):
      assert a[n] == makeReal[D](9) and c[n] == a[n]
      assert b[n] == makeReal[D](12) and d[n] == b[n]
      assert constant[n] == a[n] and linear[n] == b[n]
      assert quadratic[n] == makeReal[D](4)
      assert both[n] == makeReal[D](12)

remix.init()
scalars()
fields()
remix.finalize()
