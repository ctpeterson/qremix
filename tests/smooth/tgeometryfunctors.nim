#[
file: tests/smooth/tgeometryfunctors.nim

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

## A noncommuting SU(2) variation and the gauge covariance of transport.

import qremix

type
  Group = SpecialUnitaryMatrix[D, 2]
  AlgebraSite = SpecialUnitaryAlgebraMatrix[D, 2]
  Links = Vector[Group, 2]
  Directions = Vector[AlgebraSite, 2]
  Color = Vector[Complex[D], 2]
  Ambient = Vector[Matrix[Complex[D], 2], 2]

proc action(
  u: Field[Links]; b {.fixed.}: Field[Ambient]
): float64 {.smooth.} =
  var
    y = u.lattice.newField(Ambient)
    grad = y.newLike()
  eachLink(y, u, general, 2)
  within Accelerator:
    result = inner(y, b) + 0.5*norm2(y)
    grad = y + b
    tangent = inner(u.tangent, grad)
  cotangent = proc (scale: float64) =
    within Accelerator: u.cotangent += scale*grad

proc action(
  pass: HessianPass; u: Field[Links]; b: Field[Ambient]
): (Field[Ambient], Differential[Field[Ambient], Field[Ambient]]) =
  var g = u.lattice.newField(Ambient)
  eachLink(g, u, general, 2)
  within Accelerator: g += b
  let product = proc (du: Field[Ambient]): Field[Ambient] {.closure.} =
    result = du.newLike()
    result := du
  (move(g), newDifferential(product, product))

proc copyGroup(g: Field[Group]): Field[Group] {.smooth.} =
  result := g
  tangent := g.tangent
  cotangent = proc (sigma: Field[Matrix[Complex[D], 2]]) =
    within Accelerator: g.cotangent += sigma

proc turn(
  u: Field[Links]; x: Field[Directions]; eps: float64
): Field[Links] =
  let l = u.lattice
  result = u.newLike()
  within Accelerator:
    let
      a = u.view(Read)
      b = x.view(Read)
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      for mu in 0..<2: w[n][mu] = exp(eps*b[n][mu])*a[n][mu]

proc check(l: Lattice[RemixLanes]) =
  var
    u = l.newField(Links)
    g = l.newField(Group)
    x = l.newField(Directions)
    y = l.newField(AlgebraSite)
    v = l.newField(Color)
    b = l.newField(Ambient)
    rng = l.newRNGField(Philox4x64, 1241'u64)
  haar(rng, u)
  haar(rng, g)
  gaussianAlgebra(rng, x)
  gaussianAlgebra(rng, y)
  rng.gaussian(v)
  rng.gaussian(b)
  var
    forward = newFunctor(LieTangent)
    reverse = newFunctor(LieCotangent)
    gradient = newFunctor(LieGradient)
  forward.tangent(u, x)
  let
    (point, slope) = forward.apply action(u, b)
    energy = gradient.apply action(u, b)
    force = gradient.wrt(u)
    recorded = reverse.apply action(u, b)
  reverse.seed(2.0)
  let cot = reverse.cotangent(u)
  let
    eps = 1.0e-5
    up = turn(u, x, eps)
    um = turn(u, x, -eps)
    plus = gradient.apply action(up, b)
    fp = gradient.wrt(up)
    minus = gradient.apply action(um, b)
    fm = gradient.wrt(um)
  require(abs(point - energy) + abs(point - recorded) < 1.0e-10,
          "wrong group action")
  require(abs((plus - minus)/(2.0*eps) - slope) < 1.0e-7,
          "wrong group derivative")
  within Accelerator:
    require(abs(inner(force, x) - slope) < 1.0e-10, "Lie gradient")
    require(abs(inner(cot, x) - 2.0*slope) < 1.0e-10, "Lie cotangent")

  var curvature = newFunctor(Tangent, LieGradient)
  curvature.tangent(u, x)
  let (f, df) = curvature.apply action(u, b)
  var err = f.newLike()
  within Accelerator:
    err = f - force
    require(norm2(err) < 1.0e-21, "right-trivialized gradient")
    err = (0.5/eps)*(fp - fm) - df
    require(norm2(err) < 1.0e-14, "projected force derivative")

  let pointCopy = reverse.apply copyGroup(g)
  reverse.seed(pointCopy, y)
  let pulled = reverse.cotangent(g)
  var error = y.newLike()
  within Accelerator:
    error = pulled - y
    require(norm2(error) < 1.0e-21, "group output cotangent")

  let
    gauge = newFunctor(GaugeTransform)
    d = newFunctor(CovariantDerivative)
    gu = gauge.apply(g, u)
    gv = gauge.apply(g, v)
  var diff = v.newLike()
  within Accelerator:
    diff = gv - v
    require(norm2(diff) > 0.0, "gauge transformation did nothing")
    require(abs(norm2(gv) - norm2(v)) < 1.0e-10, "gauge norm")
  for mu in 0..<2:
    let
      a = d.apply(gu, gv, mu, 0.5)
      unit = d.apply(gu, gv, mu)
      c = gauge.apply(g, d.apply(u, v, mu, 0.5))
    within Accelerator:
      diff = a - 2.0*unit
      require(norm2(unit) > 0.0 and norm2(diff) < 1.0e-21, "spacing")
      diff = a - c
      require(norm2(diff) < 1.0e-21, "covariant derivative")

remix.init()
check(newLattice([16, 8]))
remix.finalize()
