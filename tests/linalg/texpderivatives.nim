#[
file: tests/linalg/texpderivatives.nim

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

## The derivatives of expderivatives.nim at algebra elements and matrices
## made from a hash of the site, in packed loops: dexp against the series
## Σ ad_x^k(y)/(k + 1)!, dexpInverse inverts dexp, the coordinate forms act on
## coordinates as dexp and its inverse do, the second derivative agrees with
## central differences of expTangent, and the log-Jacobian agrees with the
## determinant of the Jacobian of u → e^(P(u s)) u by central differences of
## coordinates, its tangent with central differences, and its cotangent with
## its tangent.

import std/math
import qremix
import qremix/linalg/expderivatives
import qremix/linalg/exponentials
import qremix/linalg/logarithms
import qremix/linalg/algebraprojections
import qremix/linalg/inverses
import qremix/linalg/generators
import exponentialchecks

func series[T; N: static[int]; G, H](
  x: Matrix[T, N, G];
  y: Matrix[T, N, H]
): Matrix[T, N] {.untyped.} =
  ## Σ_k ad_x^k(y)/(k + 1)! to 40 terms
  var
    term = general(y)
    factor = 1.0
  result = general(y)
  for k in 1..40:
    term = general(x)*term - term*general(x)
    factor = factor/float64(k + 1)
    result = result + factor*term

proc checkDerivatives[E; N: static[int]; G](
  l: Lattice[RemixLanes];
  m: typedesc[Matrix[E, N, G]];
  name: string;
  allowance, differences: float64
) {.untyped.} =
  type X = Matrix[E, N, Algebra[G]]
  var
    xs = l.newField(X)
    ys = l.newField(X)
    ps = l.newField(Matrix[E, N])
    qs = l.newField(Matrix[E, N])
    errors = l.newField(Vector[realOf(E), 8])
  within Host:
    var
      x = xs.view(WriteDiscard)
      y = ys.view(WriteDiscard)
      a = ps.view(WriteDiscard)
      b = qs.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      x[n] = lieAlgebraProjection(
        direction(Matrix[E, N], site, 0), Matrix[E, N, G]
      )
      y[n] = lieAlgebraProjection(
        direction(Matrix[E, N], site, 1), Matrix[E, N, G]
      )
      a[n] = direction(Matrix[E, N], site, 2)
      b[n] = direction(Matrix[E, N], site, 3)
  within Accelerator:
    let
      x = xs.view(Read)
      y = ys.view(Read)
      a = ps.view(Read)
      b = qs.view(Read)
    var r = errors.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let
        h = 1e-4
        z = dexp(x[n], y[n])
        reference = series(x[n], y[n])
        dexpError = norm2(z - reference)/norm2(reference)
        inverted = norm2(dexpInverse(x[n], z) - general(y[n]))/norm2(y[n])
        cy = coordinates(y[n])
        cz = coordinates(lieAlgebraProjection(z, Matrix[E, N, G]))
        forward = norm2(dexpCoordinates(x[n])*cy - cz)/norm2(cz)
        backward = norm2(dexpInverseCoordinates(x[n])*cz - cy)/norm2(cy)
        second = expSecondTangent(x[n], a[n], b[n])
        fd = (1.0/(2.0*h))*(expTangent(general(x[n]) + h*b[n], a[n]) -
                            expTangent(general(x[n]) - h*b[n], a[n]))
        secondError = norm2(second - fd)/norm2(second)
      var w = default(Vector[typeof(dexpError), 8])
      w[0] = dexpError
      w[1] = inverted
      w[2] = forward
      w[3] = backward
      w[4] = secondError
      r[n] = w
  var worst = default(array[5, float64])
  within Host:
    let r = errors.view(Read)
    for k in 0..<5:
      worst[k] = reduce(max) for n in l.sites(Dense):
        return sqrt(widened(r[n][k]).re)
  let
    tolerance = allowance*roundoff(E)
    names = ["dexp", "dexpInverse", "dexpCoordinates",
             "dexpInverseCoordinates", "second derivative"]
  for k in 0..<5:
    let bound = (if k == 4: differences else: tolerance)
    expect(worst[k] <= bound, name & " " & names[k] & ": " & $worst[k])
  print name, ": dexp ", worst[0], ", dexpInverse ", worst[1],
    ", coordinates ", worst[2], ", inverse coordinates ", worst[3],
    ", second derivative ", worst[4], "; tolerance ", tolerance,
    ", for differences ", differences

proc checkJacobian[E; N: static[int]; G](
  l: Lattice[RemixLanes];
  m: typedesc[Matrix[E, N, G]];
  name: string;
  differences: float64
) {.untyped.} =
  ## u = e^x, m = u s with s general; the Jacobian of Φ(u) = e^(P(u s)) u
  ## by central differences of log(Φ(e^(±h t_c) u) Φ(u)†)
  type U = Matrix[E, N, G]
  const k = algebraDimension(U)
  var
    us = l.newField(U)
    ss = l.newField(Matrix[E, N])
    ds = l.newField(Matrix[E, N])
    errors = l.newField(Vector[realOf(E), 4])
  within Host:
    var
      u = us.view(WriteDiscard)
      s = ss.view(WriteDiscard)
      d = ds.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      u[n] = exp(lieAlgebraProjection(
        direction(Matrix[E, N], site, 0), Matrix[E, N, G]
      ))
      s[n] = direction(Matrix[E, N], site, 1)
      d[n] = direction(Matrix[E, N], site, 2)
  within Accelerator:
    let
      u = us.view(Read)
      s = ss.view(Read)
      d = ds.view(Read)
    var r = errors.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let
        h = 1e-5
        mm = general(u[n])*s[n]
        t = generators(Matrix[typeof(mm.data[0][0]), N, G])
        value = expProjectionLogJacobian(mm, U)
        image = general(exp(lieAlgebraProjection(mm, U)))*general(u[n])
      var jacobian = default(Matrix[typeof(value), k, General])
      for c in 0..<k:
        let
          shift = h*general(t[c])
          up = general(exp(trusted(Matrix[E, N, Algebra[G]], shift)))*
               general(u[n])
          down = general(exp(trusted(Matrix[E, N, Algebra[G]], -shift)))*
                 general(u[n])
          iu = general(exp(lieAlgebraProjection(up*s[n], U)))*up
          id = general(exp(lieAlgebraProjection(down*s[n], U)))*down
          lu = log(trusted(U, iu*adj(image)))
          ld = log(trusted(U, id*adj(image)))
          column = (1.0/(2.0*h))*(coordinates(lu) - coordinates(ld))
        for b in 0..<k: jacobian.data[b][c] = column.data[b]
      let
        reference = logDeterminant(jacobian)
        valueError = (value - reference)*(value - reference)/
                     (1.0 + reference*reference)
        tangent = expProjectionLogJacobianTangent(mm, d[n], U)
        g = 1e-4
        fd = (1.0/(2.0*g))*(expProjectionLogJacobian(mm + g*d[n], U) -
                            expProjectionLogJacobian(mm - g*d[n], U))
        tangentError = (tangent - fd)*(tangent - fd)/(1.0 + tangent*tangent)
        sigma = 0.7 + 0.0*value
        c = expProjectionLogJacobianCotangent(mm, sigma, U)
        pairs = sigma*tangent - redot(c, d[n])
        cotangentError = pairs*pairs/(1.0 + sigma*sigma*tangent*tangent)
      var w = default(Vector[typeof(valueError), 4])
      w[0] = valueError
      w[1] = tangentError
      w[2] = cotangentError
      r[n] = w
  var worst = default(array[3, float64])
  within Host:
    let r = errors.view(Read)
    for q in 0..<3:
      worst[q] = reduce(max) for n in l.sites(Dense):
        return sqrt(widened(r[n][q]).re)
  let names = ["log-Jacobian", "tangent", "cotangent"]
  for q in 0..<3:
    let bound = (if q == 2: 100.0*roundoff(E) else: differences)
    expect(worst[q] <= bound, name & " " & names[q] & ": " & $worst[q])
  print name, ": log-Jacobian ", worst[0], ", tangent ", worst[1],
    ", cotangent ", worst[2], "; for differences ", differences

proc run() =
  let l = newLattice([4, 4, 4, 4])
  checkDerivatives(l, SpecialUnitaryMatrix[D, 2], "su(2) D", 100.0, 1e-7)
  checkDerivatives(l, SpecialUnitaryMatrix[D, 3], "su(3) D", 100.0, 1e-7)
  checkDerivatives(l, SpecialOrthogonalMatrix[D, 3], "so(3) D", 100.0, 1e-7)
  checkDerivatives(l, SymplecticMatrix[D, 4], "sp(4) D", 100.0, 1e-7)
  checkJacobian(l, SpecialUnitaryMatrix[D, 3], "SU(3) D", 1e-7)
  checkJacobian(l, SpecialUnitaryMatrix[D, 2], "SU(2) D", 1e-7)
  require(failures() == 0, "texpderivatives: some checks failed")
  print "texpderivatives: every check of the derivatives passed"

remix.init()
run()
remix.finalize()
