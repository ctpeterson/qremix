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
## coordinates. The log-Jacobian, its tangent and its cotangent agree with
## the k × k form J = 1 + φ(-ad_F) D, with φ and its tangent by their Taylor
## series, within a multiple of cond₁(J) ε, the accuracy of the function;
## the cotangent agrees with the tangent, and the tangent with central
## differences whose error falls fourfold as the step halves. These hold at
## general m and at m where F = P(m) is zero or has equal or nearly equal
## eigenvalues; from 3 × 3, where the log-Jacobian is formed by columns,
## and above 4 × 4, where its tangent and cotangent are too, at SU(3), SU(5)
## and SU(8), and at SU(12) on the host without the k × k form.

import std/math
import qremix
import qremix/linalg/expderivatives
import qremix/linalg/exponentials
import qremix/linalg/logarithms
import qremix/linalg/algebraprojections
import qremix/linalg/inverses
import qremix/linalg/scalars
import qremix/linalg/basics
import qremix/linalg/adjoint
import qremix/linalg/generators
import exponentialchecks

func series[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  y: TaggedMatrix[T, N, H]
): Matrix[T, N] {.acceleratorInline.} =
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
  m: typedesc[TaggedMatrix[E, N, G]];
  name: string;
  allowance, differences: float64
) {.untyped.} =
  type X = TaggedMatrix[E, N, Algebra[G]]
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
        direction(Matrix[E, N], site, 0), TaggedMatrix[E, N, G]
      )
      y[n] = lieAlgebraProjection(
        direction(Matrix[E, N], site, 1), TaggedMatrix[E, N, G]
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
        cz = coordinates(lieAlgebraProjection(z, TaggedMatrix[E, N, G]))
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
      worst[k].reduce(max) for n in l.sites(Dense):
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

# A reference for the log-Jacobian: J = 1 + φ(-ad_F) D in the k × k form,
# as expProjectionLogJacobian forms it at 2 × 2 and its tangent and cotangent
# up to 4 × 4, with φ and its tangent by their Taylor series rather than by
# scaling and squaring, on the host.

func phiSeries[T; K: static[int]](a: Matrix[T, K]): Matrix[T, K] =
  ## φ(a) = Σ_j a^j/(j + 1)! by its first 41 terms, for a of norm below
  ## about 5, where the rest is below the rounding of double precision
  var c = 1.0
  for j in 1..41: c = c/float64(j)
  result = c*identity(Matrix[T, K])
  for j in countdown(39, 0):
    c = c*float64(j + 2)
    result = productOf(a, result) + c

func phiSeries[T; K: static[int]](
  a, da: Matrix[T, K]
): (Matrix[T, K], Matrix[T, K]) =
  ## The same with its tangent along da
  var c = 1.0
  for j in 1..41: c = c/float64(j)
  var
    p = c*identity(Matrix[T, K])
    dp = 0.0*da
  for j in countdown(39, 0):
    c = c*float64(j + 2)
    dp = productOf(da, p) + productOf(a, dp)
    p = productOf(a, p) + c
  (p, dp)

proc squareForm[E; N: static[int]; G](
  target: typedesc[TaggedMatrix[E, N, G]];
  mm, dm: Matrix[E, N];
  sigma: float64
): (float64, float64, Matrix[E, N], float64) {.untyped.} =
  ## ln |det J|, its tangent along dm, its cotangent of sigma and the 1-norm
  ## condition of J, in the k × k form
  type
    U = TaggedMatrix[E, N, G]
    R = realOf(E)
  const k = algebraDimension(U)
  let
    f = lieAlgebraProjection(mm, U)
    df = lieAlgebraProjection(dm, U)
    t = generators(U)
    ad = general(adjointAction(f))
  var
    d = default(Matrix[R, tensorExtent(k)])
    dd = default(Matrix[R, tensorExtent(k)])
  for c in 0..<k:
    let
      x = coordinates(lieAlgebraProjection(general(t[c])*mm, U))
      dx = coordinates(lieAlgebraProjection(general(t[c])*dm, U))
    for b in 0..<k:
      d.data[b][c] = x.data[b]
      dd.data[b][c] = dx.data[b]
  let
    (phi, dphi) = phiSeries(-ad, -general(adjointActionTangent(f, df)))
    j = 1.0 + productOf(phi, d)
    ji = inverse(j)
    dj = productOf(dphi, d) + productOf(phi, dd)
  var tangent = 0.0
  for a in 0..<k:
    for b in 0..<k: tangent += (ji.data[a][b]*dj.data[b][a]).value
  let
    gamma = sigma*transpose(ji)
    lambda = productOf(transpose(phi), gamma)
    (unused, xi) = phiSeries(-transpose(ad), productOf(gamma, transpose(d)))
  var g = -general(lieAlgebraProjection(adjointActionCotangent(f, xi), U))
  for b in 0..<k:
    for c in 0..<k:
      g = g + (2.0*lambda.data[b][c].value)*(adj(general(t[c]))*general(t[b]))
  var
    nj = 0.0
    nji = 0.0
  for c in 0..<k:
    var
      sj = 0.0
      sji = 0.0
    for b in 0..<k:
      sj += abs(j.data[b][c].value)
      sji += abs(ji.data[b][c].value)
    nj = max(nj, sj)
    nji = max(nji, sji)
  (logDeterminant(j).value, tangent, g, nj*nji)

proc fillPoints[E; N: static[int]; G](
  l: Lattice[RemixLanes];
  us: var Field[TaggedMatrix[E, N, G]];
  ss, ds: var Field[Matrix[E, N]];
  kind: int
) {.untyped.} =
  ## u = e^x and m = u s: s general at kind 0, and s = u† h otherwise, so
  ## that m = h; h Hermitian at kind 1, so that F = P(m) = 0, and h + i
  ## diag(θ) with θ in equal pairs at kind 2 and in pairs 1e-7 apart at kind
  ## 3, so that F has equal or nearly equal eigenvalues; d general
  within Host:
    var
      u = us.view(WriteDiscard)
      s = ss.view(WriteDiscard)
      d = ds.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        x = exp(lieAlgebraProjection(
          direction(Matrix[E, N], site, 0), TaggedMatrix[E, N, G]
        ))
        a = direction(Matrix[E, N], site, 1)
      var h = a + adj(a)
      for j in 0..<N:
        var theta = 0.0
        if kind >= 2: theta = float64(j div 2)
        if kind == 3: theta = theta + 1e-7*float64(j mod 2)
        h[j, j] = h[j, j] + entry(E, 0.0, theta)
      u[n] = x
      s[n] = a
      if kind >= 1: s[n] = adj(general(x))*h
      d[n] = direction(Matrix[E, N], site, 2)

proc largest[T; K: static[int]](
  l: Lattice[RemixLanes];
  errors: Field[Vector[T, K]];
  q: int
): float64 {.untyped.} =
  ## The largest of entry q of errors
  within Host:
    let r = errors.view(Read)
    result.reduce(max) for n in l.sites(Dense):
      return widened(r[n][q]).re

const kinds = ["m = u s", "F = 0", "equal eigenvalues",
               "nearly equal eigenvalues"]

proc jacobianOnAccelerator[E; N: static[int]; G; R](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  us: Field[TaggedMatrix[E, N, G]];
  ss, ds: Field[Matrix[E, N]];
  values: var Field[Vector[R, 4]];
  tangents: var Field[Vector[R, 1]];
  cotangents: var Field[Matrix[E, N]];
  step: float64
) {.untyped.} =
  ## The tangent of the log-Jacobian at m = u s along d; the log-Jacobian
  ## with its central differences along d of the site's step h and half of
  ## it, and h, step/(1 + 10 step |tangent|); and its cotangent of 0.7, each
  ## in a launch of its own to keep launches short
  type U = TaggedMatrix[E, N, G]
  within Accelerator:
    let
      u = us.view(Read)
      s = ss.view(Read)
      d = ds.view(Read)
    var t = tangents.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let tangent = expProjectionLogJacobianTangent(general(u[n])*s[n], d[n], U)
      var w = default(Vector[typeof(tangent), 1])
      w[0] = tangent
      t[n] = w
  within Accelerator:
    let
      u = us.view(Read)
      s = ss.view(Read)
      d = ds.view(Read)
      t = tangents.view(Read)
    var v = values.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let
        mm = general(u[n])*s[n]
        value = expProjectionLogJacobian(mm, U)
        h = step/(1.0 + (10.0*step)*abs(t[n][0]))
      var w = default(Vector[typeof(value), 4])
      w[0] = value
      w[1] = (0.5/h)*(expProjectionLogJacobian(mm + h*d[n], U) -
                      expProjectionLogJacobian(mm - h*d[n], U))
      w[2] = (1.0/h)*(expProjectionLogJacobian(mm + (0.5*h)*d[n], U) -
                      expProjectionLogJacobian(mm - (0.5*h)*d[n], U))
      w[3] = h
      v[n] = w
  within Accelerator:
    let
      u = us.view(Read)
      s = ss.view(Read)
    var c = cotangents.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let mm = general(u[n])*s[n]
      c[n] = expProjectionLogJacobianCotangent(
        mm, realConstant(typeof(mm.data[0][0]), 0.7), U
      )

proc checkJacobian[E; N: static[int]; G](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  name: string;
  step, allowance: float64;
  kind: int
) {.untyped.} =
  ## The log-Jacobian, its tangent and its cotangent on the accelerator at
  ## the points of fillPoints, against squareForm on the host, each within
  ## allowance times cond₁(J) ε, as their accuracy is about cond₁(J) ε;
  ## the cotangent against the tangent within the same; and the tangent
  ## against central differences, whose error, if the tangent is right, is
  ## truncation that falls about fourfold as the step halves, to within
  ## 0.35 of the error at the full step, down to a floor: each value is
  ## accurate to about cond₁(J) ε (1 + |value|), so a difference over the
  ## step h carries about that over h, and the floor is 10 times as much.
  ## Near an m where det J vanishes, ln|det J| goes as ln|x - x₀| with
  ## |x - x₀| about 1/|t|, t the tangent, and central differences are
  ## accurate only for steps well below that distance; each site's step h
  ## is therefore step/(1 + 10 step |t|), less than a tenth of it. With
  ## steps of 10⁻⁵ and 5 × 10⁻⁶ instead, at an SU(8) site where cond₁(J) is
  ## 1.5 × 10⁷ and t is -4.1 × 10⁵, the differences are off by 94 % and 74 %
  type U = TaggedMatrix[E, N, G]
  var
    us = l.newField(U)
    ss = l.newField(Matrix[E, N])
    ds = l.newField(Matrix[E, N])
    values = l.newField(Vector[realOf(E), 4])
    tangents = l.newField(Vector[realOf(E), 1])
    cotangents = l.newField(Matrix[E, N])
    errors = l.newField(Vector[realOf(E), 6])
  fillPoints(l, us, ss, ds, kind)
  jacobianOnAccelerator(l, U, us, ss, ds, values, tangents, cotangents, step)
  let epsilon = roundoff(E)
  within Host:
    let
      u = us.view(Read)
      s = ss.view(Read)
      d = ds.view(Read)
      v = values.view(Read)
      t = tangents.view(Read)
      c = cotangents.view(Read)
    var r = errors.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let
        mm = general(u[n])*s[n]
        (value, tangent, cotangent, condition) =
          squareForm(U, mm, d[n], 0.7)
        scale = condition*epsilon
        mine = widened(v[n][0]).re
        once = widened(v[n][1]).re
        twice = widened(v[n][2]).re
        slope = widened(t[n][0]).re
        h = widened(v[n][3]).re
        normC = sqrt(pairing(cotangent, cotangent))
        cc = c[n]
        normD = sqrt(pairing(d[n], d[n]))
        halved = abs(slope - twice)
        rounding = 10.0*scale*(1.0 + abs(mine))/(0.5*h)
      var w = default(Vector[realOf(E), 6])
      w[0] = entry(realOf(E), abs(mine - value)/scale, 0.0)
      w[1] = entry(realOf(E), abs(slope - tangent)/
                              ((1.0 + abs(tangent))*scale), 0.0)
      w[2] = entry(realOf(E), sqrt(pairing(cc - cotangent, cc - cotangent))/
                              ((1.0 + normC)*scale), 0.0)
      w[3] = entry(realOf(E), abs(0.7*slope - pairing(cc, d[n]))/
                              ((1.0 + normC*normD)*scale), 0.0)
      w[4] = entry(realOf(E), halved/max(0.35*abs(slope - once), rounding),
                   0.0)
      w[5] = entry(realOf(E), condition, 0.0)
      r[n] = w
  let
    worst = [largest(l, errors, 0), largest(l, errors, 1),
             largest(l, errors, 2), largest(l, errors, 3),
             largest(l, errors, 4)]
    condition = largest(l, errors, 5)
    names = ["log-Jacobian against the k × k form",
             "tangent against the k × k form",
             "cotangent against the k × k form",
             "cotangent against the tangent",
             "tangent against differences"]
  for q in 0..<5:
    let bound = (if q == 4: 1.0 else: allowance)
    expect(worst[q] <= bound, name & " at " & kinds[kind] & " " & names[q] &
           ": " & $worst[q] & " of its bound's unit; largest cond₁(J) " &
           $condition)
  print name, " at ", kinds[kind], ", in units of cond₁(J) ε: value ",
    worst[0], ", tangent ", worst[1], ", cotangent ", worst[2],
    ", cotangent against tangent ", worst[3], "; allowance ", allowance,
    "; differences halved ", worst[4], " of their bound; largest cond₁(J) ",
    condition

proc checkJacobianGroupMap[E; N: static[int]; G](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  name: string;
  differences: float64;
  kind: int
) {.untyped.} =
  ## The log-Jacobian against the determinant of the Jacobian of
  ## Φ(u) = e^(P(u s)) u by central differences of log(Φ(e^(±h t_c) u) Φ(u)†)
  ## at the points of fillPoints
  type U = TaggedMatrix[E, N, G]
  const k = algebraDimension(U)
  var
    us = l.newField(U)
    ss = l.newField(Matrix[E, N])
    ds = l.newField(Matrix[E, N])
    errors = l.newField(Vector[realOf(E), 1])
  fillPoints(l, us, ss, ds, kind)
  within Accelerator:
    let
      u = us.view(Read)
      s = ss.view(Read)
    var r = errors.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let
        h = 1e-5
        mm = general(u[n])*s[n]
        t = generators(TaggedMatrix[typeof(mm.data[0][0]), N, G])
        value = expProjectionLogJacobian(mm, U)
        image = general(exp(lieAlgebraProjection(mm, U)))*general(u[n])
      var jacobian = default(Matrix[typeof(value), tensorExtent(k)])
      for c in 0..<k:
        let
          shift = h*general(t[c])
          up = general(exp(trusted(TaggedMatrix[E, N, Algebra[G]], shift)))*
               general(u[n])
          down = general(exp(trusted(TaggedMatrix[E, N, Algebra[G]], -shift)))*
                 general(u[n])
          iu = general(exp(lieAlgebraProjection(up*s[n], U)))*up
          id = general(exp(lieAlgebraProjection(down*s[n], U)))*down
          lu = log(trusted(U, iu*adj(image)))
          ld = log(trusted(U, id*adj(image)))
          column = (1.0/(2.0*h))*(coordinates(lu) - coordinates(ld))
        for b in 0..<k: jacobian.data[b][c] = column.data[b]
      let reference = logDeterminant(jacobian)
      var w = default(Vector[typeof(value), 1])
      w[0] = (value - reference)*(value - reference)/
             (1.0 + reference*reference)
      r[n] = w
  let worst = sqrt(largest(l, errors, 0))
  expect(worst <= differences, name & " at " & kinds[kind] &
         " log-Jacobian against the group map: " & $worst)
  print name, " at ", kinds[kind], ": log-Jacobian against the group map ",
    worst, "; for differences ", differences

proc checkJacobianOnHost[E; N: static[int]; G](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  name: string;
  step, condition, allowance: float64
) {.untyped.} =
  ## At m = u s, where the k × k form is too large: the tangent of the
  ## log-Jacobian against central differences, as checkJacobian checks it,
  ## and its cotangent against its tangent within allowance times
  ## condition ε, with condition a bound of cond₁(J), in a loop on the host:
  ## a matrix this large takes too long in one site for a short launch on
  ## an accelerator
  type U = TaggedMatrix[E, N, G]
  var errors = l.newField(Vector[realOf(E), 2])
  let epsilon = roundoff(E)
  within Host:
    var r = errors.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        u = exp(lieAlgebraProjection(
          direction(Matrix[E, N], site, 0), TaggedMatrix[E, N, G]
        ))
        mm = general(u)*direction(Matrix[E, N], site, 1)
        d = direction(Matrix[E, N], site, 2)
        value = expProjectionLogJacobian(mm, U).value
        tangent = expProjectionLogJacobianTangent(mm, d, U).value
        h = step/(1.0 + 10.0*step*abs(tangent))
        once = (0.5/h)*(expProjectionLogJacobian(mm + h*d, U).value -
                        expProjectionLogJacobian(mm - h*d, U).value)
        twice = (1.0/h)*(
          expProjectionLogJacobian(mm + (0.5*h)*d, U).value -
          expProjectionLogJacobian(mm - (0.5*h)*d, U).value)
        c = expProjectionLogJacobianCotangent(mm, makeReal[D](0.7), U)
        scale = condition*epsilon
        rounding = 10.0*scale*(1.0 + abs(value))/(0.5*h)
        normC = sqrt(pairing(c, c))
        normD = sqrt(pairing(d, d))
      var w = default(Vector[realOf(E), 2])
      w[0] = entry(realOf(E), abs(tangent - twice)/
                              max(0.35*abs(tangent - once), rounding), 0.0)
      w[1] = entry(realOf(E), abs(0.7*tangent - pairing(c, d))/
                              ((1.0 + normC*normD)*scale), 0.0)
      r[n] = w
  let
    differences = largest(l, errors, 0)
    pairs = largest(l, errors, 1)
  expect(differences <= 1.0, name & " tangent against differences: " &
         $differences & " of its bound")
  expect(pairs <= allowance, name & " cotangent against the tangent: " &
         $pairs & " in units of " & $condition & " ε")
  print name, " on the host: differences halved ", differences,
    " of their bound, cotangent against tangent ", pairs, " in units of ",
    condition, " ε; allowance ", allowance

proc checkHalfSecondTangent() =
  ## For a 1 × 1 matrix the second derivative along 1 twice is exp(x).
  ## The four lanes need different numbers of squarings.
  let
    zero = default(Matrix[Real[H], 1])
    one = identity(Matrix[Real[H], 1])
    b = broadcast(one, 4)
    y = expSecondTangent(zero, one, one)
  expect(toDouble(y.data[0][0]) == 1.0, "second derivative at zero, half")
  var x = broadcast(zero, 4)
  for k in 0..<4: putLane(x, k, float64(k)*one)
  let z = expSecondTangent(x, b, b)
  for k in 0..<4:
    let reference = makeReal[H](math.exp(float64(k)))
    expect(toDouble(laneValue(z, k).data[0][0]) == toDouble(reference),
           "packed second derivative, half, lane " & $k)

proc run() =
  let l = newLattice([4, 4, 4, 4])
  checkHalfSecondTangent()
  checkDerivatives(l, SpecialUnitaryMatrix[D, 2], "su(2) D", 100.0, 1e-7)
  checkDerivatives(l, SpecialUnitaryMatrix[D, 3], "su(3) D", 100.0, 1e-7)
  checkDerivatives(l, SpecialOrthogonalMatrix[D, 3], "so(3) D", 100.0, 1e-7)
  checkDerivatives(l, SymplecticMatrix[D, 4], "sp(4) D", 100.0, 1e-7)
  for kind in 0..3:
    checkJacobian(l, SpecialUnitaryMatrix[D, 2], "SU(2) D", 1e-5, 100.0, kind)
    checkJacobian(l, SpecialUnitaryMatrix[D, 3], "SU(3) D", 1e-5, 100.0, kind)
    checkJacobian(l, SpecialUnitaryMatrix[D, 5], "SU(5) D", 1e-5, 100.0, kind)
    when 8 <= largestGeneralExp:
      checkJacobian(l, SpecialUnitaryMatrix[D, 8], "SU(8) D", 1e-5, 100.0,
                    kind)
    checkJacobianGroupMap(l, SpecialUnitaryMatrix[D, 2], "SU(2) D", 1e-7, kind)
    checkJacobianGroupMap(l, SpecialUnitaryMatrix[D, 3], "SU(3) D", 1e-7, kind)
    checkJacobianGroupMap(l, SpecialUnitaryMatrix[D, 5], "SU(5) D", 1e-7, kind)
  when 12 <= largestGeneralExp:
    checkJacobianOnHost(l, SpecialUnitaryMatrix[D, 12], "SU(12) D", 1e-5,
                        1e8, 100.0)
  require(failures() == 0, "texpderivatives: some checks failed")
  print "texpderivatives: every check of the derivatives passed"

remix.init()
run()
remix.finalize()
