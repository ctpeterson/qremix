#[
file: tests/linalg/tfielddecompositions.nim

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

## The doors of qremix/linalg/fields for decompositions on gauge fields of
## general 3 by 3 matrices near the identity, of SU(3) and of positive
## Hermitian matrices: inverses, polar decompositions, projections onto
## SU(3) and functions of Hermitian matrices, each differentiated through
## functors, forward and reverse, against central differences; and
## m⁻¹ m = 1, e^(log det m) = det m, (h^(1/2))² = h, Σ eigenvalues = tr h,
## Σ e^(iθ) = tr u over the eigenphases, and Σ s² = |m|² over the singular
## values, on every link.

import std/math
import qremix
import qremix/linalg/fields
import qremix/linalg/exponentials
import fieldchecks

type
  Groups = Vector[SpecialUnitaryMatrix[D, 3], 4]
  Generals = Vector[Matrix[Complex[D], 3], 4]

proc throughInverse(
  g: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(inverse(g), c)

proc throughGroupInverse(
  u: Field[Groups];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(inverse(u), c)

proc throughPolar(
  g: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(polar(g), c)

proc throughProjection(
  g: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(lieGroupProjection(g, SpecialUnitaryMatrix[D, 3]), c)

proc throughReprojection(
  u: Field[Groups];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(lieGroupProjection(u), c)

proc throughSqrt(
  h: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(hermitianSqrt(h), c)

proc throughInverseSqrt(
  h: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(hermitianInverseSqrt(h), c)

proc throughExp(
  h: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(hermitianExp(h), c)

proc throughLog(
  h: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(hermitianLog(h), c)

proc throughPower(
  h: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(hermitianPower(h, 0.3), c)

proc nearIdentity(l: Lattice[RemixLanes]; which: int): Field[Generals] =
  ## 1 + m/2 on every link, m general
  result = l.newField(Generals)
  within Host:
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var v = default(Generals)
      for k in 0..<4:
        v[k] = identity(Matrix[Complex[D], 3]) +
          0.5*direction(Matrix[Complex[D], 3], 4*site + k, which)
      w[n] = v

proc hermitians(
  l: Lattice[RemixLanes];
  which: int;
  positive: bool
): Field[Generals] =
  ## m† m + 1 on every link, or (m + m†)/2 if not positive
  result = l.newField(Generals)
  within Host:
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var v = default(Generals)
      for k in 0..<4:
        let m = direction(Matrix[Complex[D], 3], 4*site + k, which)
        if positive: v[k] = adj(m)*m + identity(Matrix[Complex[D], 3])
        else: v[k] = 0.5*(m + adj(m))
      w[n] = v

proc derivatives(l: Lattice[RemixLanes]) =
  let
    h = 1e-5
    tolerance = 1e-8
    c = l.generals(Matrix[Complex[D], 3], 3)
  block:
    var g = l.nearIdentity(0)
    let
      dg = l.generals(Matrix[Complex[D], 3], 1)
      plus = shiftedBy(g, dg, h)
      minus = shiftedBy(g, dg, -h)
    checkAlong("inverse", throughInverse, g, dg, plus, minus, c, pairs, h,
               tolerance)
    checkAlong("polar", throughPolar, g, dg, plus, minus, c, pairs, h,
               tolerance)
    checkAlong("lieGroupProjection to SU(3)", throughProjection, g, dg, plus,
               minus, c, pairs, h, tolerance)
  block:
    var u = l.groups(SpecialUnitaryMatrix[D, 3], 2, 1.0)
    let
      y = l.algebras(SpecialUnitaryMatrix[D, 3], 4)
      du = towards(u, y)
      plus = movedBy(u, y, h)
      minus = movedBy(u, y, -h)
    checkAlong("inverse of SU(3)", throughGroupInverse, u, du, plus, minus, c,
               pairs, h, tolerance)
    checkAlong("lieGroupProjection of SU(3)", throughReprojection, u, du,
               plus, minus, c, pairs, h, tolerance)
  block:
    var p = l.hermitians(5, true)
    let
      dp = l.hermitians(6, false)
      plus = shiftedBy(p, dp, h)
      minus = shiftedBy(p, dp, -h)
    checkAlong("hermitianSqrt", throughSqrt, p, dp, plus, minus, c, pairs, h,
               tolerance)
    checkAlong("hermitianInverseSqrt", throughInverseSqrt, p, dp, plus, minus,
               c, pairs, h, tolerance)
    checkAlong("hermitianExp", throughExp, p, dp, plus, minus, c, pairs, h,
               tolerance)
    checkAlong("hermitianLog", throughLog, p, dp, plus, minus, c, pairs, h,
               tolerance)
    checkAlong("hermitianPower", throughPower, p, dp, plus, minus, c, pairs,
               h, tolerance)

proc values(l: Lattice[RemixLanes]) =
  let
    g = l.nearIdentity(0)
    u = l.groups(SpecialUnitaryMatrix[D, 3], 2, 1.0)
    p = l.hermitians(5, true)
    w = inverse(g)
    d = determinant(g)
    e = logDeterminant(g)
    r = hermitianSqrt(p)
    a = eigenvalues(p)
    b = eigenphases(u)
    s = singularValues(g)
  var worst = default(array[6, float64])
  within Host:
    let
      gv = g.view(Read)
      uv = u.view(Read)
      pv = p.view(Read)
      wv = w.view(Read)
      dv = d.view(Read)
      ev = e.view(Read)
      rv = r.view(Read)
      av = a.view(Read)
      bv = b.view(Read)
      sv = s.view(Read)
    for q in 0..<6:
      worst[q] = reduce(max) for n in l.sites(Dense):
        var largest = 0.0
        for k in 0..<4:
          let
            m = general(gv[n][k])
            x = general(pv[n][k])
          var error = 0.0
          if q == 0:
            error = sqrt(gap(general(wv[n][k])*m, identity(typeof(m))))
          elif q == 1:
            let
              z = ev[n][k]
              t = exp(z.re)
              f = dv[n][k]
            error = abs(t*cos(z.im) - f.re) + abs(t*sin(z.im) - f.im)
          elif q == 2:
            let y = general(rv[n][k])
            error = sqrt(gap(y*y, x)/pairing(x, x))
          elif q == 3:
            let t = trace(x)
            var sum = 0.0
            for i in 0..<3: sum += av[n][k][i].value
            error = abs(sum - t.re)/sqrt(pairing(x, x))
          elif q == 4:
            let t = trace(general(uv[n][k]))
            var re, im = 0.0
            for i in 0..<3:
              re += cos(bv[n][k][i].value)
              im += sin(bv[n][k][i].value)
            error = abs(re - t.re) + abs(im - t.im)
          else:
            var sum = 0.0
            for i in 0..<3: sum += sv[n][k][i].value*sv[n][k][i].value
            error = abs(sum - pairing(m, m))/pairing(m, m)
          largest = max(largest, error)
        return largest
  let
    tolerance = 100.0*roundoff(Complex[D])
    names = ["m⁻¹ m - 1", "e^(log det m) - det m", "(h^(1/2))² - h",
             "Σ eigenvalues - tr h", "Σ e^(iθ) - tr u", "Σ s² - |m|²"]
  for q in 0..<6:
    expect(worst[q] <= tolerance, names[q] & ": " & $worst[q])
    print names[q], ": ", worst[q], "; tolerance ", tolerance

proc run() =
  let l = newLattice([4, 4, 4, 4])
  values(l)
  derivatives(l)
  require(failures() == 0, "tfielddecompositions: some checks failed")
  print "tfielddecompositions: the doors agree with their derivatives"

remix.init()
run()
remix.finalize()
