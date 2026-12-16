#[
file: tests/linalg/thermitian.nim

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

## Functions of Hermitian matrices through the eigensystem, with their
## tangents and cotangents by the Daleckii-Krein formula, and the
## Cayley-Hamilton square roots for N ≤ 3, for N = 1, 2, 3, 4 and 8 in
## double and single precision and for real matrices, in Packed and Dense
## loops: against numpy relative to the condition of each function, against
## differences, by adjointness, and the closed forms against the eigensystem.

import qremix
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/eigensystems
import qremix/linalg/hermitian
import decompositioncases
import decompositionchecks

import std/math

const exponent = 0.3 # as in decompositioncases.py

type
  SqrtCheck = object
  InverseSqrtCheck = object
  LogCheck = object
  ExpCheck = object
  PowerCheck = object
  SemidefiniteCheck = object
  ClosedRootsCheck = object
  SqrtTangentCheck = object
  TangentsCheck = object
  CotangentsCheck = object

func product[E, F; N: static[int]; G, H](
  a: TaggedMatrix[E, N, G];
  b: TaggedMatrix[F, N, H]
): Matrix[Complex[D], N] {.untyped.} =
  ## a b in double precision
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      for k in 0..<N:
        result[i, j] = result[i, j] + widened(a[i, k])*widened(b[k, j])

func spectrum[E; N: static[int]](x: Matrix[E, N]): Vector[Real[D], N] {.
  untyped
.} =
  ## The eigenvalues of x in double precision
  eigenvalues(widen(x))

func extent[N: static[int]](e: Vector[Real[D], N]): float64 =
  ## max |λ|, at least 10⁻³⁰⁰
  max(max(abs(e[0].toDouble), abs(e[N - 1].toDouble)), 1e-300)

func conditionOf[N: static[int]](e: Vector[Real[D], N]): float64 =
  ## λmax/λmin of a positive definite matrix
  e[N - 1].toDouble/max(e[0].toDouble, 1e-300)

template usableHermitian(e, n, site: untyped; bits = 0): bool {.untyped.} =
  not hermitianSkipped(e, n, site) and hermitianFlagged(n, site, bits)

func definite[E; N: static[int]](x: Matrix[E, N]; site: int): bool {.
  untyped
.} =
  ## Whether the Hermitian case at a site is positive definite, also as x,
  ## rounded to E: its smallest eigenvalue above 64 N ε of E times the
  ## largest
  let e = spectrum(x)
  hermitianFlagged(N, site, 1) and
    e[0].toDouble > 64.0*float64(N)*roundoff(E)*e[N - 1].toDouble

template usableDefinite(e, n, x, site: untyped): bool {.untyped.} =
  ## Whether e holds the Hermitian case at a site, and it is definite in e
  not hermitianSkipped(e, n, site) and definite(x, site)

func relative[E; N: static[int]; K: static[int]](
  y: Matrix[E, N];
  reference: array[K, float64]
): float64 {.untyped.} =
  distance(y, reference)/max(size(reference), 1e-300)

# Each function against numpy, relative to the size of the reference and
# the condition of the function at h: √κ for √h, κ for h^(-1/2) and ln h,
# |h| for e^h and κ^0.7 for h^0.3

func apply[T; N: static[int]](
  f: typedesc[SqrtCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  hermitianSqrt(x)

func errorOf[E; N: static[int]](
  f: typedesc[SqrtCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usableDefinite(E, N, x, site): return 0.0
  relative(y, row(casesSqrt(Size[N]), site))/sqrt(conditionOf(spectrum(x)))

func apply[T; N: static[int]](
  f: typedesc[InverseSqrtCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  hermitianInverseSqrt(x)

func errorOf[E; N: static[int]](
  f: typedesc[InverseSqrtCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usableDefinite(E, N, x, site): return 0.0
  relative(y, row(casesInverseSqrt(Size[N]), site))/conditionOf(spectrum(x))

func apply[T; N: static[int]](
  f: typedesc[LogCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  hermitianLog(x)

func errorOf[E; N: static[int]](
  f: typedesc[LogCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usableDefinite(E, N, x, site): return 0.0
  let reference = row(casesLog(Size[N]), site)
  distance(y, reference)/
    (max(size(reference), 1.0)*conditionOf(spectrum(x)))

func apply[T; N: static[int]](
  f: typedesc[ExpCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  hermitianExp(x)

func errorOf[E; N: static[int]](
  f: typedesc[ExpCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usableHermitian(E, N, site, 2): return 0.0
  relative(y, row(casesExp(Size[N]), site))/max(extent(spectrum(x)), 1.0)

func apply[T; N: static[int]](
  f: typedesc[PowerCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  hermitianPower(x, exponent)

func errorOf[E; N: static[int]](
  f: typedesc[PowerCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usableDefinite(E, N, x, site): return 0.0
  relative(y, row(casesPower(Size[N]), site))/
    pow(conditionOf(spectrum(x)), 1.0 - exponent)

# Semidefinite and singular h, where √h and h^0.3 are only Hölder
# continuous: relative errors of ε^(1/2) and ε^0.3 at most; the value is
# 10⁻² of the error over that bound

func apply[T; N: static[int]](
  f: typedesc[SemidefiniteCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    s = hermitianSqrt(x)
    p = hermitianPower(x, exponent)
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = s[i, j]
      result[N*N + N*i + j] = p[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[SemidefiniteCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if hermitianSkipped(E, N, site) or definite(x, site): return 0.0
  var s, p = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N:
      s[i, j] = y[N*i + j]
      p[i, j] = y[N*N + N*i + j]
  let eps = roundoff(E)
  0.01*max(relative(s, row(casesSqrt(Size[N]), site))/sqrt(eps),
           relative(p, row(casesPower(Size[N]), site))/pow(eps, exponent))

# Up to N = 3: the Cayley-Hamilton square root and inverse square root, with
# their rescue, against the eigensystem

func apply[T; N: static[int]](
  f: typedesc[ClosedRootsCheck];
  x: Matrix[T, N]
): Vector[T, 4*N*N] {.untyped, acceleratorInline.} =
  let
    h = hermitianPart(general(widen(x)))
    a = convertPrecision(Matrix[T, N], sqrtOf(h))
    b = convertPrecision(Matrix[T, N], hermitianFunction(h, SquareRoot()))
    c = convertPrecision(Matrix[T, N], inverseSqrtOf(h))
    d = convertPrecision(Matrix[T, N],
                         hermitianFunction(h, InverseSquareRoot()))
  result = default(Vector[T, 4*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = a[i, j]
      result[N*N + N*i + j] = b[i, j]
      result[2*N*N + N*i + j] = c[i, j]
      result[3*N*N + N*i + j] = d[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[ClosedRootsCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usableDefinite(E, N, x, site): return 0.0
  var a, b, c, d = 0.0
  for i in 0..<N*N:
    a += norm2(widened(y[i]) - widened(y[N*N + i])).toDouble
    b += norm2(widened(y[N*N + i])).toDouble
    c += norm2(widened(y[2*N*N + i]) - widened(y[3*N*N + i])).toDouble
    d += norm2(widened(y[3*N*N + i])).toDouble
  let k = conditionOf(spectrum(x))
  max(sqrt(a/max(b, 1e-300))/sqrt(k), sqrt(c/max(d, 1e-300))/k)

# The tangent of √h solves s t + t s = (dh + dh†)/2 for s = √h, positive
# definite h, relative to |dh| and the size of t times √κ: √h is accurate to
# ε √κ, as its condition allows, and its error enters times t

func apply[T; N: static[int]](
  f: typedesc[SqrtTangentCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    dh = maxAbs(x)*direction(Matrix[T, N], 0, 3)
    s = hermitianSqrt(x)
    t = hermitianSqrtTangent(x, dh)
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = s[i, j]
      result[N*N + N*i + j] = t[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[SqrtTangentCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usableDefinite(E, N, x, site): return 0.0
  var s, t = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      s[i, j] = widened(y[N*i + j])
      t[i, j] = widened(y[N*N + N*i + j])
  let
    dh = widenedMatrix(hermitianPart(
      maxAbs(widen(x))*direction(typeof(widen(x)), 0, 3)))
    e = spectrum(x)
  matrixSize(s*t + t*s - dh)/
    ((matrixSize(dh) + 2.0*sqrt(extent(e))*matrixSize(t))*
     sqrt(conditionOf(e)))

# Every tangent against fourth-order differences in double precision, for
# condition up to 20, relative to the size of the derivative

func lnOf[T; N: static[int]](h: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  hermitianLog(h)

func expOf[T; N: static[int]](h: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  hermitianExp(h)

func powerOf[T; N: static[int]](h: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  hermitianPower(h, exponent)

func apply[T; N: static[int]](
  f: typedesc[TangentsCheck];
  x: Matrix[T, N]
): Vector[T, 5*N*N] {.untyped, acceleratorInline.} =
  let
    dh = maxAbs(x)*direction(Matrix[T, N], 0, 3)
    a = hermitianSqrtTangent(x, dh)
    b = hermitianInverseSqrtTangent(x, dh)
    c = hermitianLogTangent(x, dh)
    d = hermitianExpTangent(x, dh)
    p = hermitianPowerTangent(x, dh, exponent)
  result = default(Vector[T, 5*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = a[i, j]
      result[N*N + N*i + j] = b[i, j]
      result[2*N*N + N*i + j] = c[i, j]
      result[3*N*N + N*i + j] = d[i, j]
      result[4*N*N + N*i + j] = p[i, j]

func part[E; N, K: static[int]](
  y: Vector[E, K];
  which: int;
  n: typedesc[Size[N]]
): Matrix[E, N] {.untyped.} =
  result = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = y[which*N*N + N*i + j]

func errorOf[E; N, K: static[int]](
  f: typedesc[TangentsCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usableDefinite(E, N, x, site): return 0.0
  let e = spectrum(x)
  if conditionOf(e) > 20.0: return 0.0
  # f(s a) = s^p f(a) for √h, h^(-1/2) and h^0.3 (p = 1/2, -1/2, 0.3), and
  # ln(s a) = ln s + ln a, so the tangent along s d at h = s a is s^p times
  # that along d at a: the differences are of a = h/s along d, for the
  # largest |h_ij| s. Those of e^h are of h along d, for s ≤ 1, against the
  # tangent along s d over s.
  let
    scale = maxAbs(widen(x)).toDouble
    a = hermitianPart(widen(x))*(1.0/scale)
    dh = hermitianPart(direction(typeof(widen(x)), 0, 3))
    k = matrixSize(dh)
    lo = e[0].toDouble/scale
  var r = matrixSize(widen(part(y, 0, Size[N]))*pow(scale, -0.5) -
                     difference(hermitianSqrt, a, dh))*sqrt(lo)/k
  r = max(r, matrixSize(widen(part(y, 1, Size[N]))*sqrt(scale) -
                        difference(hermitianInverseSqrt, a, dh))*
             pow(lo, 1.5)/k)
  r = max(r, matrixSize(widen(part(y, 2, Size[N])) -
                        difference(lnOf, a, dh))*lo/k)
  r = max(r, matrixSize(widen(part(y, 4, Size[N]))*pow(scale, -exponent) -
                        difference(powerOf, a, dh))*pow(lo, 1.0 - exponent)/k)
  if scale <= 1.0:
    let b = hermitianPart(widen(x))
    r = max(r, matrixSize(widen(part(y, 3, Size[N]))*(1.0/scale) -
                          difference(expOf, b, dh))/
               (k*exp(e[N - 1].toDouble)))
  r

# Each cotangent against the tangent, for general g and dh: Re tr(g† t(dh))
# = Re tr(c(g)† dh), relative to |g| |dh| and the size of the derivative.
# Both are evaluated in the same loop: an accelerator rounds apart from the
# host, as by contracting products and sums across statements, and where h is
# ill-conditioned its eigensystem makes that more than the rounding of the
# pairing.

func cotangentDirection[T; N: static[int]](
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  maxAbs(x)*direction(Matrix[T, N], 0, 3)

func apply[T; N: static[int]](
  f: typedesc[CotangentsCheck];
  x: Matrix[T, N]
): Vector[T, 10*N*N] {.untyped, acceleratorInline.} =
  let
    g = direction(Matrix[T, N], 0, 4)
    dh = cotangentDirection(x)
    a = hermitianSqrtCotangent(x, g)
    b = hermitianInverseSqrtCotangent(x, g)
    c = hermitianLogCotangent(x, g)
    d = hermitianExpCotangent(x, g)
    p = hermitianPowerCotangent(x, g, exponent)
    ta = hermitianSqrtTangent(x, dh)
    tb = hermitianInverseSqrtTangent(x, dh)
    tc = hermitianLogTangent(x, dh)
    td = hermitianExpTangent(x, dh)
    tp = hermitianPowerTangent(x, dh, exponent)
  result = default(Vector[T, 10*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = a[i, j]
      result[N*N + N*i + j] = b[i, j]
      result[2*N*N + N*i + j] = c[i, j]
      result[3*N*N + N*i + j] = d[i, j]
      result[4*N*N + N*i + j] = p[i, j]
      result[5*N*N + N*i + j] = ta[i, j]
      result[6*N*N + N*i + j] = tb[i, j]
      result[7*N*N + N*i + j] = tc[i, j]
      result[8*N*N + N*i + j] = td[i, j]
      result[9*N*N + N*i + j] = tp[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[CotangentsCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usableDefinite(E, N, x, site): return 0.0
  let
    g = widen(direction(Matrix[E, N], 0, 4))
    dh = widen(cotangentDirection(x))
    e = spectrum(x)
    lo = e[0].toDouble
    hi = e[N - 1].toDouble
    k = matrixSize(g)*matrixSize(dh)

  template gap(which: int): float64 =
    abs(pairing(g, widen(part(y, which + 5, Size[N]))) -
        pairing(widen(part(y, which, Size[N])), dh))/k

  var r = gap(0)*sqrt(lo)
  r = max(r, gap(1)*pow(lo, 1.5))
  r = max(r, gap(2)*lo)
  r = max(r, gap(4)*pow(lo, 1.0 - exponent))
  if hermitianFlagged(N, site, 2): r = max(r, gap(3)/exp(hi))
  r

proc checkHermitian[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  type M = Matrix[E, N]
  let
    eps = roundoff(E)
    h = fillCases(l, M, HermitianCases)
    n = float64(N)
  print name
  # The references are for complex matrices; the real parts of the cases
  # are checked by the identities below
  when isComplexType(E):
    report("hermitianSqrt", checkSites(l, h, SqrtCheck, M), 16.0*n*eps)
    report("hermitianInverseSqrt", checkSites(l, h, InverseSqrtCheck, M),
           16.0*n*eps)
    report("hermitianLog", checkSites(l, h, LogCheck, M), 16.0*n*eps)
    report("hermitianExp", checkSites(l, h, ExpCheck, M), 16.0*n*eps)
    report("hermitianPower", checkSites(l, h, PowerCheck, M), 16.0*n*eps)
    report("semidefinite and singular",
           checkSites(l, h, SemidefiniteCheck, Vector[E, 2*N*N]), 1.0)
  when N <= 3:
    report("Cayley-Hamilton against the eigensystem",
           checkSites(l, h, ClosedRootsCheck, Vector[E, 4*N*N]), 16.0*n*eps)
  report("hermitianSqrtTangent solves the Sylvester equation",
         checkSites(l, h, SqrtTangentCheck, Vector[E, 2*N*N]), 16.0*n*eps)
  report("tangents against differences",
         checkSites(l, h, TangentsCheck, Vector[E, 5*N*N]),
         64.0*n*eps + 1e-8)
  report("cotangents adjoint to tangents",
         checkSites(l, h, CotangentsCheck, Vector[E, 10*N*N]),
         64.0*n*eps)

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkHermitian[Complex[D], 1](l, "Complex[D], N = 1")
  checkHermitian[Complex[D], 2](l, "Complex[D], N = 2")
  checkHermitian[Complex[D], 3](l, "Complex[D], N = 3")
  checkHermitian[Complex[D], 4](l, "Complex[D], N = 4")
  checkHermitian[Complex[D], 8](l, "Complex[D], N = 8")
  checkHermitian[Complex[S], 3](l, "Complex[S], N = 3")
  checkHermitian[Real[D], 3](l, "Real[D], N = 3")
  print "flops for N = 3: hermitianSqrt ",
        hermitianSqrtFlops(Matrix[Complex[D], 3]), ", hermitianInverseSqrt ",
        hermitianInverseSqrtFlops(Matrix[Complex[D], 3])
  require(failures() == 0, "thermitian: some checks failed")
  print "thermitian: every check passed"

remix.init()
run()
remix.finalize()
