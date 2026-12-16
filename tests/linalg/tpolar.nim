#[
file: tests/linalg/tpolar.nim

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

## The polar decomposition and the tangent and cotangent of its unitary
## factor, with and without the force filter of HISQ, for N = 1, 2, 3, 4
## and 8 in double and single precision and for real matrices, in Packed
## and Dense loops: against numpy, by unitarity and positivity, against
## differences, by the adjointness of tangent and cotangent, and the
## Cayley-Hamilton forms for N ≤ 3 against the singular value decomposition.

import qremix
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/eigensystems
import qremix/linalg/polar
import decompositioncases
import decompositionchecks

import std/math

const cutoff = 5e-5 # as in decompositioncases.py

type
  PolarCheck = object
  UnitarityCheck = object
  DecompositionCheck = object
  ClosedPolarCheck = object
  TangentCheck = object
  CotangentCheck = object
  FilteredCheck = object
  FilteredAdjointCheck = object
  ClosedDerivativeCheck = object
  GroupDerivativeCheck = object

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

# The unitary factor against numpy where it is unique, relative to the
# condition of m

func apply[T; N: static[int]](
  f: typedesc[PolarCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polar(x)

func errorOf[E; N: static[int]](
  f: typedesc[PolarCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 2): return 0.0
  distance(y, row(casesPolar(Size[N]), site))/condition(N, site)

# Unitary for every m, singular and zero too

func apply[T; N: static[int]](
  f: typedesc[UnitarityCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polar(x)

func errorOf[E; N: static[int]](
  f: typedesc[UnitarityCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not finite(x): 0.0 else: unitarityError(y)

# m = w p with p Hermitian and positive semidefinite

func apply[T; N: static[int]](
  f: typedesc[DecompositionCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let d = polarDecomposition(x)
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = d.unitary[i, j]
      result[N*N + N*i + j] = d.positive[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[DecompositionCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not finite(x): return 0.0
  var w, p = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      w[i, j] = widened(y[N*i + j])
      p[i, j] = widened(y[N*N + N*i + j])
  let
    scale = max(matrixSize(widen(x)), 1e-300)
    e = eigenvalues(p)
  var hermiticity = 0.0
  for i in 0..<N:
    for j in 0..<N: hermiticity += norm2(p[i, j] - conj(p[j, i])).toDouble
  matrixSize(product(w, p) - widen(x))/scale + unitarityError(w) +
    (sqrt(hermiticity) + max(-e[0].toDouble, 0.0))/scale

# Up to N = 3: Cayley-Hamilton, checked and rescued, against the singular
# value decomposition, relative to the condition of m

func apply[T; N: static[int]](
  f: typedesc[ClosedPolarCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    a = general(widen(x))
    scaled = a*inv(scaleOf(a))
    closed = convertPrecision(Matrix[T, N], polarUnitaryOf(a))
    svd = convertPrecision(Matrix[T, N], polarUnitaryGeneral(scaled))
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = closed[i, j]
      result[N*N + N*i + j] = svd[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[ClosedPolarCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usable(E, N, site, 2): return 0.0
  var e = 0.0
  for i in 0..<N*N: e += norm2(widened(y[i]) - widened(y[N*N + i])).toDouble
  sqrt(e)/condition(N, site)

# The tangent along dm, of the size of m, against fourth-order central
# differences in double precision, for condition up to 30, relative to
# |dm| κ/|m|

func apply[T; N: static[int]](
  f: typedesc[TangentCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarTangent(x, maxAbs(x)*direction(Matrix[T, N], 0, 3))

func errorOf[E; N: static[int]](
  f: typedesc[TangentCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 3) or condition(N, site) > 30.0: return 0.0
  let
    a = widen(x)/maxAbs(widen(x))
    dm = direction(Matrix[Complex[D], N], 0, 3)
    fd = difference(polar, a, dm)
  matrixSize(widen(y) - fd)/(matrixSize(dm)*condition(N, site))

# The cotangent for g against the tangent, both computed by the code under
# test: Re tr(g† t) = Re tr(c† dm), relative to |g| |dm| κ/|m|. They are
# computed together, since a tangent computed apart, with other rounding,
# differs by more than that where m is ill conditioned.

func apply[T; N: static[int]](
  f: typedesc[CotangentCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    c = polarCotangent(x, direction(Matrix[T, N], 0, 4))
    t = polarTangent(x, maxAbs(x)*direction(Matrix[T, N], 0, 3))
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = c[i, j]
      result[N*N + N*i + j] = t[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[CotangentCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usable(E, N, site, 3): return 0.0
  let
    a = widen(x)
    dm = maxAbs(a)*direction(Matrix[Complex[D], N], 0, 3)
    g = widen(direction(Matrix[E, N], 0, 4))
  var c, t = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      c[i, j] = widened(y[N*i + j])
      t[i, j] = widened(y[N*N + N*i + j])
  abs(pairing(g, t) - pairing(c, dm))*max(largest(N, site), 1e-300)/
    (matrixSize(g)*matrixSize(dm)*condition(N, site))

# The filtered cotangent against mpmath, relative to the size |g|/σ of its
# terms (σ the smallest singular value of m, filtered) and the filtered
# condition of m

func filteredSmallest[N: static[int]](
  n: typedesc[Size[N]];
  site: int
): float64 {.untyped.} =
  ## The smallest singular value of m, with the filter's shift where it
  ## applies
  let s = row(casesSingularValues(Size[N]), site)
  var shift = 0.0
  if s[N - 1]*s[N - 1] < cutoff: shift = cutoff
  sqrt(s[N - 1]*s[N - 1] + shift)

func filteredCondition[N: static[int]](
  n: typedesc[Size[N]];
  site: int
): float64 {.untyped.} =
  let
    s = row(casesSingularValues(Size[N]), site)
    smallest = filteredSmallest(Size[N], site)
  sqrt(s[0]*s[0] + smallest*smallest - s[N - 1]*s[N - 1])/smallest

func apply[T; N: static[int]](
  f: typedesc[FilteredCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarCotangent(x, direction(Matrix[T, N], 0, 6), ForceFilter(cutoff: cutoff))

func errorOf[E; N: static[int]](
  f: typedesc[FilteredCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  # The table is for the g of FilterG, so the cotangent is recomputed for g
  # in double precision: the table checks that, and y is checked against it
  if skipped(E, N, site): return 0.0
  let
    reference = row(casesFiltered(Size[N]), site)
    g = caseMatrix(Matrix[Complex[D], N], row(casesFilterG(Size[N]), site))
    a = widen(x)
    tabled = polarCotangent(a, g, ForceFilter(cutoff: cutoff))
    mine = widen(y)
    ours = polarCotangent(a, widen(direction(Matrix[E, N], 0, 6)),
                          ForceFilter(cutoff: cutoff))
    terms = filteredCondition(Size[N], site)/filteredSmallest(Size[N], site)
  var e = matrixSize(mine - ours)/
          (matrixSize(widen(direction(Matrix[E, N], 0, 6)))*terms)
  if size(reference) > 0.0:
    e = max(e, distance(tabled, reference)/(matrixSize(g)*terms))
  e

# Filtered tangent and cotangent are adjoint to each other, singular m too

func apply[T; N: static[int]](
  f: typedesc[FilteredAdjointCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    filter = ForceFilter(cutoff: cutoff)
    t = polarTangent(x, maxAbs(x)*direction(Matrix[T, N], 0, 3), filter)
    c = polarCotangent(x, direction(Matrix[T, N], 0, 4), filter)
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = t[i, j]
      result[N*N + N*i + j] = c[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[FilteredAdjointCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  # The zero matrix has dm = 0 and nothing to check
  if skipped(E, N, site) or largest(N, site) == 0.0: return 0.0
  let
    dm = maxAbs(widen(x))*direction(Matrix[Complex[D], N], 0, 3)
    g = widen(direction(Matrix[E, N], 0, 4))
  var t, c = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      t[i, j] = widened(y[N*i + j])
      c[i, j] = widened(y[N*N + N*i + j])
  let smallest = filteredSmallest(Size[N], site)
  abs(pairing(g, t) - pairing(c, dm))*smallest/
    (matrixSize(g)*matrixSize(dm)*filteredCondition(Size[N], site))

# Up to N = 3: the closed tangent and cotangent, with their rescue, against
# those from the singular value decomposition, filtered and not

func apply[T; N: static[int]](
  f: typedesc[ClosedDerivativeCheck];
  x: Matrix[T, N]
): Vector[T, 4*N*N] {.untyped, acceleratorInline.} =
  let
    a = general(widen(x))
    scale = scaleOf(a)
    s = a*inv(scale)
    d = widen(direction(Matrix[T, N], 0, 3))
    delta = (cutoff*inv(scale))*inv(scale)
    closedT = convertPrecision(Matrix[T, N],
                               polarDerivativeOf(s, d, 0.0, WithVectors))
    generalT = convertPrecision(Matrix[T, N], polarDerivativeGeneral(
      s, d, realConstant(typeof(a[0, 0]), 0.0), WithVectors))
    closedC = convertPrecision(Matrix[T, N],
                               polarDerivativeOf(a, d, cutoff, WithoutVectors))
    generalC = convertPrecision(Matrix[T, N],
                                polarDerivativeGeneral(s, d, delta,
                                                       WithoutVectors)*
                                  inv(scale))
  result = default(Vector[T, 4*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = closedT[i, j]
      result[N*N + N*i + j] = generalT[i, j]
      result[2*N*N + N*i + j] = closedC[i, j]
      result[3*N*N + N*i + j] = generalC[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[ClosedDerivativeCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  var t, c, st, sc = 0.0
  for i in 0..<N*N:
    t += norm2(widened(y[i]) - widened(y[N*N + i])).toDouble
    st += norm2(widened(y[N*N + i])).toDouble
    c += norm2(widened(y[2*N*N + i]) - widened(y[3*N*N + i])).toDouble
    sc += norm2(widened(y[3*N*N + i])).toDouble
  var e = sqrt(c)/(max(sqrt(sc), 1e-300)*filteredCondition(Size[N], site))
  if usable(E, N, site, 3):
    e = max(e, sqrt(t)/(max(sqrt(st), 1e-300)*condition(N, site)))
  e

# For a matrix of U(N), polar is the identity map and its tangent and
# cotangent are (d - u d† u)/2, which is what the general path gives at a
# unitary matrix

func apply[T; N: static[int]](
  f: typedesc[GroupDerivativeCheck];
  x: Matrix[T, N]
): Vector[T, 3*N*N] {.untyped, acceleratorInline.} =
  let
    u = trusted(UnitaryMatrix[D, N], x)
    d = direction(Matrix[T, N], 0, 3)
    p = polar(u)
    t = polarTangent(u, d)
    c = polarCotangent(u, d)
    tGeneral = polarTangent(x, d)
  result = default(Vector[T, 3*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = p[i, j] - x[i, j]
      result[N*N + N*i + j] = t[i, j] - tGeneral[i, j]
      result[2*N*N + N*i + j] = c[i, j] - tGeneral[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[GroupDerivativeCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usable(E, N, site, 2): return 0.0
  var e = 0.0
  for i in 0..<3*N*N: e += norm2(widened(y[i])).toDouble
  sqrt(e)

proc checkPolar[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  type M = Matrix[E, N]
  let
    eps = roundoff(E)
    x = fillCases(l, M, GeneralCases)
    u = fillCases(l, M, UnitaryCases)
    n = float64(N)
  # Up to N = 3, Cayley-Hamilton's factor is taken where it is unitary to
  # 10⁻¹², Grid-HISQ's isPolar
  let accepted = if N <= 3: 1e-12 else: 0.0
  print name
  report("polar", checkSites(l, x, PolarCheck, M), 16.0*n*eps)
  report("polar is unitary", checkSites(l, x, UnitarityCheck, M),
         max(16.0*n*eps, accepted))
  report("polarDecomposition",
         checkSites(l, x, DecompositionCheck, Vector[E, 2*N*N]),
         max(16.0*n*eps, 2.0*accepted))
  when N <= 3:
    report("Cayley-Hamilton against the SVD",
           checkSites(l, x, ClosedPolarCheck, Vector[E, 2*N*N]), 16.0*n*eps)
    report("closed derivatives against the SVD",
           checkSites(l, x, ClosedDerivativeCheck, Vector[E, 4*N*N]),
           64.0*n*eps)
  report("polarTangent", checkSites(l, x, TangentCheck, M),
         64.0*n*eps + 1e-8)
  report("polarCotangent",
         checkSites(l, x, CotangentCheck, Vector[E, 2*N*N]), 64.0*n*eps)
  report("polarCotangent, filtered", checkSites(l, x, FilteredCheck, M),
         64.0*n*eps)
  report("filtered tangent and cotangent adjoint",
         checkSites(l, x, FilteredAdjointCheck, Vector[E, 2*N*N]),
         64.0*n*eps)
  report("polar in U(N)",
         checkSites(l, u, GroupDerivativeCheck, Vector[E, 3*N*N]),
         64.0*n*eps)

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkPolar[Complex[D], 1](l, "Complex[D], N = 1")
  checkPolar[Complex[D], 2](l, "Complex[D], N = 2")
  checkPolar[Complex[D], 3](l, "Complex[D], N = 3")
  checkPolar[Complex[D], 4](l, "Complex[D], N = 4")
  checkPolar[Complex[D], 8](l, "Complex[D], N = 8")
  checkPolar[Complex[S], 2](l, "Complex[S], N = 2")
  checkPolar[Complex[S], 3](l, "Complex[S], N = 3")
  print "flops for N = 3: polar ", polarFlops(Matrix[Complex[D], 3]),
        ", cotangent ", polarCotangentFlops(Matrix[Complex[D], 3])
  require(failures() == 0, "tpolar: some checks failed")
  print "tpolar: every check passed"

remix.init()
run()
remix.finalize()
