#[
file: tests/linalg/tfactorizations.nim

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

## LU decompositions with partial pivoting, Cholesky factors, QR
## decompositions, Gram-Schmidt, pseudo-inverses, least squares and
## condition numbers, for N = 1, 2, 3, 4 and 8 in double and single
## precision, in Packed and Dense loops: each factorization against the
## matrix it factors and the structure it must have, and the pseudo-inverse
## and condition number against numpy.

import qremix
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/pseudoinverses
import decompositioncases
import decompositionchecks

import std/math

type
  LuCheck = object
  LuSolveCheck = object
  CholeskyCheck = object
  SemidefiniteCholeskyCheck = object
  QrCheck = object
  GramSchmidtCheck = object
  PseudoInverseCheck = object
  PenroseCheck = object
  LeastSquaresCheck = object
  ConditionCheck = object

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

func adjoint[N: static[int]](a: Matrix[Complex[D], N]): Matrix[Complex[D], N] =
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = conj(a[j, i])

func strictlyLower[E; N: static[int]](a: Matrix[E, N]): float64 {.untyped.} =
  ## The size of the part of a below its diagonal
  result = 0.0
  for i in 0..<N:
    for j in 0..<i: result += norm2(widened(a[i, j])).toDouble
  result = sqrt(result)

func strictlyUpper[E; N: static[int]](a: Matrix[E, N]): float64 {.untyped.} =
  result = 0.0
  for i in 0..<N:
    for j in i + 1..<N: result += norm2(widened(a[i, j])).toDouble
  result = sqrt(result)

func diagonalDefect[E; N: static[int]](a: Matrix[E, N]): float64 {.
  untyped
.} =
  ## The size of the imaginary and negative parts of the diagonal of a
  result = 0.0
  for i in 0..<N:
    let d = widened(a[i, i])
    result += d.im*d.im + min(d.re, 0.0)*min(d.re, 0.0)
  result = sqrt(result)

template packedPair(T, N, first, second: untyped): untyped {.untyped.} =
  ## Two matrices side by side in a vector of 2 N² numbers
  block:
    let
      one = first
      two = second
    var r = default(Vector[T, 2*N*N])

    for i in 0..<N:
      for j in 0..<N:
        r[N*i + j] = one[i, j]
        r[N*N + N*i + j] = two[i, j]
    r

func firstOf[E; N, K: static[int]](
  y: Vector[E, K];
  n: typedesc[Size[N]]
): Matrix[E, N] {.untyped.} =
  result = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = y[N*i + j]

func secondOf[E; N, K: static[int]](
  y: Vector[E, K];
  n: typedesc[Size[N]]
): Matrix[E, N] {.untyped.} =
  result = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = y[N*N + N*i + j]

# P a = L U, L unit lower triangular with entries at most √2, U upper
# triangular, P a permutation, and det a from the decomposition; relative
# to |a| and N ε

func apply[T; N: static[int]](
  f: typedesc[LuCheck];
  x: Matrix[T, N]
): Vector[T, 3*N*N + 1] {.untyped, acceleratorInline.} =
  let d = luDecomposition(x)
  result = default(Vector[T, 3*N*N + 1])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = d.lower[i, j]
      result[N*N + N*i + j] = d.upper[i, j]
      result[2*N*N + N*i + j] = d.permutation[i, j]
  result[3*N*N] = determinant(d)

func errorOf[E; N, K: static[int]](
  f: typedesc[LuCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  var lower, upper, permutation = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N:
      lower[i, j] = y[N*i + j]
      upper[i, j] = y[N*N + N*i + j]
      permutation[i, j] = y[2*N*N + N*i + j]
  let size = max(largest(N, site), 1e-300)
  var
    e = matrixSize(product(permutation, x) - product(lower, upper))/size
    structure = strictlyUpper(lower) + strictlyLower(upper)/size +
      unitarityError(permutation)
  for i in 0..<N:
    structure += abs(widened(lower[i, i]).re - 1.0) +
      abs(widened(lower[i, i]).im)
    for j in 0..<i:
      # Pivots of largest |re| + |im|, as in LAPACK, bound |L| by √2
      let m = sqrt(norm2(widened(lower[i, j])).toDouble)
      structure += max(m - sqrt(2.0)*(1.0 + 1e-6), 0.0)
    for j in 0..<N:
      let p = widened(permutation[i, j])
      structure += min(abs(p.re), abs(p.re - 1.0)) + abs(p.im)
  if usable(E, N, site, 32, N):
    let
      reference = row(casesDeterminant(Size[N]), site)
      r = makeComplex[D](reference[0], reference[1])
      d = widened(y[3*N*N])
    if d != r:
      e = max(e, sqrt(norm2(d - r).toDouble)/pow(size, float64(N)))
  max(e, structure)

# solve with the decomposition: the backward error of a x = b for a matrix b

func apply[T; N: static[int]](
  f: typedesc[LuSolveCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  solve(luDecomposition(x), direction(Matrix[T, N], 0, 2))

func errorOf[E; N: static[int]](
  f: typedesc[LuSolveCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 1): return 0.0
  let b = direction(Matrix[E, N], 0, 2)
  matrixSize(product(x, y) - widen(b))/
    (largest(N, site)*matrixSize(y) + matrixSize(b))

# The Cholesky factor of a Hermitian positive definite h: h = L L†, L lower
# triangular with a real, positive diagonal, relative to |h| and N ε

func apply[T; N: static[int]](
  f: typedesc[CholeskyCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  cholesky(x)

func choleskyError[E; N: static[int]](
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  let size = max(matrixSize(x), 1e-300)
  matrixSize(product(y, adjoint(widen(y))) - widen(x))/size +
    (strictlyUpper(y) + diagonalDefect(y))/sqrt(size)

func errorOf[E; N: static[int]](
  f: typedesc[CholeskyCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if hermitianSkipped(E, N, site) or not hermitianFlagged(N, site, 1):
    return 0.0
  choleskyError(x, y)

# For a semidefinite h, where a pivot is zero, h = L L† holds to √ε

func apply[T; N: static[int]](
  f: typedesc[SemidefiniteCholeskyCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  cholesky(x)

func errorOf[E; N: static[int]](
  f: typedesc[SemidefiniteCholeskyCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if hermitianSkipped(E, N, site) or hermitianFlagged(N, site, 1): 0.0
  else: choleskyError(x, y)

# a = q r, q unitary, r upper triangular with a real, non-negative diagonal,
# for every a, singular or zero too

func apply[T; N: static[int]](
  f: typedesc[QrCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let d = qrDecomposition(x)
  packedPair(T, N, d.q, d.r)

func errorOf[E; N, K: static[int]](
  f: typedesc[QrCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  let
    q = firstOf(y, Size[N])
    r = secondOf(y, Size[N])
    size = max(largest(N, site), 1e-300)
  matrixSize(product(q, r) - widen(x))/size + unitarityError(q) +
    (strictlyLower(r) + diagonalDefect(r))/size

# gramSchmidt: unitary, and q† a upper triangular with a non-negative real
# diagonal: column k of q is in the span of columns 0..k of a

func apply[T; N: static[int]](
  f: typedesc[GramSchmidtCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  gramSchmidt(x)

func errorOf[E; N: static[int]](
  f: typedesc[GramSchmidtCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  let
    r = product(adjoint(widen(y)), x)
    size = max(largest(N, site), 1e-300)
  unitarityError(y) + (strictlyLower(r) + diagonalDefect(r))/size

# The pseudo-inverse against numpy in double precision, relative to |a⁺|
# times the condition of a, for cases with no singular value near the
# cutoff N ε

func keptCondition[N: static[int]](
  n: typedesc[Size[N]];
  site: int;
  rcond: float64
): float64 {.untyped.} =
  ## The ratio of the largest singular value to the least above rcond times
  ## the largest, or 0 where a singular value is near that cutoff
  let s = row(casesSingularValues(Size[N]), site)
  result = 1.0
  for v in s:
    if v > 100.0*rcond*s[0]: result = max(result, s[0]/v)
    elif v > 0.01*rcond*s[0]: return 0.0

func apply[T; N: static[int]](
  f: typedesc[PseudoInverseCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  pseudoInverse(x)

func errorOf[E; N: static[int]](
  f: typedesc[PseudoInverseCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  let kept = keptCondition(Size[N], site, float64(N)*roundoff(Complex[D]))
  if skipped(E, N, site) or kept == 0.0 or roundoff(E) > 1e-10: return 0.0
  let reference = row(casesPseudoInverse(Size[N]), site)
  distance(y, reference)/(max(size(reference), 1e-300)*kept)

# The Penrose conditions a p a = a, p a p = p, (a p)† = a p and
# (p a)† = p a, at every precision, relative to the condition of a above the
# cutoff N ε

func apply[T; N: static[int]](
  f: typedesc[PenroseCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  pseudoInverse(x)

func errorOf[E; N: static[int]](
  f: typedesc[PenroseCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  let kept = keptCondition(Size[N], site, float64(N)*roundoff(E))
  if skipped(E, N, site) or kept == 0.0: return 0.0
  let
    a = widen(x)
    p = widen(y)
    ap = product(a, p)
    pa = product(p, a)
    size = max(largest(N, site), 1e-300)
    inverseSize = max(matrixSize(p), 1e-300)
  max(max(matrixSize(product(ap, a) - a)/size,
          matrixSize(product(pa, p) - p)/inverseSize),
      max(matrixSize(ap - adjoint(ap)), matrixSize(pa - adjoint(pa))))/kept

# Least squares: the normal equations a†(a x - b) = 0, relative to
# |a|(|a| |x| + |b|) and the condition above the cutoff

func apply[T; N: static[int]](
  f: typedesc[LeastSquaresCheck];
  x: Matrix[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  leastSquares(x, column(direction(Matrix[T, N], 0, 1), 0))

func errorOf[E; N: static[int]](
  f: typedesc[LeastSquaresCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, N]
): float64 {.untyped.} =
  let kept = keptCondition(Size[N], site, float64(N)*roundoff(E))
  if skipped(E, N, site) or kept == 0.0: return 0.0
  let
    b = column(direction(Matrix[E, N], 0, 1), 0)
    a = widen(x)
  var
    residual = default(Vector[Complex[D], N])
    sx = 0.0
    sb = 0.0
    e = 0.0
  for i in 0..<N:
    residual[i] = -widened(b[i])
    for k in 0..<N: residual[i] = residual[i] + a[i, k]*widened(y[k])
    sx += norm2(widened(y[i])).toDouble
    sb += norm2(widened(b[i])).toDouble
  for i in 0..<N:
    var s = makeComplex[D](0, 0)
    for k in 0..<N: s = s + conj(a[k, i])*residual[k]
    e += norm2(s).toDouble
  let size = max(largest(N, site), 1e-300)
  sqrt(e)/(size*(size*sqrt(sx) + sqrt(sb))*kept)

# The condition number against numpy, relative to its square, where a is
# nonsingular to the precision; at least 1/(100 ε) where it is singular

func apply[T; N: static[int]](
  f: typedesc[ConditionCheck];
  x: Matrix[T, N]
): Vector[T, 1] {.untyped, acceleratorInline.} =
  result = default(Vector[T, 1])
  result[0] = element(T, conditionNumber(x))

func errorOf[E; N: static[int]](
  f: typedesc[ConditionCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, 1]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  let
    k = widened(y[0]).re
    reference = row(casesCondition(Size[N]), site)[0]
  # Rounding changes the condition κ by about κ² ε; beyond 1/ε, a is
  # singular to the precision and κ only needs to say so
  if reference*roundoff(E) < 1e-2: abs(k - reference)/(reference*reference)
  elif k >= 0.01/roundoff(E): 0.0
  else: 1.0

proc checkFactorizations[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  type M = Matrix[E, N]
  let
    eps = roundoff(E)
    x = fillCases(l, M, GeneralCases)
    h = fillCases(l, M, HermitianCases)
    n = float64(N)
  print name
  report("luDecomposition", checkSites(l, x, LuCheck, Vector[E, 3*N*N + 1]),
         16.0*n*eps)
  report("solve with luDecomposition", checkSites(l, x, LuSolveCheck, M),
         16.0*n*eps)
  report("cholesky, definite", checkSites(l, h, CholeskyCheck, M),
         16.0*n*eps)
  report("cholesky, semidefinite",
         checkSites(l, h, SemidefiniteCholeskyCheck, M), 16.0*n*sqrt(eps))
  report("qrDecomposition", checkSites(l, x, QrCheck, Vector[E, 2*N*N]),
         16.0*n*eps)
  report("gramSchmidt", checkSites(l, x, GramSchmidtCheck, M), 16.0*n*eps)
  report("pseudoInverse, numpy",
         checkSites(l, x, PseudoInverseCheck, M), 16.0*n*eps)
  report("pseudoInverse, Penrose conditions",
         checkSites(l, x, PenroseCheck, M), 16.0*n*eps)
  report("leastSquares", checkSites(l, x, LeastSquaresCheck, Vector[E, N]),
         16.0*n*eps)
  report("conditionNumber",
         checkSites(l, x, ConditionCheck, Vector[E, 1]),
         16.0*n*eps)

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkFactorizations[Complex[D], 1](l, "Complex[D], N = 1")
  checkFactorizations[Complex[D], 2](l, "Complex[D], N = 2")
  checkFactorizations[Complex[D], 3](l, "Complex[D], N = 3")
  checkFactorizations[Complex[D], 4](l, "Complex[D], N = 4")
  checkFactorizations[Complex[D], 8](l, "Complex[D], N = 8")
  checkFactorizations[Complex[S], 3](l, "Complex[S], N = 3")
  checkFactorizations[Complex[S], 4](l, "Complex[S], N = 4")
  print "flops for N = 3: LU ", luDecompositionFlops(Matrix[Complex[D], 3]),
        ", QR ", qrDecompositionFlops(Matrix[Complex[D], 3]),
        ", pseudo-inverse ", pseudoInverseFlops(Matrix[Complex[D], 3])
  require(failures() == 0, "tfactorizations: some checks failed")
  print "tfactorizations: every check passed"

remix.init()
run()
remix.finalize()
