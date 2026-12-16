#[
file: tests/linalg/trealdecompositions.nim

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

## The decompositions of real matrices, Real[D] for N = 1, 2, 3, 4 and 8
## and Real[S] for N = 3, in Packed and Dense loops: each against the same
## function of the matrix as a complex one in double precision, which the
## other tests check against numpy and mpmath, or by its identities.
## Determinant, inverse, adjugate and solve; LU, Cholesky, QR and
## gramSchmidt; polar, polarDecomposition and the eigenphases of the polar
## factor; pseudoInverse and conditionNumber.

import qremix
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/inverses
import qremix/linalg/pseudoinverses
import qremix/linalg/eigensystems
import qremix/linalg/polar
import decompositioncases
import decompositionchecks

import std/math

type
  InverseGroup = object
  FactorGroup = object
  PolarGroup = object
  PseudoGroup = object

func rows[E; N: static[int]; K: static[int]](
  y: Vector[E, K];
  start: int;
  n: typedesc[Size[N]]
): Matrix[Complex[D], N] {.untyped.} =
  ## The matrix of y from entry start, row by row, in double precision
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = widened(y[start + N*i + j])

func put[T; N: static[int]; K: static[int]](
  y: var Vector[T, K];
  start: int;
  m: Matrix[T, N]
) {.untyped, acceleratorInline.} =
  for i in 0..<N:
    for j in 0..<N: y[start + N*i + j] = m[i, j]

func spectrumOf[N: static[int]](a: Matrix[Complex[D], N]): Vector[Real[D], N] {.
  untyped
.} =
  singularValues(a)

func conditionOf[N: static[int]](a: Matrix[Complex[D], N]): float64 {.
  untyped
.} =
  ## s0/smin of a, +∞ for a singular a, zero too, as conditionNumber has it
  let s = spectrumOf(a)
  if s[N - 1].toDouble == 0.0: Inf else: s[0].toDouble/s[N - 1].toDouble

func transposeError[N: static[int]](a: Matrix[Complex[D], N]): float64 {.
  untyped
.} =
  ## |aᵀ a - 1| for a real a
  var e = 0.0
  for i in 0..<N:
    for j in 0..<N:
      var s = makeComplex[D](0, 0)
      for k in 0..<N: s = s + a[k, i]*a[k, j]
      if i == j: s = s - makeComplex[D](1, 0)
      e += norm2(s).toDouble
  sqrt(e)

func realness[N: static[int]](a: Matrix[Complex[D], N]): float64 {.untyped.} =
  ## The size of the imaginary parts of a
  var e = 0.0
  for i in 0..<N:
    for j in 0..<N: e += a[i, j].im*a[i, j].im
  sqrt(e)

# Determinant, inverse, adjugate and solve, against the complex path: det
# and the adjugate relative to the sizes s0^N and N s0^(N-1) that their
# rounding has, the inverse and solve relative to their sizes and κ

func apply[T; N: static[int]](
  f: typedesc[InverseGroup];
  x: Matrix[T, N]
): Vector[T, 1 + 2*N*N + N] {.untyped, acceleratorInline.} =
  let b = column(direction(Matrix[T, N], 0, 1), 0)
  result = default(Vector[T, 1 + 2*N*N + N])
  result[0] = determinant(x)
  put(result, 1, inverse(x))
  put(result, 1 + N*N, adjugate(x))
  let s = solve(x, b)
  for i in 0..<N: result[1 + 2*N*N + i] = s[i]

func errorOf[E; N, K: static[int]](
  f: typedesc[InverseGroup];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site, N) or not finite(x): return 0.0
  let
    a = widenedMatrix(x)
    s0 = spectrumOf(a)[0].toDouble
    k = conditionOf(a)
  if s0 == 0.0: return 0.0
  let
    d = determinant(a)
    adjugated = adjugate(a)
  result = sqrt(norm2(widened(y[0]) - d).toDouble)/pow(s0, float64(N)) +
    matrixSize(rows(y, 1 + N*N, Size[N]) - adjugated)/
      (float64(N)*pow(s0, float64(N - 1)))
  if k < 1e8:
    let
      inverted = inverse(a)
      b = column(widenedMatrix(direction(Matrix[E, N], 0, 1)), 0)
      solved = solve(a, b)
    var e = 0.0
    var size = 0.0
    for i in 0..<N:
      e += norm2(widened(y[1 + 2*N*N + i]) - solved[i]).toDouble
      size += norm2(solved[i]).toDouble
    result += matrixSize(rows(y, 1, Size[N]) - inverted)/
                (max(matrixSize(inverted), 1e-300)*k) +
              sqrt(e)/(max(sqrt(size), 1e-300)*k)

# LU, Cholesky of aᵀa + |a|²/2, QR and gramSchmidt, by their identities:
# P a = L U with |l_ij| ≤ 1, L L† = h, a = q r with q orthogonal and r
# upper triangular with a non-negative diagonal, and orthonormal columns
# from gramSchmidt where a has full rank

func apply[T; N: static[int]](
  f: typedesc[FactorGroup];
  x: Matrix[T, N]
): Vector[T, 7*N*N] {.untyped, acceleratorInline.} =
  let
    lu = luDecomposition(x)
    qr = qrDecomposition(x)
    h = gram(x) + element(T, 0.5*norm2(x))
  result = default(Vector[T, 7*N*N])
  put(result, 0, lu.lower)
  put(result, N*N, lu.upper)
  put(result, 2*N*N, lu.permutation)
  put(result, 3*N*N, cholesky(h))
  put(result, 4*N*N, qr.q)
  put(result, 5*N*N, qr.r)
  put(result, 6*N*N, gramSchmidt(x))

func errorOf[E; N, K: static[int]](
  f: typedesc[FactorGroup];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site, 2) or not finite(x): return 0.0
  let
    a = widenedMatrix(x)
    size = max(matrixSize(a), 1e-300)
    lower = rows(y, 0, Size[N])
    upper = rows(y, N*N, Size[N])
    permutation = rows(y, 2*N*N, Size[N])
    c = rows(y, 3*N*N, Size[N])
    q = rows(y, 4*N*N, Size[N])
    r = rows(y, 5*N*N, Size[N])
    g = rows(y, 6*N*N, Size[N])
  var h = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      for k in 0..<N: h[i, j] = h[i, j] + a[k, i]*a[k, j]
    h[i, i] = h[i, i] + makeComplex[D](0.5*size*size, 0)
  var shape = 0.0
  for i in 0..<N:
    shape += abs(lower[i, i].re - 1.0) + max(-r[i, i].re, 0.0)
    for j in 0..<N:
      shape += max(abs(lower[i, j].re) - 1.0, 0.0)
      if j < i: shape += abs(upper[i, j].re) + abs(r[i, j].re)
      if j > i: shape += abs(lower[i, j].re) + abs(c[i, j].re)
  var lt = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      for k in 0..<N: lt[i, j] = lt[i, j] + c[i, k]*c[j, k]
  result = shape + realness(lower) + realness(q) +
    matrixSize(permutation*a - lower*upper)/size +
    matrixSize(lt - h)/max(size*size, 1e-300) + transposeError(q) +
    matrixSize(q*r - a)/size
  if conditionOf(a) < 1e8: result += transposeError(g)

# polar and polarDecomposition against the complex path where the factor is
# unique, relative to κ; the factor orthogonal (to Grid-HISQ's 10⁻¹² up to
# N = 3); and the eigenphases of the factor, by their cosines, which do not
# depend on the side of the cut a phase π falls on

func apply[T; N: static[int]](
  f: typedesc[PolarGroup];
  x: Matrix[T, N]
): Vector[T, 3*N*N + N] {.untyped, acceleratorInline.} =
  let
    w = polar(x)
    d = polarDecomposition(x)
    theta = eigenphases(w)
  result = default(Vector[T, 3*N*N + N])
  put(result, 0, w)
  put(result, N*N, d.unitary)
  put(result, 2*N*N, d.positive)
  for i in 0..<N: result[3*N*N + i] = element(T, theta[i])

func sortedCosines[N: static[int]](
  theta: array[N, float64]
): array[N, float64] =
  ## cos θ in ascending order
  result = default(array[N, float64])
  for i in 0..<N: result[i] = cos(theta[i])
  for i in 1..<N:
    var j = i
    while j > 0 and result[j - 1] > result[j]:
      let t = result[j - 1]
      result[j - 1] = result[j]
      result[j] = t
      dec j

func errorOf[E; N, K: static[int]](
  f: typedesc[PolarGroup];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site) or not finite(x): return 0.0
  let
    a = widenedMatrix(x)
    size = max(matrixSize(a), 1e-300)
    w = rows(y, 0, Size[N])
    u = rows(y, N*N, Size[N])
    p = rows(y, 2*N*N, Size[N])
    k = conditionOf(a)
    accepted = if N <= 3: 1e-12 else: 0.0
  var asymmetry = 0.0
  for i in 0..<N:
    for j in 0..<N: asymmetry += abs(p[i, j].re - p[j, i].re)
  result = max(transposeError(w) - accepted, 0.0) +
    max(transposeError(u) - accepted, 0.0) + realness(w) +
    matrixSize(u*p - a)/size + asymmetry/size
  if k < 1e8:
    let reference = polar(a)
    result += matrixSize(w - reference)/k
    var ours, theirs = default(array[N, float64])
    let phases = eigenphases(reference)
    for i in 0..<N:
      ours[i] = widened(y[3*N*N + i]).re
      theirs[i] = phases[i].toDouble
    let
      c = sortedCosines(ours)
      d = sortedCosines(theirs)
    for i in 0..<N: result += abs(c[i] - d[i])/k

# pseudoInverse against the complex path, relative to its size and κ, for
# condition below 10⁸, where no singular value is near the cutoff; and
# conditionNumber as in tfactorizations

func apply[T; N: static[int]](
  f: typedesc[PseudoGroup];
  x: Matrix[T, N]
): Vector[T, N*N + 1] {.untyped, acceleratorInline.} =
  result = default(Vector[T, N*N + 1])
  put(result, 0, pseudoInverse(x))
  result[N*N] = element(T, conditionNumber(x))

func errorOf[E; N, K: static[int]](
  f: typedesc[PseudoGroup];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site) or not finite(x): return 0.0
  let
    a = widenedMatrix(x)
    k = conditionOf(a)
    c = widened(y[N*N]).re
    eps = roundoff(E)
  result = 0.0
  if k < 1e8:
    let reference = pseudoInverse(a)
    result += matrixSize(rows(y, 0, Size[N]) - reference)/
                (max(matrixSize(reference), 1e-300)*k)
  if k*eps < 1e-2: result += abs(c - k)/(k*k)
  elif not (c >= 0.01/eps): result += 1.0

proc checkReal[E; N: static[int]](l: Lattice[RemixLanes]; name: string) {.
  untyped
.} =
  let
    eps = roundoff(E)
    x = fillCases(l, Matrix[E, N], GeneralCases)
    n = float64(N)
  print name
  report("determinant, inverse, adjugate, solve",
         checkSites(l, x, InverseGroup, Vector[E, 1 + 2*N*N + N]),
         32.0*n*eps)
  report("LU, Cholesky, QR, gramSchmidt",
         checkSites(l, x, FactorGroup, Vector[E, 7*N*N]), 32.0*n*eps)
  report("polar, polarDecomposition, eigenphases",
         checkSites(l, x, PolarGroup, Vector[E, 3*N*N + N]), 32.0*n*eps)
  report("pseudoInverse, conditionNumber",
         checkSites(l, x, PseudoGroup, Vector[E, N*N + 1]), 32.0*n*eps)

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkReal[Real[D], 1](l, "Real[D], N = 1")
  checkReal[Real[D], 2](l, "Real[D], N = 2")
  checkReal[Real[D], 3](l, "Real[D], N = 3")
  checkReal[Real[D], 4](l, "Real[D], N = 4")
  checkReal[Real[D], 8](l, "Real[D], N = 8")
  checkReal[Real[S], 3](l, "Real[S], N = 3")
  require(failures() == 0, "trealdecompositions: some checks failed")
  print "trealdecompositions: every check passed"

remix.init()
run()
remix.finalize()
