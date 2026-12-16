#[
file: tests/linalg/teigensystems.nim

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

## Hermitian eigenvalues and eigensystems, singular values and the singular
## value decomposition, the Sylvester equation, eigenvalues of general
## matrices and eigenphases of unitary ones, for N = 1, 2, 3, 4 and 8 in
## double and single precision and for real matrices, in Packed and Dense
## loops: against numpy, by the identities each satisfies, and the closed
## forms for N ≤ 3 against the general methods.

import qremix
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/eigensystems
import decompositioncases
import decompositionchecks

import std/math

type
  EigenvaluesCheck = object
  EigensystemCheck = object
  ClosedEigenvaluesCheck = object
  SingularValuesCheck = object
  SvdCheck = object
  SylvesterCheck = object
  ClosedSylvesterCheck = object
  GeneralEigenvaluesCheck = object
  EigenphasesCheck = object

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

func adjoint[E; N: static[int]](a: Matrix[E, N]): Matrix[Complex[D], N] {.
  untyped
.} =
  ## a† in double precision
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = conj(widened(a[j, i]))

func hermitianOf[E; N: static[int]](x: Matrix[E, N]): Matrix[Complex[D], N] {.
  untyped
.} =
  ## (x + x†)/2 in double precision
  let w = widen(x)
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      result[i, j] = 0.5*(widened(w[i, j]) + conj(widened(w[j, i])))

func spectralSize[N: static[int]](h: Matrix[Complex[D], N]): float64 =
  ## |h|₂ of a Hermitian h, bounded below by its Frobenius norm over √N
  max(matrixSize(h)/sqrt(float64(N)), 1e-300)

func ascendingDefect[E; K: static[int]](
  y: Vector[E, K];
  first, count: int
): float64 {.untyped.} =
  ## How far count real numbers from first fall short of ascending
  result = 0.0
  for i in first..<first + count - 1:
    result = max(result, widened(y[i]).re - widened(y[i + 1]).re)

# The eigenvalues of the Hermitian part against numpy, relative to |h|₂

func apply[T; N: static[int]](
  f: typedesc[EigenvaluesCheck];
  x: Matrix[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  let e = eigenvalues(x)
  result = default(Vector[T, N])
  for i in 0..<N: result[i] = element(T, e[i])

func errorOf[E; N: static[int]](
  f: typedesc[EigenvaluesCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, N]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  let
    reference = row(casesEigenvalues(Size[N]), site)
    size = spectralSize(hermitianOf(x))
  result = ascendingDefect(y, 0, N)/size
  for i in 0..<N:
    result = max(result, abs(widened(y[i]).re - reference[i])/size)

# The eigensystem: h v = v diag(e), v unitary, e ascending and equal to
# eigenvalues(h)

func apply[T; N: static[int]](
  f: typedesc[EigensystemCheck];
  x: Matrix[T, N]
): Vector[T, N*N + 2*N] {.untyped, acceleratorInline.} =
  let
    s = eigensystem(x)
    e = eigenvalues(x)
  result = default(Vector[T, N*N + 2*N])
  for i in 0..<N:
    for j in 0..<N: result[N*i + j] = s.vectors[i, j]
    result[N*N + i] = element(T, s.values[i])
    result[N*N + N + i] = element(T, e[i])

func errorOf[E; N, K: static[int]](
  f: typedesc[EigensystemCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not finite(x): return 0.0
  var v = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N: v[i, j] = y[N*i + j]
  let
    h = hermitianOf(x)
    size = spectralSize(h)
    hv = product(h, v)
  var residual = 0.0
  for i in 0..<N:
    for j in 0..<N:
      let r = hv[i, j] - widened(v[i, j])*widened(y[N*N + j]).re
      residual += norm2(r).toDouble
  var agreement = 0.0
  for i in 0..<N:
    agreement = max(agreement,
                    abs(widened(y[N*N + i]).re - widened(y[N*N + N + i]).re))
  sqrt(residual)/size + unitarityError(v) +
    (ascendingDefect(y, N*N, N) + agreement)/size

# Up to N = 3: the closed forms with their rescue against Jacobi rotations

func apply[T; N: static[int]](
  f: typedesc[ClosedEigenvaluesCheck];
  x: Matrix[T, N]
): Vector[T, 2*N] {.untyped, acceleratorInline.} =
  let h = hermitianPart(general(widen(x)))
  var e = default(Vector[typeof(realComponent(h[0, 0])), N])
  hermitianEigenvalues(h, e)
  let j = jacobiEigenvalues(h)
  result = default(Vector[T, 2*N])
  for i in 0..<N:
    result[i] = convertPrecision(T, element(typeof(h[0, 0]), e[i]))
    result[N + i] = convertPrecision(T, element(typeof(h[0, 0]), j[i]))

func errorOf[E; N, K: static[int]](
  f: typedesc[ClosedEigenvaluesCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not finite(x): return 0.0
  let size = spectralSize(hermitianOf(x))
  result = 0.0
  for i in 0..<N:
    result = max(result, abs(widened(y[i]).re - widened(y[N + i]).re)/size)

# Singular values against numpy, relative to the largest

func apply[T; N: static[int]](
  f: typedesc[SingularValuesCheck];
  x: Matrix[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  let s = singularValues(x)
  result = default(Vector[T, N])
  for i in 0..<N: result[i] = element(T, s[i])

func errorOf[E; N: static[int]](
  f: typedesc[SingularValuesCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, N]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  let
    reference = row(casesSingularValues(Size[N]), site)
    size = max(reference[0], 1e-300)
  result = 0.0
  for i in 0..<N:
    result = max(result, abs(widened(y[i]).re - reference[i])/size)

# a = u diag(s) v†, u and v unitary, s descending and non-negative

func apply[T; N: static[int]](
  f: typedesc[SvdCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N + N] {.untyped, acceleratorInline.} =
  let d = singularValueDecomposition(x)
  result = default(Vector[T, 2*N*N + N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = d.u[i, j]
      result[N*N + N*i + j] = d.v[i, j]
    result[2*N*N + i] = element(T, d.values[i])

func errorOf[E; N, K: static[int]](
  f: typedesc[SvdCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  var u, v = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N:
      u[i, j] = y[N*i + j]
      v[i, j] = y[N*N + N*i + j]
  var us = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N: us[i, j] = widened(u[i, j])*widened(y[2*N*N + j]).re
  let size = max(largest(N, site), 1e-300)
  var order = 0.0
  for i in 0..<N - 1:
    order = max(order, widened(y[2*N*N + i + 1]).re -
                       widened(y[2*N*N + i]).re)
  order = max(order, -widened(y[2*N*N + N - 1]).re)
  matrixSize(product(us, adjoint(v)) - widenedMatrix(x))/size +
    unitarityError(u) + unitarityError(v) + order/size

# The Sylvester equation h x + x h = c for positive definite h: against
# numpy relative to the condition of h, and its residual

func apply[T; N: static[int]](
  f: typedesc[SylvesterCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  sylvester(x, direction(Matrix[T, N], 0, 5))

func errorOf[E; N: static[int]](
  f: typedesc[SylvesterCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if hermitianSkipped(E, N, site) or not hermitianFlagged(N, site, 1):
    return 0.0
  let
    h = hermitianOf(x)
    c = widen(direction(Matrix[E, N], 0, 5))
    size = spectralSize(h)
    residual = product(h, y) + product(y, h) - c
  matrixSize(residual)/(2.0*size*matrixSize(y) + matrixSize(c))

# Up to N = 3: the closed form with its rescue against the eigensystem

func apply[T; N: static[int]](
  f: typedesc[ClosedSylvesterCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    h = hermitianPart(general(widen(x)))
    c = widen(direction(Matrix[T, N], 0, 5))
    a = convertPrecision(Matrix[T, N], sylvesterOf(h, c))
    b = convertPrecision(Matrix[T, N], sylvesterGeneral(h, c))
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = a[i, j]
      result[N*N + N*i + j] = b[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[ClosedSylvesterCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if hermitianSkipped(E, N, site) or not hermitianFlagged(N, site, 1):
    return 0.0
  let h = hermitianOf(x)
  var
    difference = 0.0
    size = 0.0
    e = default(Vector[Real[D], N])
  for i in 0..<N*N:
    difference += norm2(widened(y[i]) - widened(y[N*N + i])).toDouble
    size += norm2(widened(y[N*N + i])).toDouble
  hermitianEigenvalues(h, e)
  # The solution is as accurate as the condition λmax/λmin of h allows
  let condition = e[N - 1].toDouble/max(e[0].toDouble, 1e-300)
  sqrt(difference)/(max(sqrt(size), 1e-300)*condition)

# Eigenvalues of general matrices: each is an eigenvalue of a matrix within
# N ε |a| of a (σmin(a - λ) small), their sum is tr a, they ascend by real
# part, and they match numpy to 10⁻⁶ |a| as sets

func apply[T; N: static[int]](
  f: typedesc[GeneralEigenvaluesCheck];
  x: Matrix[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  let e = generalEigenvalues(x)
  result = default(Vector[T, N])
  for i in 0..<N: result[i] = e[i]

func errorOf[E; N: static[int]](
  f: typedesc[GeneralEigenvaluesCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, N]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  let
    a = widen(x)
    size = max(largest(N, site), 1e-300)
    reference = row(casesGeneralEigenvalues(Size[N]), site)
  var
    backward = 0.0
    sum = makeComplex[D](0, 0)
    matched = 0.0
  for i in 0..<N:
    let lambda = widened(y[i])
    var shifted = a
    for k in 0..<N: shifted[k, k] = shifted[k, k] - lambda
    backward = max(backward, singularValues(shifted)[N - 1].toDouble/size)
    sum = sum + lambda - a[i, i]
    var nearest = Inf
    for j in 0..<N:
      let r = makeComplex[D](reference[2*j], reference[2*j + 1])
      nearest = min(nearest, sqrt(norm2(lambda - r).toDouble))
    matched = max(matched, nearest/size)
  # Ascending by real part, to rounding: eigenvalues sorted in double
  # precision may tie in single, with their imaginary parts in any order
  var order = 0.0
  for i in 0..<N - 1:
    let
      p = widened(y[i])
      q = widened(y[i + 1])
    order = max(order, (p.re - q.re)/size)
  max(max(backward, sqrt(norm2(sum).toDouble)/(float64(N)*size)),
      max(order, matched*1e-8))

# Eigenphases of unitary matrices: in (-π, π], ascending, Σ e^{iθ} = tr u,
# and against numpy on the circle

func apply[T; N: static[int]](
  f: typedesc[EigenphasesCheck];
  x: Matrix[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  let e = eigenphases(x)
  result = default(Vector[T, N])
  for i in 0..<N: result[i] = element(T, e[i])

func errorOf[E; N: static[int]](
  f: typedesc[EigenphasesCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 2): return 0.0
  let reference = row(casesEigenphases(Size[N]), site)
  var
    sum = makeComplex[D](0, 0)
    matched = 0.0
    range = 0.0
  for i in 0..<N:
    let theta = widened(y[i]).re
    sum = sum + makeComplex[D](cos(theta), sin(theta)) - widened(x[i, i])
    range = max(range, max(theta - PI, -PI - theta))
    var nearest = Inf
    for j in 0..<N:
      nearest = min(nearest, abs(2.0*sin(0.5*(theta - reference[j]))))
    matched = max(matched, nearest)
  max(max(sqrt(norm2(sum).toDouble)/float64(N), matched),
      max(ascendingDefect(y, 0, N), range))

# Real matrices: the eigenvalues of general ones, as real and imaginary
# parts, by the same identities

type RealGeneralEigenvaluesCheck = object

func apply[T; N: static[int]](
  f: typedesc[RealGeneralEigenvaluesCheck];
  x: Matrix[T, N]
): Vector[T, 2*N] {.untyped, acceleratorInline.} =
  let e = generalEigenvalues(x)
  result = default(Vector[T, 2*N])
  for i in 0..<N:
    result[i] = realComponent(e[i])
    result[N + i] = imagPart(e[i])

func errorOf[E; N, K: static[int]](
  f: typedesc[RealGeneralEigenvaluesCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not finite(x): return 0.0
  let
    a = complexifiedMatrix(widen(x))
    size = max(matrixSize(a), 1e-300)
  var
    backward = 0.0
    sum = makeComplex[D](0, 0)
    conjugates = 0.0
  for i in 0..<N:
    let lambda = makeComplex[D](widened(y[i]).re, widened(y[N + i]).re)
    var shifted = a
    for k in 0..<N: shifted[k, k] = shifted[k, k] - lambda
    backward = max(backward, singularValues(shifted)[N - 1].toDouble/size)
    sum = sum + lambda - a[i, i]
    # Complex eigenvalues of a real matrix come in conjugate pairs
    var nearest = Inf
    for j in 0..<N:
      let mu = makeComplex[D](widened(y[j]).re, -widened(y[N + j]).re)
      nearest = min(nearest, sqrt(norm2(lambda - mu).toDouble))
    conjugates = max(conjugates, nearest/size)
  max(max(backward, sqrt(norm2(sum).toDouble)/(float64(N)*size)),
      conjugates*1e-8)

proc checkRealEigensystems[E; N: static[int]](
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
  report("eigensystem", checkSites(l, x, EigensystemCheck,
                                   Vector[E, N*N + 2*N]), 16.0*n*eps)
  report("eigensystem, symmetric cases",
         checkSites(l, h, EigensystemCheck, Vector[E, N*N + 2*N]),
         16.0*n*eps)
  when N <= 3:
    report("closed eigenvalues against Jacobi",
           checkSites(l, x, ClosedEigenvaluesCheck, Vector[E, 2*N]),
           16.0*n*eps)
  report("singularValueDecomposition",
         checkSites(l, x, SvdCheck, Vector[E, 2*N*N + N]), 16.0*n*eps)
  report("generalEigenvalues",
         checkSites(l, x, RealGeneralEigenvaluesCheck, Vector[E, 2*N]),
         64.0*n*eps)

proc checkEigensystems[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  type M = Matrix[E, N]
  let
    eps = roundoff(E)
    x = fillCases(l, M, GeneralCases)
    h = fillCases(l, M, HermitianCases)
    u = fillCases(l, M, UnitaryCases)
    n = float64(N)
  print name
  report("eigenvalues", checkSites(l, x, EigenvaluesCheck, Vector[E, N]),
         16.0*n*eps)
  report("eigensystem, general cases",
         checkSites(l, x, EigensystemCheck, Vector[E, N*N + 2*N]),
         16.0*n*eps)
  report("eigensystem, Hermitian cases",
         checkSites(l, h, EigensystemCheck, Vector[E, N*N + 2*N]),
         16.0*n*eps)
  when N <= 3:
    report("closed eigenvalues against Jacobi",
           checkSites(l, x, ClosedEigenvaluesCheck, Vector[E, 2*N]),
           16.0*n*eps)
    report("closed eigenvalues against Jacobi, Hermitian cases",
           checkSites(l, h, ClosedEigenvaluesCheck, Vector[E, 2*N]),
           16.0*n*eps)
    report("closed Sylvester against the eigensystem",
           checkSites(l, h, ClosedSylvesterCheck, Vector[E, 2*N*N]),
           64.0*n*eps)
  report("singularValues",
         checkSites(l, x, SingularValuesCheck, Vector[E, N]), 16.0*n*eps)
  report("singularValueDecomposition",
         checkSites(l, x, SvdCheck, Vector[E, 2*N*N + N]), 16.0*n*eps)
  report("sylvester", checkSites(l, h, SylvesterCheck, M), 16.0*n*eps)
  report("generalEigenvalues",
         checkSites(l, x, GeneralEigenvaluesCheck, Vector[E, N]),
         64.0*n*eps)
  report("eigenphases", checkSites(l, u, EigenphasesCheck, Vector[E, N]),
         64.0*n*eps)

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkEigensystems[Complex[D], 1](l, "Complex[D], N = 1")
  checkEigensystems[Complex[D], 2](l, "Complex[D], N = 2")
  checkEigensystems[Complex[D], 3](l, "Complex[D], N = 3")
  checkEigensystems[Complex[D], 4](l, "Complex[D], N = 4")
  checkEigensystems[Complex[D], 8](l, "Complex[D], N = 8")
  checkEigensystems[Complex[S], 2](l, "Complex[S], N = 2")
  checkEigensystems[Complex[S], 3](l, "Complex[S], N = 3")
  checkRealEigensystems[Real[D], 2](l, "Real[D], N = 2")
  checkRealEigensystems[Real[D], 3](l, "Real[D], N = 3")
  checkRealEigensystems[Real[D], 4](l, "Real[D], N = 4")
  print "flops for N = 3: eigenvalues ",
        eigenvaluesFlops(Matrix[Complex[D], 3]), ", eigensystem ",
        eigensystemFlops(Matrix[Complex[D], 3]), ", SVD ",
        singularValueDecompositionFlops(Matrix[Complex[D], 3])
  require(failures() == 0, "teigensystems: some checks failed")
  print "teigensystems: every check passed"

remix.init()
run()
remix.finalize()
