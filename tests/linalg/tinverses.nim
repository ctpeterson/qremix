#[
file: tests/linalg/tinverses.nim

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

## Determinants, adjugates, inverses, linear solves, characteristic
## polynomials and the logarithm of the determinant with its tangent and
## cotangent, against numpy and by identities, for N = 1, 2, 3, 4 and 8 in
## double and single precision, in Packed and Dense loops. Each error is
## relative to the size the result could have, and each tolerance a small
## multiple of N and the unit roundoff.

import qremix
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/inverses
import decompositioncases
import decompositionchecks

import std/math

type
  DeterminantCheck = object
  LogDeterminantCheck = object
  InverseCheck = object
  AdjugateCheck = object
  SolveCheck = object
  SolveMatrixCheck = object
  CharacteristicCheck = object
  LogTangentCheck = object
  LogCotangentCheck = object
  GroupInverseCheck = object

func binomial(n, k: int): float64 =
  ## n choose k
  result = 1.0
  for i in 1..k: result = result*float64(n - k + i)/float64(i)

# det, against numpy, relative to |a|^N

func apply[T; N: static[int]](
  f: typedesc[DeterminantCheck];
  x: Matrix[T, N]
): Vector[T, 1] {.untyped, acceleratorInline.} =
  result = default(Vector[T, 1])
  result[0] = determinant(x)

func errorOf[E; N: static[int]](
  f: typedesc[DeterminantCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, 1]
): float64 {.untyped.} =
  if not usable(E, N, site, 32, N): return 0.0
  let
    reference = row(casesDeterminant(Size[N]), site)
    r = makeComplex[D](reference[0], reference[1])
    d = widened(y[0])
  if d == r: 0.0
  else: sqrt(norm2(d - r).toDouble)/pow(largest(N, site), float64(N))

# ln det, against numpy, where the matrix is well conditioned; the
# imaginary part is compared modulo 2π

func apply[T; N: static[int]](
  f: typedesc[LogDeterminantCheck];
  x: Matrix[T, N]
): Vector[T, 1] {.untyped, acceleratorInline.} =
  result = default(Vector[T, 1])
  result[0] = logDeterminant(x)

func errorOf[E; N: static[int]](
  f: typedesc[LogDeterminantCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, 1]
): float64 {.untyped.} =
  if not usable(E, N, site, 17): return 0.0
  let
    reference = row(casesLogDeterminant(Size[N]), site)
    r = makeComplex[D](reference[0], reference[1])
  # ln of the scale contributes its own rounding, of the size of ln det
  sqrt(norm2(wrapped(widened(y[0]) - r)).toDouble)/
    (float64(N)*condition(N, site) + abs(reference[0]))

# a a⁻¹ = 1

func apply[T; N: static[int]](
  f: typedesc[InverseCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  inverse(x)

func errorOf[E; N: static[int]](
  f: typedesc[InverseCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 1): return 0.0
  var e = 0.0
  for i in 0..<N:
    for j in 0..<N:
      var s = makeComplex[D](if i == j: -1.0 else: 0.0, 0.0)
      for q in 0..<N: s = s + widened(x[i, q])*widened(y[q, j])
      e += norm2(s).toDouble
  sqrt(e)/condition(N, site)

# adj(a) a = det(a), relative to |a|^N

func apply[T; N: static[int]](
  f: typedesc[AdjugateCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  adjugate(x)

func errorOf[E; N: static[int]](
  f: typedesc[AdjugateCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 32, N): return 0.0
  let
    reference = row(casesDeterminant(Size[N]), site)
    d = makeComplex[D](reference[0], reference[1])
  var e = 0.0
  for i in 0..<N:
    for j in 0..<N:
      var s = if i == j: -d else: makeComplex[D](0, 0)
      for q in 0..<N: s = s + widened(y[i, q])*widened(x[q, j])
      e += norm2(s).toDouble
  if e == 0.0: 0.0 else: sqrt(e)/pow(largest(N, site), float64(N))

# a x = b: the backward error |a x - b|/(|a| |x| + |b|)

func apply[T; N: static[int]](
  f: typedesc[SolveCheck];
  x: Matrix[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  solve(x, column(direction(Matrix[T, N], 0, 1), 0))

func errorOf[E; N: static[int]](
  f: typedesc[SolveCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 1): return 0.0
  let b = column(direction(Matrix[E, N], 0, 1), 0)
  var
    e = 0.0
    sx = 0.0
    sb = 0.0
  for i in 0..<N:
    var s = -widened(b[i])
    for q in 0..<N: s = s + widened(x[i, q])*widened(y[q])
    e += norm2(s).toDouble
    sx += norm2(widened(y[i])).toDouble
    sb += norm2(widened(b[i])).toDouble
  sqrt(e)/(largest(N, site)*sqrt(sx) + sqrt(sb))

func apply[T; N: static[int]](
  f: typedesc[SolveMatrixCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  solve(x, direction(Matrix[T, N], 0, 2))

func errorOf[E; N: static[int]](
  f: typedesc[SolveMatrixCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 1): return 0.0
  let b = direction(Matrix[E, N], 0, 2)
  matrixSize(widen(x)*widen(y) - widen(b))/
    (largest(N, site)*matrixSize(y) + matrixSize(b))

# The coefficients of det(λ - a), against numpy, relative to |a|^(N - j)
# times the binomial coefficient that bounds them

func apply[T; N: static[int]](
  f: typedesc[CharacteristicCheck];
  x: Matrix[T, N]
): Vector[T, N + 1] {.untyped, acceleratorInline.} =
  characteristicPolynomial(x)

func errorOf[E; N, K: static[int]](
  f: typedesc[CharacteristicCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site, N): return 0.0
  let reference = row(casesCharacteristic(Size[N]), site)
  result = 0.0
  for j in 0..N:
    let
      r = makeComplex[D](reference[2*j], reference[2*j + 1])
      bound = binomial(N, j)*pow(largest(N, site), float64(N - j))
      d = sqrt(norm2(widened(y[j]) - r).toDouble)
    if d > 0.0: result = max(result, d/bound)

# The tangent of ln det along dm, of the size of a, against central
# differences in double precision, relative to |a⁻¹| |dm|, for cases with
# condition up to 10³, where differences with a step of 10⁻⁵ are accurate
# to 10⁻⁸

func apply[T; N: static[int]](
  f: typedesc[LogTangentCheck];
  x: Matrix[T, N]
): Vector[T, 1] {.untyped, acceleratorInline.} =
  result = default(Vector[T, 1])
  result[0] = logDeterminantTangent(x, maxAbs(x)*direction(Matrix[T, N], 0, 3))

func errorOf[E; N: static[int]](
  f: typedesc[LogTangentCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, 1]
): float64 {.untyped.} =
  if not usable(E, N, site, 1) or condition(N, site) > 1e3: return 0.0
  # The differences are of a/|a|, which leaves the tangent as it is
  let
    a = widen(x)/maxAbs(widen(x))
    dm = direction(Matrix[Complex[D], N], 0, 3)
    h = 1e-5
    fd = wrapped(logDeterminant(a + h*dm) - logDeterminant(a - h*dm))*(0.5/h)
  sqrt(norm2(widened(y[0]) - fd).toDouble)*largest(N, site)/
    (maxAbs(widen(x)).toDouble*condition(N, site)*matrixSize(dm))

# The cotangent g for σ against the tangent t in double precision:
# Re(conj(σ) t) = Re tr(g† dm), relative to |σ| |a⁻¹| |dm|

func apply[T; N: static[int]](
  f: typedesc[LogCotangentCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  logDeterminantCotangent(x, direction(Matrix[T, N], 0, 4)[0, 0])

func errorOf[E; N: static[int]](
  f: typedesc[LogCotangentCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 1): return 0.0
  let
    a = widen(x)
    dm = maxAbs(a)*direction(Matrix[Complex[D], N], 0, 3)
    sigma = widened(direction(Matrix[E, N], 0, 4)[0, 0])
    t = logDeterminantTangent(a, dm)
    left = (conj(sigma)*t).re
    right = pairing(y, dm)
  abs(left - right)*largest(N, site)/
    (sqrt(norm2(sigma).toDouble)*condition(N, site)*matrixSize(dm))

# The inverse of a matrix of U(N) is its adjoint, in the group

func apply[T; N: static[int]](
  f: typedesc[GroupInverseCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  let
    u = trusted(UnitaryMatrix[D, N], x)
    v = inverse(u)
  when typeof(v) isnot typeof(u): {.error: "inverse leaves the group".}
  general(u*v)

func errorOf[E; N: static[int]](
  f: typedesc[GroupInverseCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  if not usable(E, N, site, 2): return 0.0
  unitarityError(y)

proc checkInverses[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  type M = Matrix[E, N]
  let
    eps = roundoff(E)
    x = fillCases(l, M, GeneralCases)
    n = float64(N)
  print name
  report("determinant", checkSites(l, x, DeterminantCheck, Vector[E, 1]),
         16.0*n*eps)
  report("logDeterminant",
         checkSites(l, x, LogDeterminantCheck, Vector[E, 1]), 16.0*eps)
  report("inverse", checkSites(l, x, InverseCheck, M), 32.0*n*eps)
  report("adjugate", checkSites(l, x, AdjugateCheck, M), 16.0*n*n*eps)
  report("solve", checkSites(l, x, SolveCheck, Vector[E, N]), 16.0*n*eps)
  report("solve, matrix", checkSites(l, x, SolveMatrixCheck, M), 16.0*n*eps)
  report("characteristicPolynomial",
         checkSites(l, x, CharacteristicCheck, Vector[E, N + 1]),
         (if N <= 3: 16.0 else: 1e3)*n*eps)
  report("logDeterminantTangent",
         checkSites(l, x, LogTangentCheck, Vector[E, 1]),
         64.0*n*eps + 1e-8)
  report("logDeterminantCotangent",
         checkSites(l, x, LogCotangentCheck, M), 64.0*n*eps)

proc checkGroupInverse[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  var x = l.newField(Matrix[E, N])
  within Host:
    var v = x.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      v[n] = caseMatrix(Matrix[E, N], row(casesPolar(Size[N]), site))
  report(name & ": inverse in U(N)",
         checkSites(l, x, GroupInverseCheck, Matrix[E, N]),
         16.0*float64(N)*roundoff(E))

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkInverses[Complex[D], 1](l, "Complex[D], N = 1")
  checkInverses[Complex[D], 2](l, "Complex[D], N = 2")
  checkInverses[Complex[D], 3](l, "Complex[D], N = 3")
  checkInverses[Complex[D], 4](l, "Complex[D], N = 4")
  checkInverses[Complex[D], 8](l, "Complex[D], N = 8")
  checkInverses[Complex[S], 3](l, "Complex[S], N = 3")
  checkInverses[Complex[S], 4](l, "Complex[S], N = 4")
  checkGroupInverse[Complex[D], 3](l, "Complex[D], N = 3")
  checkGroupInverse[Complex[S], 2](l, "Complex[S], N = 2")
  print "flops of inverse for N = 3: ", inverseFlops(Matrix[Complex[D], 3])
  require(failures() == 0, "tinverses: some checks failed")
  print "tinverses: every check passed"

remix.init()
run()
remix.finalize()
