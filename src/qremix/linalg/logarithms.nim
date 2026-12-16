#[
file: src/qremix/linalg/logarithms.nim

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

## Principal logarithms of site matrices, with their tangents and
## cotangents: log u of a matrix of a group is an element of its algebra,
## and log m of any other matrix is the general matrix x with e^x = m whose
## eigenvalues have imaginary parts in (-π, π).
##
## ```nim
## let
##   x = log(u)                  # SpecialUnitaryAlgebraMatrix[D, 3]
##   y = log(m)                  # Matrix[Complex[D], 3]
##   dx = logTangent(u, du)      # general
##   g = logCotangent(u, sigma)  # general
## ```
##
## Logarithms are computed in double precision for every precision, by
## inverse scaling and squaring (Kenney and Laub, SIAM J. Matrix Anal. Appl.
## 10 (1989) 191; Higham, "Functions of Matrices" (SIAM, 2008), chapter 11):
## square roots by the iteration of Denman and Beavers (Appl. Math. Comput.
## 2 (1976) 63) until |a - 1|_F ≤ 1/4, then log(1 + x) =
## 2 artanh(x (2 + x)⁻¹) by its series, times 2^s. U(1), SO(2) and
## SU(2) = Sp(2) have closed forms, in the precision of the matrix: with
## u = cos θ + (sin θ) n, log u = θ n.
## Elements of O(n) of determinant -1 have no logarithm in o(n).
##
## The result of a group is the principal logarithm projected onto the algebra
## (algebraprojections.nim), which is the principal logarithm itself
## wherever that is in the algebra, except for SU(n), n ≥ 3. There the
## eigenphases of the principal logarithm, in (-π, π], can add up to 2πk
## rather than zero, as near the center elements e^(2πij/n), and log u is
## instead the logarithm whose eigenphases add up to zero and lie in an
## interval (c - 2π, c]: the principal one moved by -2π in its k largest
## eigenphases (+2π in its -k smallest for k < 0), so that e^(log u) = u for
## every u of SU(n), including the center elements and the matrices with
## eigenvalues -1. Its cut is placed in the largest gap between the
## eigenphases of u, which Cardano's formula gives for SU(3) and the
## shifted QR algorithm of eigensystems.nim for larger n, and the moved
## eigenphases are those of eigenvectors by Jacobi rotations; see
## centeredLog below. For the other groups an eigenvalue -1 is a point where
## the principal logarithm is not defined: SU(2) gives log(-1) =
## diag(iπ, -iπ), SO(2) gives the rotation by π, and the others give a
## matrix that need not be finite. Near it the square roots lose accuracy as
## ε/δ, for an eigenphase at a distance δ from π, and take more iterations:
## about 26 for δ = 10⁻⁶ rather than 5. A matrix that is not of a group with
## eigenvalues on the negative real axis or zero has no principal logarithm:
## its result is not finite or not a logarithm.
##
## The derivatives are those of the logarithm computed, the principal one
## or that of SU(n) above, as a function of all matrices, projected onto the
## algebra for groups: the tangent by differentiating every step of the
## inverse scaling and squaring, and the cotangent as the tangent at m†,
## L(m)* = L(m†) (Higham, "Functions of Matrices", chapter 3). Where moved
## and unmoved eigenphases of SU(n) coincide the logarithm is not
## differentiable, and near there its derivatives grow as the inverse of
## their distance; exactly there, the derivatives returned leave out the
## term of each such pair, so that they stay finite.
##
## The iterations stop when every SIMD lane has converged, with a fixed upper
## bound: the number of steps depends on the matrices, as the number of
## squarings of exp does, but no lane takes a branch of its own.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/inverses
from qremix/linalg/basics import productOf, adjointProductOf,
  productAdjointOf
import qremix/linalg/eigensystems
import qremix/linalg/algebraprojections
from qremix/linalg/scalars import addFlops, multiplyFlops, realTimesFlops,
  modulusSquaredFlops, matrixProductFlops, isComplexType, anyLane

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

include private/special

const
  RootTheta = 0.25
  MostRoots = 64
  MostIterations = 64
  Converged = 1e-10
  Pi = 3.141592653589793
  Tiny = 1e-300
  AtanhTerms = 9

{.push noinit.}

template widenedPrecision(T: untyped): bool {.untyped.} =
  sizeof(wideType(T)) != sizeof(T)

# Square roots by Denman and Beavers: y → (y + z⁻¹)/2, z → (z + y⁻¹)/2 from
# y = a, z = 1, which converge quadratically to a^(1/2) and a^(-1/2). The
# iteration runs until the relative change of y is below 10⁻⁵ in every lane,
# then twice more.

func squareRoot[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  var
    y = a
    z = identity(Matrix[T, N])
    going = true
    k = 0
  while going and k < MostIterations:
    let
      yi = inverseOf(y)
      next = 0.5*(y + inverseOf(z))
    going = anyLane(norm2(next - y) > Converged*norm2(next))
    z = 0.5*(z + yi)
    y = next
    k = k + 1
  for j in 0..<2:
    let yi = inverseOf(y)
    y = 0.5*(y + inverseOf(z))
    z = 0.5*(z + yi)
  y

func squareRoot[T; N: static[int]](
  a, da: Matrix[T, N]
): (Matrix[T, N], Matrix[T, N]) {.untyped, acceleratorInline.} =
  ## The same with its tangent along da: dy⁻¹ = -y⁻¹ dy y⁻¹
  var
    y = a
    dy = da
    z = identity(Matrix[T, N])
    dz = 0.0*da
    going = true
    k = 0
  while k < MostIterations + 2:
    let
      yi = inverseOf(y)
      zi = inverseOf(z)
      next = 0.5*(y + zi)
      dnext = 0.5*(dy - productOf(productOf(zi, dz), zi))
    if going:
      going = anyLane(norm2(next - y) > Converged*norm2(next))
      if not going: k = MostIterations - 1
    dz = 0.5*(dz - productOf(productOf(yi, dy), yi))
    z = 0.5*(z + yi)
    y = next
    dy = dnext
    k = k + 1
  (y, dy)

func generalLog[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  let n = sqrt(norm2(a))
  var
    y = a
    scale = 0.0*n + 2.0
  for k in 0..<MostRoots:
    let active = norm2(y - 1.0) > RootTheta*RootTheta
    if not anyLane(active): break
    y = remixChoose(active, squareRoot(y), y)
    scale = remixChoose(active, 2.0*scale, scale)
  let
    x = y - 1.0
    z = productOf(x, inverseOf(x + 2.0))
    w = productOf(z, z)
  var p = identity(Matrix[T, N])*(1.0/float64(2*AtanhTerms - 1))
  for k in countdown(AtanhTerms - 2, 0):
    p = productOf(w, p) + 1.0/float64(2*k + 1)
  scale*productOf(z, p)

func generalLogPair[T; N: static[int]](
  a, da: Matrix[T, N]
): (Matrix[T, N], Matrix[T, N]) {.untyped, acceleratorInline.} =
  ## generalLog(a) and its tangent along da
  let n = sqrt(norm2(a))
  var
    y = a
    dy = da
    scale = 0.0*n + 2.0
  for k in 0..<MostRoots:
    let active = norm2(y - 1.0) > RootTheta*RootTheta
    if not anyLane(active): break
    let (r, dr) = squareRoot(y, dy)
    y = remixChoose(active, r, y)
    dy = remixChoose(active, dr, dy)
    scale = remixChoose(active, 2.0*scale, scale)
  let
    x = y - 1.0
    q = inverseOf(x + 2.0)
    z = productOf(x, q)
    dz = productOf(dy - productOf(z, dy), q)
    w = productOf(z, z)
    dw = productOf(dz, z) + productOf(z, dz)
  var
    p = identity(Matrix[T, N])*(1.0/float64(2*AtanhTerms - 1))
    dp = 0.0*dz
  for k in countdown(AtanhTerms - 2, 0):
    dp = productOf(dw, p) + productOf(w, dp)
    p = productOf(w, p) + 1.0/float64(2*k + 1)
  (scale*productOf(z, p), scale*(productOf(dz, p) + productOf(z, dp)))

func generalLogTangent[T; N: static[int]](a, da: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  let (value, tangent) = generalLogPair(a, da)
  tangent

func su2Log[T](
  u: Matrix[T, 2];
  v: Matrix[T, 2]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  ## u = cos θ + v with v = (sin θ) n of su(2), |n|_F² = 2: log u = θ n,
  ## and diag(iπ, -iπ) at u = -1
  let
    c = 0.5*reOf(u[0, 0] + u[1, 1])
    s = sqrt(0.5*norm2(v))
    theta = atan2(s, c)
    turn = entryOf(T, 0.0*c, 0.0*c + Pi)
  var half = 0.0*u
  half[0, 0] = turn
  half[1, 1] = -turn
  remixChoose(s < Tiny and c < 0.0, half, (theta/(s + Tiny))*v)

func so2Log[T](u: Matrix[T, 2]): Matrix[T, 2] {.untyped, acceleratorInline.} =
  ## The rotation by θ = atan2(sin θ, cos θ), π at u = -1
  let theta = atan2(0.5*(u[1, 0] - u[0, 1]), 0.5*(u[0, 0] + u[1, 1]))
  var x = 0.0*u
  x[0, 1] = -theta
  x[1, 0] = theta
  x

# Logarithms of SU(n), n ≥ 3, whose eigenphases add up to zero. The
# logarithm iω + log(e^(-iω) u) has its eigenphases in (ω - π, ω + π]; ω
# puts the cut, ω + π, in the middle of the largest gap between the
# eigenphases of u, at least π/n from each, so that the inverse scaling and
# squaring is far from its own cut at -1. Its eigenphases then add up to 2πk,
# and the k largest (or -k smallest, for k < 0) are moved by -2π (+2π), the
# fewest and cheapest moves to a sum of zero: l - 2πi Σ_j w_j v_j v_j†, for
# the eigenvectors v_j of the Hermitian -i l by Jacobi rotations
# (eigensystems.nim) and weights w_j of 1, -1 or 0. These are a basis of each
# eigenspace, so the result is a logarithm even where moved and unmoved
# eigenphases coincide, as at the center elements e^(2πij/n) of SU(n), whose
# logarithms in su(n) are not unique. Its tangent is that of the primary
# function with these branches: the tangent of iω + log(e^(-iω) u) less 2π
# v (G ∘ (v† dl v)) v†, G_ij = (w_i - w_j)/(h_i - h_j) (Daleckii and Krein;
# Higham, "Functions of Matrices", theorem 3.11), for the eigenvalues h_j of
# -i l.

func largestGapCut[R; N: static[int]](
  e: Vector[R, N]
): R {.untyped, acceleratorInline.} =
  ## The middle of the largest gap between ascending phases e in (-π, π] on
  ## the circle, less π
  var
    widest = e.data[0] + 2.0*Pi - e.data[N - 1]
    cut = e.data[N - 1] + 0.5*widest
  for j in 0..<N - 1:
    let
      gap = e.data[j + 1] - e.data[j]
      wider = gap > widest
    cut = remixChoose(wider, e.data[j] + 0.5*gap, cut)
    widest = remixChoose(wider, gap, widest)
  cut - Pi

func eigenphaseCut[T; N: static[int]; R](
  a: Matrix[T, N];
  r: typedesc[R]
): R {.untyped, acceleratorInline.} =
  ## ω for a of SU(N): from the trace for N = 3, else from the eigenphases
  when N == 3: su3Cut(trace(a))
  else:
    var e = default(Vector[R, N])
    eigenphasesInto(a, e)
    largestGapCut(e)

func shiftWeight[R](k: R; j, n: int): R {.untyped, acceleratorInline.} =
  ## 1 for the k largest of n ascending eigenphases when k > 0, -1 for the
  ## -k smallest when k < 0, else 0
  remixChoose(k > float64(n - j) - 0.5, 1.0 + 0.0*k, 0.0*k) -
    remixChoose(k < 0.5 - float64(j + 1), 1.0 + 0.0*k, 0.0*k)

func hermitianOfLog[T; N: static[int]](l: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## -i (l - l†)/2
  result = l
  for a in 0..<N:
    for b in 0..<N:
      let d = l.data[a][b] - conj(l.data[b][a])
      result.data[a][b] = entryOf(T, 0.5*imOf(d), -0.5*reOf(d))

{.pop.}

{.push noinit.}

func centeredLog[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The logarithm of a of SU(N) whose eigenphases add up to zero
  let
    omega = eigenphaseCut(a, typeof(reOf(a.data[0][0])))
    l = generalLog(expi((-1.0)*omega)*a) + entryOf(T, 0.0*omega, omega)
    k = nearest(imOf(trace(l))*(0.5/Pi))
  result = l
  if anyLane(k*k > 0.25):
    var
      e = default(Vector[typeof(k), N])
      v = default(Matrix[T, N])
      q = 0.0*l
    jacobiEigensystem(hermitianOfLog(l), e, v, WithVectors)
    for j in 0..<N:
      let w = shiftWeight(k, j, N)
      for b in 0..<N:
        for c in 0..<N:
          q.data[b][c] = q.data[b][c] + w*(v.data[b][j]*conj(v.data[c][j]))
    result = l - entryOf(T, 0.0*k, 2.0*Pi + 0.0*k)*q

func centeredLogTangent[T; N: static[int]](
  a, da: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of centeredLog at a along da
  let
    omega = eigenphaseCut(a, typeof(reOf(a.data[0][0])))
    r = expi((-1.0)*omega)
    (value, dl) = generalLogPair(r*a, r*da)
    l = value + entryOf(T, 0.0*omega, omega)
    k = nearest(imOf(trace(l))*(0.5/Pi))
  result = dl
  if anyLane(k*k > 0.25):
    var
      e = default(Vector[typeof(k), N])
      v = default(Matrix[T, N])
    jacobiEigensystem(hermitianOfLog(l), e, v, WithVectors)
    var m = productOf(adjointProductOf(v, dl), v)
    for i in 0..<N:
      for j in 0..<N:
        let
          dw = shiftWeight(k, i, N) - shiftWeight(k, j, N)
          de = e.data[i] - e.data[j]
          apart = de*de > 0.0
          safe = remixChoose(apart, de, 1.0 + 0.0*de)
          g = remixChoose(dw*dw > 0.25, remixChoose(apart, dw/safe, 0.0*dw),
                          0.0*dw)
        m.data[i][j] = g*m.data[i][j]
    result = dl - (2.0*Pi)*productAdjointOf(productOf(v, m), v)

func groupLog[T; N: static[int]; G](u: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  when G is Unitary[Fundamental] and N == 1:
    var x = 0.0*general(u)
    x[0, 0] = entryOf(T, 0.0*arg(u[0, 0]), arg(u[0, 0]))
    x
  elif (G is SpecialUnitary[Fundamental] or G is Symplectic[Fundamental] or
        G is SpecialSymplectic[Fundamental]) and N == 2:
    su2Log(general(u), general(lieAlgebraProjection(u)))
  elif (G is SpecialOrthogonal[Fundamental] or G is Orthogonal[Fundamental]) and
       N == 2:
    so2Log(general(u))
  elif G is SpecialUnitary[Fundamental] and N >= 3:
    when widenedPrecision(T):
      convertPrecision(Matrix[T, N], centeredLog(widen(general(u))))
    else: centeredLog(general(u))
  elif widenedPrecision(T):
    convertPrecision(Matrix[T, N], generalLog(widen(general(u))))
  else: generalLog(general(u))

func log*[T; N: static[int]; G: LieGroup](
  u: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  ## The logarithm of u in the algebra of u's group: the principal one,
  ## projected onto the algebra, and for SU(n), n ≥ 3, the one whose
  ## eigenphases add up to zero, so that e^(log u) = u
  lieAlgebraProjection(groupLog(u), TaggedMatrix[T, N, G])

func log*[T; N: static[int]; G](m: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The principal logarithm of a matrix that is not of a group
  when widenedPrecision(T):
    convertPrecision(Matrix[T, N], generalLog(widen(general(m))))
  else: generalLog(general(m))

func principalLogTangent[T; N: static[int]](
  a, da: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when widenedPrecision(T):
    convertPrecision(Matrix[T, N], generalLogTangent(widen(a), widen(da)))
  else: generalLogTangent(a, da)

func groupLogTangent[T; N: static[int]; G](
  a, da: Matrix[T, N];
  group: typedesc[G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of the logarithm that log takes for matrices of G
  when G is SpecialUnitary[Fundamental] and N >= 3:
    when widenedPrecision(T):
      convertPrecision(Matrix[T, N], centeredLogTangent(widen(a), widen(da)))
    else: centeredLogTangent(a, da)
  else: principalLogTangent(a, da)

func logTangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of log at m along dm, a general matrix
  when G is LieGroup:
    general(lieAlgebraProjection(
      groupLogTangent(general(m), general(dm), G), TaggedMatrix[T, N, G]
    ))
  else: principalLogTangent(general(m), general(dm))

func logCotangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of log at m of sigma: the tangent at m† along sigma, after
  ## projecting sigma onto the algebra for a matrix of a group
  when G is LieGroup:
    groupLogTangent(
      adj(general(m)),
      general(lieAlgebraProjection(sigma, TaggedMatrix[T, N, G])),
      G
    )
  else: principalLogTangent(adj(general(m)), general(sigma))

{.pop.}

# Counts of real floating-point operations, as scalars.nim counts them, with
# the numbers of steps that depend on the matrix given: `roots`, the square
# roots of the inverse scaling and squaring, `iterations`, the Denman-Beavers
# steps of each before its two final ones, and for SU(n), n ≥ 3, whether
# `moved` eigenphases needed Jacobi rotations. Conversions of precision are
# copies and not counted.

func generalLogFlops*(n, roots, iterations: int; complex, tangent: bool): int =
  ## The inverse scaling and squaring of an n by n matrix, with its tangent
  ## where tangent is true
  let
    p = matrixProductFlops(n, complex)
    a = n*n*addFlops(complex)
    s = n*n*realTimesFlops(complex)
    inverse = inverseFlops(n, complex)
    norm = n*n*modulusSquaredFlops(complex)
    test = n + norm
    converge = a + 2*norm + 1
    step =
      if tangent: 2*inverse + 4*p + 4*a + 4*s
      else: 2*inverse + 2*a + 2*s
  result = norm + 1 + roots*(test + iterations*(step + converge) + 2*step + 1) +
    test + 2*n + inverse + 3*p + 2*s + (AtanhTerms - 1)*(p + n)
  if tangent:
    result += 6*p + 3*a + 2*s + (AtanhTerms - 1)*(2*p + a)

func su3CutFlops(): int =
  ## cubeRootCut, counted line by line
  173

func centeredLogFlops*(n, roots, iterations: int; moved, tangent: bool): int =
  ## centeredLog of SU(n), n ≥ 3, or with tangent its tangent
  let
    p = matrixProductFlops(n, true)
    cut = if n == 3: su3CutFlops() else: shiftedQrFlops(n, true) + 4*n + 1
    rotation = (if tangent: 2 else: 1)*n*n*multiplyFlops(true)
  result = cut + 2 + rotation + 2*n + 2*(n - 1) + 3 +
    generalLogFlops(n, roots, iterations, true, tangent)
  if moved:
    result += 1 + 4*n*n + jacobiEigensystemFlops(n, true, true) + 2*n
    if tangent: result += 4*p + 5*n*n + n*n*realTimesFlops(true) + 4*n*n
    else: result += n*n*n*10 + n*n*(multiplyFlops(true) + addFlops(true))

template logOfFlops[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots, iterations: int;
  moved, tangent: bool
): int {.untyped.} =
  when G is Unitary[Fundamental] and N == 1 and not tangent: 1
  elif (G is SpecialUnitary[Fundamental] or G is Symplectic[Fundamental] or
        G is SpecialSymplectic[Fundamental]) and N == 2 and not tangent:
    31 + lieAlgebraProjectionFlops(TaggedMatrix[T, N, G])
  elif (G is SpecialOrthogonal[Fundamental] or G is Orthogonal[Fundamental]) and
       N == 2 and not tangent:
    5
  elif G is SpecialUnitary[Fundamental] and N >= 3:
    centeredLogFlops(N, roots, iterations, moved, tangent)
  else: generalLogFlops(N, roots, iterations, isComplexType(T), tangent)

template logFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false
): int {.untyped.} =
  ## Real floating-point operations of log for one site of type m
  when G is LieGroup:
    logOfFlops(m, roots, iterations, moved, false) +
      lieAlgebraProjectionFlops(TaggedMatrix[T, N, G])
  else: logOfFlops(m, roots, iterations, moved, false)

template logTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false
): int {.untyped.} =
  ## Real floating-point operations of logTangent at a site of type m
  when G is LieGroup:
    logOfFlops(m, roots, iterations, moved, true) +
      lieAlgebraProjectionFlops(TaggedMatrix[T, N, G])
  else: logOfFlops(m, roots, iterations, moved, true)

template logCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false
): int {.untyped.} =
  ## Real floating-point operations of logCotangent at a site of type m
  when G is LieGroup:
    logOfFlops(m, roots, iterations, moved, true) +
      lieAlgebraProjectionFlops(TaggedMatrix[T, N, G])
  else: logOfFlops(m, roots, iterations, moved, true)
