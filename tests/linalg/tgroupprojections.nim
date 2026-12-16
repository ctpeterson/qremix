#[
file: tests/linalg/tgroupprojections.nim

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

## Projections on U(N), SU(N), O(N), SO(N) and Sp(N), with their tangents
## and cotangents, for N = 1, 2, 3, 4 and 8 in double and single precision,
## in Packed and Dense loops: membership, against numpy where the projection
## is unique, idempotence, against differences, by the adjointness of
## tangent and cotangent, and the closed forms for SO(2), SO(3), Sp(2) and
## Sp(4) against the general paths, also where rounding decides the
## branch: SO(3) of matrices of rank 2 and Sp(N) of matrices whose
## quaternionic part nearly cancels. Other representations: those whose
## matrices fill a group of matrices of their size against that group's
## projection, and for each, and for some that do not, the rank of the
## generators, which decides whether lieGroupProjection compiles.

import qremix
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/inverses
import qremix/linalg/eigensystems
import qremix/linalg/algebrabases
import qremix/linalg/groupprojections
import qremix/linalg/generators
import qremix/linalg/representations
import decompositioncases
import decompositionchecks

import std/math

type
  ProjectionCheck[U, G] = object
    ## The projection on the group G of matrices of numbers like U: in it,
    ## against numpy, and on it again unchanged
  TangentCheck[U, G] = object
  CotangentCheck[U, G] = object
  SpecialOrthogonalPathsCheck = object
  SymplecticPathsCheck = object
  RankDeficientCheck = object
    ## SO(3) of real matrices of rank 2, whose determinant rounds to either
    ## sign
  CancellingCheck = object
    ## Sp(N) of matrices whose quaternionic part cancels nearly to zero
  RepresentationCheck[U, G, V, A] = object
    ## The projection on the group of a representation G, with its tangent
    ## and cotangent, against those on the group A of all matrices of its
    ## size that it fills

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

func symplecticDefect[E; N: static[int]](u: Matrix[E, N]): float64 {.
  untyped
.} =
  ## |uᵀ Ω u - Ω| for Ω = [[0, 1], [-1, 0]] in N/2 by N/2 blocks
  const n = N div 2
  var omega = default(Matrix[Complex[D], N])
  for i in 0..<n:
    omega[i, i + n] = makeComplex[D](1, 0)
    omega[i + n, i] = makeComplex[D](-1, 0)
  var transposed = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N: transposed[i, j] = widened(u[j, i])
  matrixSize(product(product(transposed, omega), u) - omega)

func determinantDefect[E; N: static[int]](u: Matrix[E, N]): float64 {.
  untyped
.} =
  sqrt(norm2(determinant(widen(u)) - makeComplex[D](1, 0)).toDouble)

func groupDefect[E; N: static[int]; G](
  u: Matrix[E, N];
  group: typedesc[G]
): float64 {.untyped.} =
  ## How far u is from the group G of fundamental matrices of size N
  const kind = groupKind(G)
  result = unitarityError(u)
  when kind == SpecialUnitaryGroup or kind == SpecialOrthogonalGroup:
    result += determinantDefect(u)
  when kind == SymplecticGroup: result += symplecticDefect(u)
  when kind == OrthogonalGroup or kind == SpecialOrthogonalGroup:
    for i in 0..<N:
      for j in 0..<N: result += abs(widened(u[i, j]).im)

func conditionOfPart[E; N: static[int]; G](
  x: Matrix[E, N];
  group: typedesc[G]
): float64 {.untyped.} =
  ## How much the projection on G magnifies a relative change of x: the
  ## largest singular value of x over the smallest denominator of the
  ## projection's derivative, which is the smallest singular value of the
  ## part of x that it reads (the real part for orthogonal groups, the
  ## quaternionic part for Sp(N)), or for SO(N) where that part has det < 0
  ## the gap between its two smallest, across which the last column flips
  const kind = groupKind(G)
  let
    w = widen(x)
    largest = singularValues(w)[0].toDouble
  var s = default(Vector[Real[D], N])
  when kind == OrthogonalGroup or kind == SpecialOrthogonalGroup:
    s = singularValues(numbersLike(w, Real[D]))
  elif kind == SymplecticGroup:
    s = singularValues(quaternionicPart(w))
  else: s = singularValues(w)
  var smallest = s[N - 1].toDouble
  when kind == SpecialOrthogonalGroup and N > 1:
    if determinant(numbersLike(w, Real[D])).toDouble < 0.0:
      smallest = s[N - 2].toDouble - s[N - 1].toDouble
  if largest == 0.0 or not (smallest > 1e-300*largest): 1e300
  else: largest/smallest

template referenceRows(G, n: untyped): untyped {.untyped.} =
  ## The table of numpy's projections on the group G, where there is one
  (when groupKind(G) == UnitaryGroup: casesPolar(Size[n])
   elif groupKind(G) == SpecialUnitaryGroup: casesSpecialUnitary(Size[n])
   elif groupKind(G) == SpecialOrthogonalGroup:
     casesSpecialOrthogonal(Size[n])
   else: casesSymplectic(Size[n]))

template uniqueFlag(G: untyped): int {.untyped.} =
  ## The flags of the cases where the projection on G is unique: for SU(N)
  ## also with the phase of the polar factor's determinant away from π
  (when groupKind(G) == SpecialOrthogonalGroup or
        groupKind(G) == OrthogonalGroup: 4
   elif groupKind(G) == SymplecticGroup: 8
   elif groupKind(G) == SpecialUnitaryGroup: 2 or 64
   else: 2)

# The projection, which is in the group; against numpy where it is unique,
# relative to the condition of the part it reads; and unchanged when
# projected again, as a matrix of the group

func apply[T; N: static[int]; U, G](
  f: typedesc[ProjectionCheck[U, G]];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    u = lieGroupProjection(x, TaggedMatrix[U, N, G])
    v = lieGroupProjection(u)
  when typeof(v) isnot typeof(u): {.error: "reprojection changed the type".}
  let
    a = numbersLike(u, laneType(T))
    b = numbersLike(v, laneType(T))
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = a[i, j]
      result[N*N + N*i + j] = b[i, j] - a[i, j]

func errorOf[E; N, K: static[int]; U, G](
  f: typedesc[ProjectionCheck[U, G]];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  var u = default(Matrix[E, N])
  var again = 0.0
  for i in 0..<N:
    for j in 0..<N:
      u[i, j] = y[N*i + j]
      again += norm2(widened(y[N*N + N*i + j])).toDouble
  result = groupDefect(u, G) + sqrt(again)
  when representationKind(G) == FundamentalRepresentation and
       groupKind(G) != OrthogonalGroup:
    if usable(E, N, site, uniqueFlag(G)):
      let
        r = row(referenceRows(G, N), site)
        k = conditionOfPart(x, G)
      when groupKind(G) == SpecialOrthogonalGroup:
        result = max(result, realDistance(u, r)/k)
      else: result = max(result, distance(u, r)/k)

# The tangent along dm, of the size of m, against fourth-order differences
# of the projection in double precision, where it is unique and the part it
# reads has condition up to 30, relative to |dm| κ/|m|

func apply[T; N: static[int]; U, G](
  f: typedesc[TangentCheck[U, G]];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  numbersLike(lieGroupProjectionTangent(
    x, maxAbs(x)*direction(Matrix[T, N], 0, 3), TaggedMatrix[U, N, G]),
    laneType(T))

template projected(z, M: untyped): untyped {.untyped.} =
  general(widen(lieGroupProjection(z, M)))

func errorOf[E; N: static[int]; U, G](
  f: typedesc[TangentCheck[U, G]];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  type M = TaggedMatrix[U, N, G]
  if not usable(E, N, site, uniqueFlag(G)): return 0.0
  let k = conditionOfPart(x, G)
  if k > 30.0: return 0.0
  let
    a = widen(x)/maxAbs(widen(x))
    dm = direction(Matrix[Complex[D], N], 0, 3)
    h = 1e-4
    fd = (8.0*(projected(a + h*dm, M) - projected(a - h*dm, M)) -
          (projected(a + (2.0*h)*dm, M) - projected(a - (2.0*h)*dm, M)))*
         (1.0/(12.0*h))
  var e = 0.0
  for i in 0..<N:
    for j in 0..<N: e += norm2(widened(y[i, j]) - widened(fd[i, j])).toDouble
  sqrt(e)/(matrixSize(dm)*k)

# The cotangent for g, with the numbers of the group, against the tangent,
# both computed by the code under test: Re tr(g† t(dm)) = Re tr(c† dm),
# relative to its size |g| |dm| κ/|m| and to κ, the condition of the
# derivative. They are computed together, since a tangent computed apart,
# with other rounding, differs by κ² ε where m is ill conditioned.

func apply[T; N: static[int]; U, G](
  f: typedesc[CotangentCheck[U, G]];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    c = lieGroupProjectionCotangent(
      x, numbersLike(direction(Matrix[T, N], 0, 4), U), TaggedMatrix[U, N, G])
    t = numbersLike(lieGroupProjectionTangent(
      x, maxAbs(x)*direction(Matrix[T, N], 0, 3), TaggedMatrix[U, N, G]),
      laneType(T))
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = c[i, j]
      result[N*N + N*i + j] = t[i, j]

func errorOf[E; N, K: static[int]; U, G](
  f: typedesc[CotangentCheck[U, G]];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usable(E, N, site, uniqueFlag(G)): return 0.0
  let
    a = widen(x)
    dm = maxAbs(a)*direction(Matrix[Complex[D], N], 0, 3)
    g = widen(numbersLike(direction(Matrix[E, N], 0, 4), U))
  var c, t = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      c[i, j] = widened(y[N*i + j])
      t[i, j] = widened(y[N*N + N*i + j])
  let k = conditionOfPart(x, G)
  abs(pairing(g, t) - pairing(c, dm))*max(largest(N, site), 1e-300)/
    (matrixSize(g)*matrixSize(dm)*k*k)

# SO(2) and SO(3): the closed forms against the singular value
# decomposition, on the real part divided by its largest number

func apply[T; N: static[int]](
  f: typedesc[SpecialOrthogonalPathsCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    r = numbersLike(general(widen(x)), laneType(Real[D]))
    a = r*inv(scaleOf(r))
    closed = specialOrthogonalOf(a)
    svd = specialOrthogonalGeneral(a)
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = convertPrecision(T, element(typeof(x[0, 0]),
        convertPrecision(typeof(realComponent(x[0, 0])), closed[i, j])))
      result[N*N + N*i + j] = convertPrecision(T, element(typeof(x[0, 0]),
        convertPrecision(typeof(realComponent(x[0, 0])), svd[i, j])))

func errorOf[E; N, K: static[int]](
  f: typedesc[SpecialOrthogonalPathsCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usable(E, N, site, 4): return 0.0
  var e = 0.0
  for i in 0..<N*N: e += norm2(widened(y[i]) - widened(y[N*N + i])).toDouble
  sqrt(e)/conditionOfPart(x, SpecialOrthogonal[Fundamental])

# Sp(2) and Sp(4): the closed forms against the general path, on the
# quaternionic part divided by its largest number

func apply[T; N: static[int]](
  f: typedesc[SymplecticPathsCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  let
    w = general(widen(x))
    a = w*inv(scaleOf(w))
    closed = convertPrecision(Matrix[T, N], symplecticOf(a))
    path = convertPrecision(Matrix[T, N],
                            symplecticGeneral(quaternionicPart(a)))
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = closed[i, j]
      result[N*N + N*i + j] = path[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[SymplecticPathsCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if not usable(E, N, site, 8): return 0.0
  var e = 0.0
  for i in 0..<N*N: e += norm2(widened(y[i]) - widened(y[N*N + i])).toDouble
  sqrt(e)/conditionOfPart(x, Symplectic[Fundamental])

# SO(3) of real matrices of rank 2: the third column a combination of the
# others, so that det rounds to either sign. The projection is still the
# unique rotation of the singular value decomposition, since the two larger
# singular values are positive.

func apply[T; N: static[int]](
  f: typedesc[RankDeficientCheck];
  x: Matrix[T, N]
): Vector[T, 2*N*N] {.untyped, acceleratorInline.} =
  var r = numbersLike(general(widen(x)), laneType(Real[D]))
  for i in 0..<N: r.data[i][N - 1] = 0.75*r.data[i][0] - 0.5*r.data[i][1]
  let
    closed = specialOrthogonalOf(r)
    svd = specialOrthogonalGeneral(r*inv(scaleOf(r)))
  result = default(Vector[T, 2*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = convertPrecision(T, element(typeof(x[0, 0]),
        convertPrecision(typeof(realComponent(x[0, 0])), closed[i, j])))
      result[N*N + N*i + j] = convertPrecision(T, element(typeof(x[0, 0]),
        convertPrecision(typeof(realComponent(x[0, 0])), svd[i, j])))

func errorOf[E; N, K: static[int]](
  f: typedesc[RankDeficientCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  var
    u = default(Matrix[E, N])
    e = 0.0
  for i in 0..<N:
    for j in 0..<N:
      u[i, j] = y[N*i + j]
      e += norm2(widened(y[N*i + j]) - widened(y[N*N + N*i + j])).toDouble
  groupDefect(u, SpecialOrthogonal[Fundamental]) + sqrt(e)

# Sp(N) of matrices whose quaternionic part is 10⁻¹³ of the rest: that part
# is mostly rounding, but its projection is still symplectic

func apply[T; N: static[int]](
  f: typedesc[CancellingCheck];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  let
    w = general(widen(x))
    y = general(widen(direction(Matrix[T, N], 0, 5)))
    m = (w - quaternionicPart(w)) + 1e-13*y
  general(numbersLike(lieGroupProjection(m, SymplecticMatrix[D, N]),
                      laneType(T)))

func errorOf[E; N: static[int]](
  f: typedesc[CancellingCheck];
  site: int;
  x: Matrix[E, N];
  y: Matrix[E, N]
): float64 {.untyped.} =
  groupDefect(y, Symplectic[Fundamental])

# A representation that has a projection: in the group A and unchanged when
# projected again, and the same projection, tangent and cotangent as A's,
# relative to their sizes, where those are unique

func apply[T; N: static[int]; U, G, V, A](
  f: typedesc[RepresentationCheck[U, G, V, A]];
  x: Matrix[T, N]
): Vector[T, 7*N*N] {.untyped, acceleratorInline.} =
  type
    R = TaggedMatrix[U, N, G]
    M = TaggedMatrix[V, N, A]
  let
    p = numbersLike(lieGroupProjection(x, R), laneType(T))
    q = numbersLike(lieGroupProjection(x, M), laneType(T))
    again = numbersLike(lieGroupProjection(lieGroupProjection(x, R)),
                        laneType(T))
    dm = maxAbs(x)*direction(Matrix[T, N], 0, 3)
    g = direction(Matrix[T, N], 0, 4)
    s = numbersLike(lieGroupProjectionTangent(x, dm, R), laneType(T))
    t = numbersLike(lieGroupProjectionTangent(x, dm, M), laneType(T))
    c = lieGroupProjectionCotangent(x, numbersLike(g, U), R)
    d = lieGroupProjectionCotangent(x, numbersLike(g, V), M)
  result = default(Vector[T, 7*N*N])
  for i in 0..<N:
    for j in 0..<N:
      let k = N*i + j
      result[k] = p[i, j]
      result[N*N + k] = q[i, j] - p[i, j]
      result[2*N*N + k] = again[i, j] - p[i, j]
      result[3*N*N + k] = s[i, j] - t[i, j]
      result[4*N*N + k] = t[i, j]
      result[5*N*N + k] = c[i, j] - d[i, j]
      result[6*N*N + k] = d[i, j]

func errorOf[E; N, K: static[int]; U, G, V, A](
  f: typedesc[RepresentationCheck[U, G, V, A]];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  if skipped(E, N, site): return 0.0
  var u = default(Matrix[E, N])
  var e = 0.0
  for i in 0..<N:
    for j in 0..<N:
      let k = N*i + j
      u[i, j] = y[k]
      e += norm2(widened(y[N*N + k])).toDouble +
        norm2(widened(y[2*N*N + k])).toDouble
  result = groupDefect(u, A) + sqrt(e)
  if usable(E, N, site, uniqueFlag(A)):
    var ds, ts, dc, cs = 0.0
    for k in 0..<N*N:
      ds += norm2(widened(y[3*N*N + k])).toDouble
      ts += norm2(widened(y[4*N*N + k])).toDouble
      dc += norm2(widened(y[5*N*N + k])).toDouble
      cs += norm2(widened(y[6*N*N + k])).toDouble
    result = max(result, sqrt(ds)/max(sqrt(ts), 1e-300) +
                         sqrt(dc)/max(sqrt(cs), 1e-300))

proc checkRepresentation[E; N: static[int]; U; G; V; A](
  l: Lattice[RemixLanes];
  input: typedesc[Matrix[E, N]];
  target: typedesc[TaggedMatrix[U, N, G]];
  ambient: typedesc[TaggedMatrix[V, N, A]];
  name: string
) {.untyped.} =
  # Both take the same closed forms, accepted to 10⁻¹² (see checkGroup)
  let
    eps = roundoff(E)
    x = fillCases(l, Matrix[E, N], GeneralCases)
  print name
  report("lieGroupProjection, tangent and cotangent",
         checkSites(l, x, RepresentationCheck[U, G, V, A],
                    Vector[E, 7*N*N]),
         max(16.0*float64(N)*eps, 3e-12))

# Which representations fill the group of all matrices of their size: the
# rank of their generators against the dimension of that group's algebra,
# with each generator in that algebra, and for O(n) the determinant of the
# matrix of a reflection, -1 where the image is O(K). Where the rank is
# smaller, lieGroupProjection must not compile, which hasLieGroupProjection
# tells (a call there stops the compiler, which compiles() does not catch).

proc checkImage[U; K: static[int]; G; V; A](
  target: typedesc[TaggedMatrix[U, K, G]];
  ambient: typedesc[TaggedMatrix[V, K, A]];
  name: string;
  fills: bool
) {.untyped.} =
  const
    d = algebraDimension(TaggedMatrix[U, K, G])
    full = algebraDimension(TaggedMatrix[V, K, A])
    special = groupKind(A) == SpecialUnitaryGroup or
      groupKind(A) == SpecialOrthogonalGroup
    real = groupKind(A) == SpecialOrthogonalGroup or
      groupKind(A) == OrthogonalGroup
  let ts = generators(TaggedMatrix[U, K, G])
  var
    gram = default(Matrix[Complex[D], d])
    defect = 0.0
  for a in 0..<d:
    var trace = default(Complex[D])
    for i in 0..<K:
      trace = trace + widened(ts[a][i, i])
      for j in 0..<K:
        let z = widened(ts[a][i, j]) + conj(widened(ts[a][j, i]))
        defect += abs(z.re) + abs(z.im)
        when real: defect += abs(widened(ts[a][i, j]).im)
    when special: defect += abs(trace.re) + abs(trace.im)
    for b in 0..<d:
      var s = 0.0
      for i in 0..<K:
        for j in 0..<K:
          let
            p = widened(ts[a][i, j])
            q = widened(ts[b][i, j])
          s += p.re*q.re + p.im*q.im
      gram[a, b] = entry(Complex[D], 2.0*s, 0.0)
  let e = eigenvalues(gram)
  var top = 0.0
  for a in 0..<d: top = max(top, e[a].toDouble)
  var rank = 0
  for a in 0..<d:
    if e[a].toDouble > 1e-10*top: rank += 1
  const projects = hasLieGroupProjection(TaggedMatrix[U, K, G])
  if fills:
    expect(rank == full and defect < 1e-12 and projects,
           name & ": fills its group and projects (rank " & $rank & " of " &
             $full & ")")
  else:
    expect(rank < full and not projects,
           name & ": a smaller group, not projected (rank " & $rank &
             " of " & $full & ")")
  when groupKind(G) == OrthogonalGroup:
    const n = fundamentalSize(TaggedMatrix[U, K, G])
    var p = default(Matrix[Real[D], n])
    for i in 0..<n: p[i, i] = entry(Real[D], 1.0, 0.0)
    p[n - 1, n - 1] = entry(Real[D], -1.0, 0.0)
    let
      r = representation(trusted(OrthogonalMatrix[D, n], p),
                         TaggedMatrix[Real[D], K, G])
      sign = determinant(general(r)).toDouble
    expect(abs(sign - (if groupKind(A) == OrthogonalGroup: -1.0 else: 1.0)) <
             1e-12, name & ": the determinant of a reflection's matrix")
  print name, ": rank ", rank, " of ", full

proc checkGroup[E; N: static[int]; U; K: static[int]; G](
  l: Lattice[RemixLanes];
  input: typedesc[Matrix[E, N]];
  target: typedesc[TaggedMatrix[U, K, G]];
  name: string;
  derivatives = true
) {.untyped.} =
  # Up to N = 3, and for Sp(4), closed forms are taken where they meet the
  # group's structure to 10⁻¹², as Grid-HISQ's isPolar: their defect, their
  # change when projected again and their distance from numpy add up
  const closed = N <= 3 or (groupKind(G) == SymplecticGroup and N == 4)
  let
    eps = roundoff(E)
    x = fillCases(l, Matrix[E, N], GeneralCases)
    n = float64(N)
    accepted = if closed: 3e-12 else: 0.0
  print name
  report("lieGroupProjection",
         checkSites(l, x, ProjectionCheck[U, G], Vector[E, 2*N*N]),
         max(16.0*n*eps, accepted))
  if derivatives:
    report("lieGroupProjectionTangent",
           checkSites(l, x, TangentCheck[U, G], Matrix[E, N]),
           64.0*n*eps + 1e-8)
    report("lieGroupProjectionCotangent",
           checkSites(l, x, CotangentCheck[U, G], Vector[E, 2*N*N]),
           64.0*n*eps)

proc checkPaths[E; N: static[int]](l: Lattice[RemixLanes]; name: string) {.
  untyped
.} =
  let
    eps = roundoff(E)
    x = fillCases(l, Matrix[E, N], GeneralCases)
    n = float64(N)
  when N == 2 or N == 3:
    report(name & ": SO(N) closed against the SVD",
           checkSites(l, x, SpecialOrthogonalPathsCheck, Vector[E, 2*N*N]),
           16.0*n*eps)
  when N == 2 or N == 4:
    report(name & ": Sp(N) closed against the general path",
           checkSites(l, x, SymplecticPathsCheck, Vector[E, 2*N*N]),
           16.0*n*eps)
  # Random matrices, a different one at each site
  var z = l.newField(Matrix[E, N])
  within Host:
    var v = z.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      v[n] = direction(Matrix[E, N], l.globalLinear(n, UnsetParity), 9)
  when N == 3:
    report(name & ": SO(N) of rank 2 against the SVD",
           checkSites(l, z, RankDeficientCheck, Vector[E, 2*N*N]),
           max(16.0*n*eps, 3e-12))
  when N == 2 or N == 4:
    report(name & ": Sp(N) where the quaternionic part cancels",
           checkSites(l, z, CancellingCheck, Matrix[E, N]),
           max(16.0*n*eps, 3e-12))

proc checkImages() =
  print "representations"
  checkImage(UnitaryMatrixIn[D, 1, Adjoint], SpecialOrthogonalMatrix[D, 1],
             "U(1) adjoint", true)
  checkImage(SpecialUnitaryMatrixIn[D, 3, Adjoint],
             SpecialOrthogonalMatrix[D, 3], "SU(2) adjoint", true)
  checkImage(SymplecticMatrixIn[D, 3, Adjoint], SpecialOrthogonalMatrix[D, 3],
             "Sp(2) adjoint", true)
  checkImage(SpecialOrthogonalMatrixIn[D, 1, Adjoint],
             SpecialOrthogonalMatrix[D, 1], "SO(2) adjoint", true)
  checkImage(SpecialOrthogonalMatrixIn[D, 3, Adjoint],
             SpecialOrthogonalMatrix[D, 3], "SO(3) adjoint", true)
  checkImage(OrthogonalMatrixIn[D, 1, Adjoint], OrthogonalMatrix[D, 1],
             "O(2) adjoint", true)
  checkImage(OrthogonalMatrixIn[D, 3, Adjoint], SpecialOrthogonalMatrix[D, 3],
             "O(3) adjoint", true)
  checkImage(UnitaryMatrixIn[D, 1, TwoIndexAntisymmetric], UnitaryMatrix[D, 1],
             "U(2) two-index antisymmetric", true)
  checkImage(UnitaryMatrixIn[D, 3, TwoIndexAntisymmetric], UnitaryMatrix[D, 3],
             "U(3) two-index antisymmetric", true)
  checkImage(SpecialUnitaryMatrixIn[D, 1, TwoIndexAntisymmetric],
             SpecialUnitaryMatrix[D, 1], "SU(2) two-index antisymmetric",
             true)
  checkImage(SpecialUnitaryMatrixIn[D, 3, TwoIndexAntisymmetric],
             SpecialUnitaryMatrix[D, 3], "SU(3) two-index antisymmetric",
             true)
  checkImage(SpecialOrthogonalMatrixIn[D, 1, TwoIndexAntisymmetric],
             SpecialOrthogonalMatrix[D, 1], "SO(2) two-index antisymmetric",
             true)
  checkImage(SpecialOrthogonalMatrixIn[D, 3, TwoIndexAntisymmetric],
             SpecialOrthogonalMatrix[D, 3], "SO(3) two-index antisymmetric",
             true)
  checkImage(OrthogonalMatrixIn[D, 1, TwoIndexAntisymmetric],
             OrthogonalMatrix[D, 1], "O(2) two-index antisymmetric", true)
  checkImage(OrthogonalMatrixIn[D, 3, TwoIndexAntisymmetric],
             SpecialOrthogonalMatrix[D, 3], "O(3) two-index antisymmetric",
             true)
  checkImage(UnitaryMatrixIn[D, 1, TwoIndexSymmetric], UnitaryMatrix[D, 1],
             "U(1) two-index symmetric", true)
  checkImage(SpecialOrthogonalMatrixIn[D, 2, TwoIndexSymmetric],
             SpecialOrthogonalMatrix[D, 2], "SO(2) two-index symmetric", true)
  checkImage(OrthogonalMatrixIn[D, 2, TwoIndexSymmetric],
             OrthogonalMatrix[D, 2], "O(2) two-index symmetric", true)
  checkImage(SpecialUnitaryMatrixIn[D, 8, Adjoint],
             SpecialOrthogonalMatrix[D, 8], "SU(3) adjoint", false)
  checkImage(UnitaryMatrixIn[D, 4, Adjoint], SpecialOrthogonalMatrix[D, 4],
             "U(2) adjoint", false)
  checkImage(SpecialOrthogonalMatrixIn[D, 6, Adjoint],
             SpecialOrthogonalMatrix[D, 6], "SO(4) adjoint", false)
  checkImage(SymplecticMatrixIn[D, 10, Adjoint],
             SpecialOrthogonalMatrix[D, 10], "Sp(4) adjoint", false)
  checkImage(SpecialUnitaryMatrixIn[D, 3, TwoIndexSymmetric],
             SpecialUnitaryMatrix[D, 3], "SU(2) two-index symmetric", false)
  checkImage(SpecialUnitaryMatrixIn[D, 6, TwoIndexAntisymmetric],
             SpecialUnitaryMatrix[D, 6], "SU(4) two-index antisymmetric",
             false)
  checkImage(SpecialOrthogonalMatrixIn[D, 5, TwoIndexSymmetric],
             SpecialOrthogonalMatrix[D, 5], "SO(3) two-index symmetric",
             false)
  checkImage(SymplecticMatrixIn[D, 5, TwoIndexAntisymmetric],
             SpecialUnitaryMatrix[D, 5], "Sp(4) two-index antisymmetric",
             false)

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkGroup(l, Matrix[Complex[D], 1], UnitaryMatrix[D, 1], "U(1), D")
  checkGroup(l, Matrix[Complex[D], 2], UnitaryMatrix[D, 2], "U(2), D")
  checkGroup(l, Matrix[Complex[D], 3], UnitaryMatrix[D, 3], "U(3), D")
  checkGroup(l, Matrix[Complex[D], 8], UnitaryMatrix[D, 8], "U(8), D")
  checkGroup(l, Matrix[Complex[D], 1], SpecialUnitaryMatrix[D, 1], "SU(1), D")
  checkGroup(l, Matrix[Complex[D], 2], SpecialUnitaryMatrix[D, 2], "SU(2), D")
  checkGroup(l, Matrix[Complex[D], 3], SpecialUnitaryMatrix[D, 3], "SU(3), D")
  checkGroup(l, Matrix[Complex[D], 4], SpecialUnitaryMatrix[D, 4], "SU(4), D")
  checkGroup(l, Matrix[Complex[D], 8], SpecialUnitaryMatrix[D, 8], "SU(8), D")
  checkGroup(l, Matrix[Complex[D], 2], OrthogonalMatrix[D, 2], "O(2), D")
  checkGroup(l, Matrix[Complex[D], 3], OrthogonalMatrix[D, 3], "O(3), D")
  checkGroup(l, Matrix[Complex[D], 1], SpecialOrthogonalMatrix[D, 1],
             "SO(1), D")
  checkGroup(l, Matrix[Complex[D], 2], SpecialOrthogonalMatrix[D, 2],
             "SO(2), D")
  checkGroup(l, Matrix[Complex[D], 3], SpecialOrthogonalMatrix[D, 3],
             "SO(3), D")
  checkGroup(l, Matrix[Complex[D], 4], SpecialOrthogonalMatrix[D, 4],
             "SO(4), D")
  checkGroup(l, Matrix[Complex[D], 8], SpecialOrthogonalMatrix[D, 8],
             "SO(8), D")
  checkGroup(l, Matrix[Complex[D], 2], SymplecticMatrix[D, 2], "Sp(2), D")
  checkGroup(l, Matrix[Complex[D], 4], SymplecticMatrix[D, 4], "Sp(4), D")
  checkGroup(l, Matrix[Complex[D], 8], SymplecticMatrix[D, 8], "Sp(8), D")
  checkGroup(l, Matrix[Complex[S], 3], SpecialUnitaryMatrix[S, 3], "SU(3), S")
  checkGroup(l, Matrix[Complex[S], 3], SpecialOrthogonalMatrix[S, 3],
             "SO(3), S")
  checkGroup(l, Matrix[Complex[S], 4], SymplecticMatrix[S, 4], "Sp(4), S")
  checkRepresentation(l, Matrix[Complex[D], 3],
                      SpecialUnitaryMatrixIn[D, 3, Adjoint],
                      SpecialOrthogonalMatrix[D, 3], "SU(2) adjoint, D")
  checkRepresentation(l, Matrix[Complex[D], 3],
                      OrthogonalMatrixIn[D, 3, Adjoint],
                      SpecialOrthogonalMatrix[D, 3], "O(3) adjoint, D")
  checkRepresentation(l, Matrix[Complex[D], 3],
                      SpecialUnitaryMatrixIn[D, 3, TwoIndexAntisymmetric],
                      SpecialUnitaryMatrix[D, 3],
                      "SU(3) two-index antisymmetric, D")
  checkRepresentation(l, Matrix[Complex[D], 1],
                      UnitaryMatrixIn[D, 1, TwoIndexAntisymmetric],
                      UnitaryMatrix[D, 1], "U(2) two-index antisymmetric, D")
  checkRepresentation(l, Matrix[Complex[D], 2],
                      OrthogonalMatrixIn[D, 2, TwoIndexSymmetric],
                      OrthogonalMatrix[D, 2], "O(2) two-index symmetric, D")
  checkImages()
  checkPaths[Complex[D], 2](l, "D, N = 2")
  checkPaths[Complex[D], 3](l, "D, N = 3")
  checkPaths[Complex[D], 4](l, "D, N = 4")
  checkPaths[Complex[S], 3](l, "S, N = 3")
  print "flops: SU(3) ", lieGroupProjectionFlops(SpecialUnitaryMatrix[D, 3]),
        ", its cotangent ",
        lieGroupProjectionCotangentFlops(SpecialUnitaryMatrix[D, 3]),
        ", Sp(4) ", lieGroupProjectionFlops(SymplecticMatrix[D, 4])
  require(failures() == 0, "tgroupprojections: some checks failed")
  print "tgroupprojections: every check passed"

remix.init()
run()
remix.finalize()
