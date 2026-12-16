#[
file: src/qremix/linalg/groupprojections.nim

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

## Projections of site matrices onto Lie groups, with their tangents and
## cotangents: lieGroupProjection(m, M) is the element of the group of the
## matrix type M nearest to m in the Frobenius norm, with the numbers of m in
## the kind of M (real for orthogonal groups), and lieGroupProjection(u)
## puts a matrix of a group back on its group after rounding has moved it.
##
##   let u = lieGroupProjection(m, SpecialUnitaryMatrix[D, 3])
##   let o = lieGroupProjection(r, SpecialOrthogonalMatrix[D, 3])
##   let v = lieGroupProjection(u)           # reunitarize, same type
##   let f = lieGroupProjectionCotangent(m, g, SpecialUnitaryMatrix[D, 3])
##
## - U(n) and O(n): the unitary factor of the polar decomposition (polar).
## - SU(n): that factor times e^(-iθ/n), θ = arg det, as Grid
##   (https://github.com/paboyle/Grid) and QEX project onto SU(n); not the
##   nearest element where det is far from one.
## - SO(n): the nearest rotation u diag(1, ..., 1, det(u vᵀ)) vᵀ from the
##   singular value decomposition (Kabsch, Acta Cryst. A 32 (1976) 922 and
##   A 34 (1978) 827; Umeyama, IEEE TPAMI 13 (1991) 376), in closed form for
##   n = 2 and by
##   the polar decomposition for n = 3 where its unitary factor is a
##   rotation.
## - Sp(2n): the unitary factor of the quaternionic part q = (m + Ω m̄ Ωᵀ)/2,
##   which is the nearest symplectic matrix: q is the orthogonal projection
##   of m onto the real subspace of quaternionic matrices, which holds
##   Sp(2n), so that |m - u|² = |m - q|² + |q - u|² for every u there; and
##   the unitary factor of q, the unitary matrix nearest to q (Higham,
##   "Functions of Matrices" (2008), theorem 8.4), is quaternionic too, so in
##   Sp(2n). Grid instead orthogonalizes the columns. Closed forms for n = 1
##   and for n = 2, where (m†m) has two eigenvalues, each twice.
##
## Per site against the general paths, on a CPU and on a GPU: SO(2) about
## 21 and 10 times faster than the singular value decomposition, Sp(2) 5.8
## and 4.3 times and Sp(4) 5.6 and 4.2 times faster than the polar factor of
## the quaternionic part, SO(3) as specialOrthogonalOf says.
##
## The closed forms take functions of the small Hermitian matrices from
## their minimal polynomials (Higham, "Functions of Matrices", section 1.2),
## and solve their Sylvester equations h x + x h = c by the polynomial
## solution of Jameson (SIAM J. Appl. Math. 16 (1968) 1020). The tangent of
## a unitary factor w of x = w h is w L_h⁻¹(w†dx - dx†w), L_h y = h y + y h
## (Mathias, SIAM J. Matrix Anal. Appl. 14 (1993) 588), and the tangents of
## the projections onto SO(n) and Sp(2n) are that of their unitary factor.
##
## Other representations have a projection only where their matrices fill
## a whole group of matrices of their size K, whose projection above is
## then exact: a homomorphism ρ of a compact group whose differential maps
## the algebra onto that group's algebra maps the identity component onto
## the group's; the tests check the rank of ρ on the generators and, for
## O(n), the determinant of ρ of a reflection. These are:
##
## - adjoint (real matrices): SU(2) and Sp(2) onto SO(3), the double cover
##   SO(3) and O(3) onto SO(3), since Ad(r) is det(r) r in a fixed basis;
##   O(2) onto O(1) = {±1}; U(1) and SO(2) onto SO(1) = {1};
## - two-index antisymmetric: U(3) and SU(3) onto U(3) and SU(3), as the
##   complex conjugate times a power of the determinant; U(2) and SU(2)
##   onto U(1) and SU(1), the determinant; O(n) and SO(n) for n = 2 and 3,
##   where it is their adjoint;
## - two-index symmetric: SO(2) and O(2) onto SO(2) and O(2), the rotation
##   by twice the angle; U(1) and SU(1) onto U(1) and SU(1).
##
## In every other representation, such as the adjoint of SU(3), an 8
## dimensional group in the 28 dimensional SO(8), the nearest matrix of the
## size is not a represented one, and lieGroupProjection does not compile:
## project the fundamental matrix and map it with `representation(u,
## target)` of representations.nim. `hasLieGroupProjection(M)`, a constant,
## tells generic code which types have a projection; it exists because the
## compile error, raised inside an instantiation, cannot be caught by
## `compiles()`. The design follows Grid's gauge groups; see ATTRIBUTION.md.
## Everything is computed in double precision.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/inverses
import qremix/linalg/eigensystems
import qremix/linalg/hermitian
import qremix/linalg/polar
import qremix/linalg/algebrabases

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const structureTolerance = 1e-12

{.push noinit.}

# The numbers of a target type, at the precision and lanes of a source

func converted[P, Q: static[int]](
  x: Real[P];
  t: typedesc[Real[Q]]
): Real[P] {.acceleratorInline.} =
  x

func converted[P, Q: static[int]](
  x: Complex[P];
  t: typedesc[Real[Q]]
): Real[P] {.untyped, acceleratorInline.} =
  realComponent(x)

func converted[P, L, Q: static[int]](
  x: Word[Real[P], L];
  t: typedesc[Real[Q]]
): Word[Real[P], L] {.acceleratorInline.} =
  x

func converted[P, L, Q: static[int]](
  x: PackedComplex[P, L];
  t: typedesc[Real[Q]]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  realComponent(x)

func converted[P, Q: static[int]](
  x: Real[P];
  t: typedesc[Complex[Q]]
): Complex[P] {.untyped, acceleratorInline.} =
  complexified(x)

func converted[P, Q: static[int]](
  x: Complex[P];
  t: typedesc[Complex[Q]]
): Complex[P] {.acceleratorInline.} =
  x

func converted[P, L, Q: static[int]](
  x: Word[Real[P], L];
  t: typedesc[Complex[Q]]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  complexified(x)

func converted[P, L, Q: static[int]](
  x: PackedComplex[P, L];
  t: typedesc[Complex[Q]]
): PackedComplex[P, L] {.acceleratorInline.} =
  x

template numbersLike*[T; N: static[int]; G; U](
  m: TaggedMatrix[T, N, G];
  target: typedesc[U]
): untyped {.untyped.} =
  ## m as a General matrix of numbers of the kind of U, real or complex, at
  ## the precision and lanes of m: real parts, or complex numbers of zero
  ## imaginary part
  block:
    let x = m
    var r = default(Matrix[typeof(converted(x.data[0][0], laneType(U))), N])

    for i in 0..<N:
      for j in 0..<N: r.data[i][j] = converted(x.data[i][j], laneType(U))
    r

func quaternionicPart*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## (m + Ω m̄ Ωᵀ)/2, with Ω = [[0, 1], [-1, 0]] in N/2 by N/2 blocks: the
  ## part of m that commutes with the quaternionic structure of Sp(N), and
  ## the orthogonal projection on it under Re tr(a† b)
  const n = N div 2

  when N mod 2 != 0: {.error: "symplectic matrices have even size".}
  # The upper rows are computed and the lower ones mirrored from them, so
  # that the result has the structure exactly: computed apart, a compiler
  # that fuses multiplications into the additions rounds the two halves
  # differently, which leaves a part that cancels nearly to zero far from
  # quaternionic
  for i in 0..<n:
    for j in 0..<N:
      let
        y = conj(m.data[i + n][(j + n) mod N])
        same = j < n
        s = 0.5*(m.data[i][j] + (if same: y else: -y))
        z = conj(s)

      result.data[i][j] = s
      result.data[i + n][(j + n) mod N] = if same: z else: -z

# Special unitary: removing the phase of the determinant

func phaseFactor[T; N: static[int]](
  w: Matrix[T, N]
): T {.untyped, acceleratorInline.} =
  # e^(-iθ/N) with θ = arg det w
  let
    d = determinantOf(w)
    theta = atan2(imagPart(d), realComponent(d))*(1.0/float64(N))

  element(T, cos(theta), -sin(theta))

func specialUnitaryOf[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped
, acceleratorInline.} =
  let w = polarUnitaryOf(x)

  w*phaseFactor(w)

func specialUnitaryTangentOf[T; N: static[int]](
  x, dx: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  # c (dw - tr(w† dw)/N w), with c the phase factor
  let
    w = polarUnitaryOf(x)
    dw = polarDerivativeOf(x, dx, 0.0, WithVectors)
    k = dot(w, dw)*(1.0/float64(N))

  phaseFactor(w)*(dw - k*w)

func specialUnitaryCotangentOf[T; N: static[int]](
  x, g: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  # The cotangent of w is c̄ g - conj(c tr(g† w))/N w
  let
    w = polarUnitaryOf(x)
    c = phaseFactor(w)
    beta = c*dot(g, w)

  polarDerivativeOf(x, conj(c)*g - (conj(beta)*(1.0/float64(N)))*w, 0.0,
                    WithoutVectors)

# Special orthogonal

func specialOrthogonalGeneral*[T; N: static[int]](
  a: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The rotation nearest to a real a, u diag(1, ..., 1, det(u vᵀ)) vᵀ from
  ## the singular value decomposition a = u s vᵀ, flipping the column of the
  ## smallest singular value (Kabsch, Acta Cryst. A 34 (1978) 827; Umeyama,
  ## IEEE TPAMI 13 (1991) 376), for every N: the general path of the
  ## projection on SO(N)
  var
    u, v = a
    s = default(Vector[typeof(realComponent(a.data[0][0])), N])

  oneSidedJacobi(a, u, s, v, WithVectors)

  let flip = sign(realComponent(determinantOf(productAdjointOf(u, v))))

  for i in 0..<N: u.data[i][N - 1] = flip*u.data[i][N - 1]
  productAdjointOf(u, v)

func rotationOfTwo[T](
  x: Matrix[T, 2]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  # The rotation by θ = atan2(x10 - x01, x00 + x11)
  let
    c = x.data[0][0] + x.data[1][1]
    s = x.data[1][0] - x.data[0][1]
    r = sqrt(c*c + s*s)
    positive = r > 0.0
    cosine = remixChoose(positive, c*inv(r), constant(T, 1.0))
    sine = remixChoose(positive, s*inv(r), default(T))

  result.data[0][0] = cosine
  result.data[0][1] = -sine
  result.data[1][0] = sine
  result.data[1][1] = cosine

func specialOrthogonalOf*[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped
, acceleratorInline.} =
  ## The projection of a real x on SO(N) in its working precision, with
  ## the closed form for N = 2 and the polar factor where it is a rotation
  ## for N = 3, and specialOrthogonalGeneral elsewhere. For N = 3 near
  ## rotations, as in reprojection, this is about 4 times faster per site
  ## than the singular value decomposition on a CPU and 3.7 times on a GPU;
  ## where the polar factor is a reflection at many sites, as for random
  ## matrices, the sites that fall back make it 0.75 times as fast on a CPU
  ## and about half as fast on a GPU.
  when N == 1: result = identity(Matrix[T, N])
  elif N == 2: result = rotationOfTwo(x)
  elif N == 3:
    let a = x*inv(scaleOf(x))

    result = polarUnitaryOf(a)

    # The polar factor is the rotation where it is one, det = 1 rather than
    # -1. The sign of det a decides that only away from singular a: at a
    # singular a, det a rounds to either sign.
    let ok = realComponent(determinantOf(result)) > 0.0

    fallBack(ok, result, specialOrthogonalGeneral, a)
  else: result = specialOrthogonalGeneral(x*inv(scaleOf(x)))

func rotationTangentOfTwo[T](
  x, dx: Matrix[T, 2]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  # dθ z J with dθ = (c ds - s dc)/(c² + s²)
  let
    c = x.data[0][0] + x.data[1][1]
    s = x.data[1][0] - x.data[0][1]
    dc = dx.data[0][0] + dx.data[1][1]
    ds = dx.data[1][0] - dx.data[0][1]
    angle = (c*ds - s*dc)*inv(c*c + s*s)
    z = rotationOfTwo(x)

  result.data[0][0] = -angle*z.data[1][0]
  result.data[0][1] = -angle*z.data[0][0]
  result.data[1][0] = angle*z.data[0][0]
  result.data[1][1] = -angle*z.data[1][0]

func rotationCotangentOfTwo[T](
  x, g: Matrix[T, 2]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  let
    c = x.data[0][0] + x.data[1][1]
    s = x.data[1][0] - x.data[0][1]
    z = rotationOfTwo(x)
    cosine = z.data[0][0]
    sine = z.data[1][0]
    gAngle = (g.data[1][0] - g.data[0][1])*cosine -
             (g.data[0][0] + g.data[1][1])*sine
    k = gAngle*inv(c*c + s*s)

  result.data[0][0] = -k*s
  result.data[1][1] = -k*s
  result.data[1][0] = k*c
  result.data[0][1] = -k*c

func specialOrthogonalTangentOf[T; N: static[int]](
  x, dx: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  # z L_h⁻¹(c - cᵀ) with c = zᵀ dx and h = zᵀ x symmetric, indefinite
  # where det x < 0
  when N == 1: result = default(Matrix[T, N])
  elif N == 2: result = rotationTangentOfTwo(x, dx)
  else:
    let
      z = specialOrthogonalOf(x)
      h = hermitianPart(adjointProductOf(z, x))
      c = adjointProductOf(z, dx)

    result = productOf(z, sylvesterOf(h, c - adj(c)))

func specialOrthogonalCotangentOf[T; N: static[int]](
  x, g: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when N == 1: result = default(Matrix[T, N])
  elif N == 2: result = rotationCotangentOfTwo(x, g)
  else:
    let
      z = specialOrthogonalOf(x)
      h = hermitianPart(adjointProductOf(z, x))

    result = productOf(z, sylvesterOf(h, adjointProductOf(z, g) -
                                         adjointProductOf(g, z)))

# Symplectic

func polarOfQuaternionicPart[T; N: static[int]](
  w: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarUnitaryOf(quaternionicPart(w))

func symplecticGeneral*[T; N: static[int]](s: Matrix[T, N]): Matrix[T, N] {.
  untyped
, acceleratorInline.} =
  ## The symplectic matrix nearest to a quaternionic s (one equal to its
  ## quaternionicPart), for every N: its unitary factor, which is
  ## symplectic, or where s is singular and the factor is not unique, the
  ## unitary factor of that factor's quaternionic part. The general path of
  ## the projection on Sp(N).
  # The fallback reads w, not result, which it writes
  let
    w = polarUnitaryOf(s)
    ok = norm2(w - quaternionicPart(w)) <=
         structureTolerance*structureTolerance

  result = w
  fallBack(ok, result, polarOfQuaternionicPart, w)

func symplecticOfFour[T; M](s: Matrix[T, 4]; ok: var M): Matrix[T, 4] {.
  untyped
, acceleratorInline.} =
  # q = a†a of the quaternionic a has two eigenvalues, each twice, so that
  # q² - t q + p = 0 and q^(-1/2) = ((t + √p) - q)/(√p (t + 2√p)^(1/2))
  let
    a = s*inv(scaleOf(s))
    q = adj(a)*a
    t = 0.5*realComponent(trace(q))
    p = 0.5*(t*t - 0.5*norm2(q))
    root = sqrt(p)
    z = (element(T, t + root) - q)*inv(root*sqrt(t + 2.0*root))

  result = a*z
  ok = p > 0.0 and isPolar(a, result)

func symplecticOf*[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped
, acceleratorInline.} =
  ## The projection of x on Sp(N) in its working precision, with closed
  ## forms for N = 2 and N = 4 and symplecticGeneral elsewhere
  let s = quaternionicPart(x)

  when N == 2:
    let r2 = norm2(s.data[0][0]) + norm2(s.data[0][1])

    result = remixChoose(r2 > 0.0, s*rsqrt(r2), identity(Matrix[T, N]))
  elif N == 4:
    var ok = allLanes(realComponent(s.data[0][0]), true)

    result = symplecticOfFour(s, ok)
    fallBack(ok, result, symplecticGeneral, s)
  else: result = symplecticGeneral(s)

func sylvesterQuadratic[T](
  h, c: Matrix[T, 4]
): Matrix[T, 4] {.untyped, acceleratorInline.} =
  # h x + x h = c for a Hermitian h whose minimal polynomial is h² - σ h +
  # π: x = (σ c - h c - c h + (h c h + π c)/σ)/(2π), or from the
  # eigensystem of h where that fails its backward error check
  let
    sigma = 0.5*realComponent(trace(h))
    product = 0.5*(sigma*sigma - 0.5*norm2(h))
    hc = h*c
    ch = c*h

  result = (sigma*c - hc - ch + (hc*h + product*c)*inv(sigma))*inv(2.0*product)

  let
    residual = norm2(h*result + result*h - c)
    bound = (structureTolerance*structureTolerance)*
            (4.0*norm2(h)*norm2(result) + norm2(c))
    ok = product > 0.0 and sigma > 0.0 and residual <= bound

  fallBack(ok, result, sylvesterGeneral, h, c)

func symplecticSylvester[T; N: static[int]](h, c: Matrix[T, N]): Matrix[T, N] {.
  untyped
, acceleratorInline.} =
  when N == 4: sylvesterQuadratic(h, c)
  else: sylvesterOf(h, c)

func symplecticTangentOf[T; N: static[int]](
  x, dx: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  let
    s = quaternionicPart(x)
    ds = quaternionicPart(dx)

  when N == 2:
    # w = s/r with r² = det s: dw = (ds - w Re tr(adj(s) ds)/(2r))/r
    let
      r = sqrt(norm2(s.data[0][0]) + norm2(s.data[0][1]))
      w = s*inv(r)
      dr = realComponent(trace(adjugateOf(s)*ds))*inv(2.0*r)

    result = (ds - w*dr)*inv(r)
  else:
    let
      w = symplecticOf(x)
      h = hermitianPart(adjointProductOf(w, s))
      c = adjointProductOf(w, ds)

    result = productOf(w, symplecticSylvester(h, c - adj(c)))

func symplecticCotangentOf[T; N: static[int]](
  x, g: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  let s = quaternionicPart(x)

  when N == 2:
    let
      r = sqrt(norm2(s.data[0][0]) + norm2(s.data[0][1]))
      w = s*inv(r)
      k = realComponent(trace(adj(g)*w))*inv(2.0*r)

    result = quaternionicPart((g - k*adj(adjugateOf(s)))*inv(r))
  else:
    let
      w = symplecticOf(x)
      h = hermitianPart(adjointProductOf(w, s))
      c = adjointProductOf(w, g) - adjointProductOf(g, w)

    result = quaternionicPart(productOf(w, symplecticSylvester(h, c)))

# The real matrices of the adjoint representation of a unitary or
# symplectic group: their real parts, projected on SO(K)

template realParts(x, n: untyped): untyped {.untyped.} =
  block:
    let y = x
    var r = default(Matrix[typeof(realComponent(y.data[0][0])), n])

    for i in 0..<n:
      for j in 0..<n: r.data[i][j] = realComponent(y.data[i][j])
    r

func fromReal[T; N: static[int]; R](
  r: var Matrix[T, N];
  y: Matrix[R, N]
) {.untyped, acceleratorInline.} =
  for i in 0..<N:
    for j in 0..<N: r.data[i][j] = element(T, y.data[i][j])

func adjointOf[T; N: static[int]](
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  fromReal(result, specialOrthogonalOf(realParts(x, N)))

func adjointTangentOf[T; N: static[int]](x, dx: Matrix[T, N]): Matrix[T, N] {.
  untyped
, acceleratorInline.} =
  fromReal(result,
           specialOrthogonalTangentOf(realParts(x, N), realParts(dx, N)))

func adjointCotangentOf[T; N: static[int]](x, g: Matrix[T, N]): Matrix[T, N] {.
  untyped
, acceleratorInline.} =
  fromReal(result,
           specialOrthogonalCotangentOf(realParts(x, N), realParts(g, N)))

# Which projection a representation has (see the module documentation)

type
  ImageKind = enum
    ## The group of matrices of their size that a representation's matrices
    ## fill, whose projection is theirs
    NoImage             # a smaller group: no projection
    OwnGroup            # the fundamental representation
    AdjointImage        # SO(K), of the real parts of complex matrices
    PolarImage          # U(K), or O(K) for real matrices
    SpecialUnitaryImage
    SpecialOrthogonalImage

template imageOfKinds(group, representation, n: untyped): untyped =
  ## The ImageKind of the representation of the group of n by n matrices
  (when representation == FundamentalRepresentation: OwnGroup
   elif isReal(group) and representation != SymmetricRepresentation:
     (when group == OrthogonalGroup and n == 2: PolarImage
      elif n == 2 or n == 3: SpecialOrthogonalImage
      else: NoImage)
   elif isReal(group):
     (when n != 2: NoImage
      elif group == OrthogonalGroup: PolarImage
      else: SpecialOrthogonalImage)
   elif representation == AdjointRepresentation:
     (when (group == UnitaryGroup and n == 1) or
           (group != UnitaryGroup and n == 2): AdjointImage
      else: NoImage)
   elif group == SymplecticGroup: NoImage
   elif representation == AntisymmetricRepresentation:
     (when n != 2 and n != 3: NoImage
      elif group == UnitaryGroup: PolarImage
      else: SpecialUnitaryImage)
   elif n != 1: NoImage
   elif group == UnitaryGroup: PolarImage
   else: SpecialUnitaryImage)

template imageOf(G, size: untyped): untyped =
  ## The ImageKind of the matrices of the group tag G and the size given
  imageOfKinds(groupKind(G), representationKind(G),
               fundamentalSizeOf(groupKind(G), representationKind(G), size))

template requireProjection(G, size: untyped) =
  when imageOf(G, size) == NoImage:
    {.error: "lieGroupProjection: the matrices of this representation " &
      "are a smaller group than all matrices of their size, so the " &
      "nearest such matrix is not a represented one; project the " &
      "fundamental matrix and map it with representation(u, target)".}

template hasLieGroupProjection*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): bool {.untyped.} =
  ## Whether lieGroupProjection onto the group of m compiles: for every
  ## fundamental representation, and for the representations of the module
  ## documentation, whose matrices fill a group of matrices of their size. A
  ## constant, for `when` in generic code.
  imageOf(G, N) != NoImage

# The projection for each group of fundamental matrices, in double precision
# on General matrices of the numbers of the group. V is WithVectors for the
# tangent and WithoutVectors for the cotangent.

func projectOf[T; N: static[int]; R](
  x: Matrix[T, N];
  group: typedesc[Unitary[R]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarUnitaryOf(x)

func projectOf[T; N: static[int]; R](
  x: Matrix[T, N];
  group: typedesc[SpecialUnitary[R]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  specialUnitaryOf(x)

func projectOf[T; N: static[int]; R](
  x: Matrix[T, N];
  group: typedesc[Orthogonal[R]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarUnitaryOf(x)

func projectOf[T; N: static[int]; R](
  x: Matrix[T, N];
  group: typedesc[SpecialOrthogonal[R]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  specialOrthogonalOf(x)

func projectOf[T; N: static[int]; R](
  x: Matrix[T, N];
  group: typedesc[Symplectic[R]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  symplecticOf(x)

func projectOf[T; N: static[int]; R](
  x: Matrix[T, N];
  group: typedesc[SpecialSymplectic[R]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  symplecticOf(x)

func projectDerivativeOf[T; N: static[int]; R; V](
  x, d: Matrix[T, N];
  group: typedesc[Unitary[R]];
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarDerivativeOf(x, d, 0.0, V)

func projectDerivativeOf[T; N: static[int]; R; V](
  x, d: Matrix[T, N];
  group: typedesc[SpecialUnitary[R]];
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when V is WithVectors: specialUnitaryTangentOf(x, d)
  else: specialUnitaryCotangentOf(x, d)

func projectDerivativeOf[T; N: static[int]; R; V](
  x, d: Matrix[T, N];
  group: typedesc[Orthogonal[R]];
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarDerivativeOf(x, d, 0.0, V)

func projectDerivativeOf[T; N: static[int]; R; V](
  x, d: Matrix[T, N];
  group: typedesc[SpecialOrthogonal[R]];
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when V is WithVectors: specialOrthogonalTangentOf(x, d)
  else: specialOrthogonalCotangentOf(x, d)

func projectDerivativeOf[T; N: static[int]; R; V](
  x, d: Matrix[T, N];
  group: typedesc[Symplectic[R]];
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when V is WithVectors: symplecticTangentOf(x, d)
  else: symplecticCotangentOf(x, d)

func projectDerivativeOf[T; N: static[int]; R; V](
  x, d: Matrix[T, N];
  group: typedesc[SpecialSymplectic[R]];
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  projectDerivativeOf(x, d, Symplectic[R], V)

# The projection for the group tag G in any representation that has one

func representedOf[T; N: static[int]; G](
  x: Matrix[T, N];
  group: typedesc[G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  requireProjection(G, N)
  const image = imageOf(G, N)
  when image == OwnGroup: projectOf(x, G)
  elif image == AdjointImage: adjointOf(x)
  elif image == PolarImage: polarUnitaryOf(x)
  elif image == SpecialUnitaryImage: specialUnitaryOf(x)
  else: specialOrthogonalOf(x)

func representedDerivativeOf[T; N: static[int]; G; V](
  x, d: Matrix[T, N];
  group: typedesc[G];
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  requireProjection(G, N)
  const image = imageOf(G, N)
  when image == OwnGroup: projectDerivativeOf(x, d, G, V)
  elif image == AdjointImage:
    when V is WithVectors: adjointTangentOf(x, d)
    else: adjointCotangentOf(x, d)
  elif image == PolarImage: polarDerivativeOf(x, d, 0.0, V)
  elif image == SpecialUnitaryImage:
    when V is WithVectors: specialUnitaryTangentOf(x, d)
    else: specialUnitaryCotangentOf(x, d)
  else:
    when V is WithVectors: specialOrthogonalTangentOf(x, d)
    else: specialOrthogonalCotangentOf(x, d)

# Public functions

func lieGroupProjectionInto*[T; N: static[int]; G; E; H: LieGroup](
  r: var TaggedMatrix[E, N, H];
  m: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## r = lieGroupProjection(m, typeof(r))
  # Every projection is the same for m and for m divided by its largest
  # number, which keeps the closed forms from overflowing
  let
    w = numbersLike(general(widen(m)), laneType(E))
    x = w*inv(scaleOf(w))

  r = trusted(TaggedMatrix[E, N, H], convertPrecision(Matrix[E, N],
                                                representedOf(x, H)))

template lieGroupProjection*[T; N: static[int]; G; U; K: static[int]; H](
  m: TaggedMatrix[T, N, G];
  target: typedesc[TaggedMatrix[U, K, H]]
): untyped {.untyped.} =
  ## The element of the group of target nearest to m, with the precision and
  ## lanes of m and the numbers of target, real for orthogonal groups (the
  ## real part of a complex m, which is what is nearest). Only the size and
  ## the tag of target are read. U(n), O(n) and Sp(2n) by the polar
  ## decomposition (Higham, "Functions of Matrices" (2008), theorem 8.4),
  ## SU(n) by removing the phase of its determinant, SO(n) by the rotation
  ## nearest to m (Kabsch, Acta Cryst. A 32 (1976) 922); see the module
  ## documentation for the methods and for representations. In double
  ## precision.
  block:
    when K != N: {.error: "target has another size than m".}
    when H isnot LieGroup: {.error: "target is not a matrix of a group".}
    requireProjection(H, N)
    let x = m
    var r = default(
      TaggedMatrix[typeof(converted(x.data[0][0], laneType(U))), N, H]
    )

    lieGroupProjectionInto(r, x)
    r

func lieGroupProjection*[T; N: static[int]; G: LieGroup](
  u: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## u projected back on its own group, after rounding has moved it off:
  ## lieGroupProjection(u, typeof(u))
  lieGroupProjectionInto(result, u)

func lieGroupProjectionTangentInto*[T; N: static[int]; G, H; E; I: LieGroup](
  r: var Matrix[E, N];
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[T, N, H];
  group: typedesc[I]
) {.untyped, acceleratorInline.} =
  ## r = the tangent of the projection on the group I at m along dm
  # The same for m and dm both divided by the largest number of m
  let
    w = numbersLike(general(widen(m)), laneType(E))
    reciprocal = inv(scaleOf(w))
    x = w*reciprocal
    d = numbersLike(general(widen(dm)), laneType(E))*reciprocal

  r = convertPrecision(Matrix[E, N],
                       representedDerivativeOf(x, d, I, WithVectors))

template lieGroupProjectionTangent*[T; N: static[int]; G, H; U; K: static[int];
                                    I](
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[T, N, H];
  target: typedesc[TaggedMatrix[U, K, I]]
): untyped {.untyped.} =
  ## The tangent of lieGroupProjection(m, target) along dm, a General matrix
  ## with the numbers of target, by the derivatives of the polar
  ## decomposition (see polarTangent) and of the corrections each group
  ## adds to it: the derivative of the phase of the determinant for SU(n),
  ## and for SO(n) and Sp(2n) the Sylvester equation of z = w h with z
  ## the projection and h the Hermitian part of z† m. Singular where the
  ## projection is not unique.
  block:
    when K != N: {.error: "target has another size than m".}
    when I isnot LieGroup: {.error: "target is not a matrix of a group".}
    requireProjection(I, N)
    let x = m
    var r = default(Matrix[typeof(converted(x.data[0][0], laneType(U))), N])

    lieGroupProjectionTangentInto(r, x, dm, I)
    r

func lieGroupProjectionTangent*[T; N: static[int]; G: LieGroup; H](
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of lieGroupProjection(u) along du
  lieGroupProjectionTangentInto(result, u, du, G)

func lieGroupProjectionCotangentInto*[T; N: static[int]; G; E; I: LieGroup](
  r: var Matrix[T, N];
  m: TaggedMatrix[T, N, G];
  g: Matrix[E, N];
  group: typedesc[I]
) {.untyped, acceleratorInline.} =
  ## r = the cotangent of the projection on the group I at m for the
  ## cotangent g of its value
  # The cotangent at m is that at m divided by its largest number s, over s
  let
    w = numbersLike(general(widen(m)), laneType(E))
    reciprocal = inv(scaleOf(w))
    x = w*reciprocal
    c = general(widen(g))

  r = convertPrecision(Matrix[T, N],
                       numbersLike(representedDerivativeOf(x, c, I,
                                                           WithoutVectors)*
                                     reciprocal, laneType(T)))

template lieGroupProjectionCotangent*[T; N: static[int]; G, H; E; U;
                                      K: static[int]; I](
  m: TaggedMatrix[T, N, G];
  g: TaggedMatrix[E, N, H];
  target: typedesc[TaggedMatrix[U, K, I]]
): untyped {.untyped.} =
  ## The cotangent of lieGroupProjection(m, target) for the cotangent g of
  ## its value, under Re tr(a† b): a General matrix with the numbers of m.
  ## The adjoint of lieGroupProjectionTangent.
  block:
    when K != N: {.error: "target has another size than m".}
    when I isnot LieGroup: {.error: "target is not a matrix of a group".}
    requireProjection(I, N)
    var r = default(Matrix[T, N])

    lieGroupProjectionCotangentInto(r, m, general(g), I)
    r

func lieGroupProjectionCotangent*[T; N: static[int]; G: LieGroup; H](
  u: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of lieGroupProjection(u) for the cotangent g
  lieGroupProjectionCotangentInto(result, u, general(g), G)

{.pop.}

# Operation counts, of the paths that sites take unless a check fails

func phaseFactorFlops(n: int): int =
  determinantFlops(n, true) + 4

func projectionFlops*(group: string; n: int; complex: bool): int =
  ## The projection of an n by n matrix on a group of fundamental matrices:
  ## "U", "SU", "O", "SO" or "Sp", with the division by its largest number
  let
    p = matrixProductFlops(n, complex)
    sym = n*n*(addFlops(complex) + realTimesFlops(complex))

  result = 1 + n*n*realTimesFlops(complex)
  result += (case group
  of "SU": polarFlops(n, complex) + phaseFactorFlops(n) + n*n*6
  of "SO":
    if n == 1: 0
    elif n == 2: 12
    elif n == 3:
      1 + n*n*realTimesFlops(complex) + polarFlops(n, complex) +
        determinantFlops(n, complex)
    else: polarFlops(n, complex) + determinantFlops(n, complex) + n
  of "Sp":
    if n == 2: sym + 4 + 1 + n*n*realTimesFlops(complex)
    elif n == 4:
      sym + 1 + n*n*realTimesFlops(complex) + p + n + 8 +
        n*n*(addFlops(complex) + realTimesFlops(complex)) + p +
        isPolarFlops(n, complex)
    else: sym + polarFlops(n, complex) + sym + n*n*modulusSquaredFlops(complex)
  else: polarFlops(n, complex))

func projectionDerivativeFlops*(group: string; n: int; complex: bool): int =
  ## The tangent or the cotangent of projectionFlops's projection
  let
    p = matrixProductFlops(n, complex)
    sylvester =
      if n <= 3:
        sylvesterClosedFlops(n, complex) + 1 + 2*n*n*realTimesFlops(complex)
      else: sylvesterGeneralFlops(n, complex)

  result = 1 + 2*n*n*realTimesFlops(complex)
  result += (case group
  of "SU":
    polarFlops(n, complex) + polarDerivativeFlops(n, complex) +
      phaseFactorFlops(n) + p + n*n*20
  of "SO":
    if n == 1: 0
    elif n == 2: 40
    else:
      projectionFlops("SO", n, complex) + 3*p +
        2*n*n*(addFlops(complex) + realTimesFlops(complex)) + sylvester
  of "Sp":
    let sym = n*n*(addFlops(complex) + realTimesFlops(complex))

    if n == 2: 2*sym + adjugateFlops(n, complex) + p + 30
    else:
      2*sym + projectionFlops("Sp", n, complex) + 3*p +
        2*n*n*(addFlops(complex) + realTimesFlops(complex)) +
        (if n == 4: 7*p + 6*n*n*addFlops(complex) + 30 else: sylvester)
  else: polarDerivativeFlops(n, complex))

template groupNameOf[R](t: typedesc[Unitary[R]]): string = "U"

template groupNameOf[R](t: typedesc[SpecialUnitary[R]]): string = "SU"

template groupNameOf[R](t: typedesc[Orthogonal[R]]): string = "O"

template groupNameOf[R](t: typedesc[SpecialOrthogonal[R]]): string = "SO"

template groupNameOf[R](t: typedesc[Symplectic[R]]): string = "Sp"

template groupNameOf[R](t: typedesc[SpecialSymplectic[R]]): string = "Sp"

template projectionNameOf(G, size: untyped): string =
  ## The name of the group onto which the matrices of G are projected
  (when imageOf(G, size) == OwnGroup: groupNameOf(G)
   elif imageOf(G, size) == PolarImage: "U"
   elif imageOf(G, size) == SpecialUnitaryImage: "SU"
   else: "SO")

template lieGroupProjectionFlops*[T; N: static[int]; G: LieGroup](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of lieGroupProjection onto the group of
  ## m, for one site
  block:
    requireProjection(G, N)
    projectionFlops(projectionNameOf(G, N), N,
                    isComplexType(T) and projectionNameOf(G, N) != "SO")

template lieGroupProjectionTangentFlops*[T; N: static[int]; G: LieGroup](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Also of lieGroupProjectionCotangent
  block:
    requireProjection(G, N)
    projectionDerivativeFlops(projectionNameOf(G, N), N,
                              isComplexType(T) and
                                projectionNameOf(G, N) != "SO")

template lieGroupProjectionCotangentFlops*[T; N: static[int]; G: LieGroup](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  lieGroupProjectionTangentFlops(m)
