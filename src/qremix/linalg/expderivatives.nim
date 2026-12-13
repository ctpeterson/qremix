#[
file: src/qremix/linalg/expderivatives.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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

## The derivatives of the exponential that integrators on groups and field
## transformations use, after Xiao-Yong Jin's in QEX
## (https://github.com/jcosborn/qex, src/maths/groupOps.nim: diffExp,
## diffDiffExp, expProjMulLogJac); see ATTRIBUTION.md.
##
## - dexp_x(y) = Σ_k ad_x^k(y)/(k + 1)!, with expTangent(x, y) =
##   dexp_x(y) e^x, and its inverse, as Runge-Kutta-Munthe-Kaas methods and
##   the integration of the gradient flow need them (Hairer, Lubich and
##   Wanner, "Geometric Numerical Integration" (Springer, 2006), chapters
##   III and IV; Munthe-Kaas, BIT 38 (1998) 92; Lüscher, JHEP 08 (2010) 071);
## - the same on the coordinates of an algebra: the real matrices φ(ad_x)
##   and φ(ad_x)⁻¹, φ(w) = (e^w - 1)/w;
## - the second derivative ∂²/∂s∂t e^(x + s a + t b);
## - ln det of the Jacobian of u → e^(P(m)) u with m = u s, P the projection
##   onto the algebra and s fixed, as stout smearing (Morningstar and
##   Peardon, Phys. Rev. D 69 (2004) 054501) and the steps of trivializing
##   maps and flows (Lüscher, Commun. Math. Phys. 293 (2010) 899) are, with
##   its tangent and cotangent in m.
##
## ```nim
## let
##   z = dexp(x, y)                  # expTangent(x, y) e^(-x)
##   w = dexpInverse(x, z)           # y again
##   c = dexpCoordinates(x)          # Matrix[Real[D], 8] for x of su(3)
##   h = expSecondTangent(x, a, b)
##   j = expProjectionLogJacobian(m, SpecialUnitaryMatrix[D, 3])
## ```
##
## dexpInverse is the tangent of log at e^x along z e^x, for x whose
## eigenvalues have imaginary parts in (-π, π); the coordinate forms hold
## wherever φ(ad_x) is invertible, and are for fundamental representations,
## as adjoint.nim is. φ is computed by scaling and doubling, φ(2w) =
## φ(w)(e^w + 1)/2 (Higham, "Functions of Matrices" (SIAM, 2008), chapter
## 10), the second derivative by differentiating every step of the
## scaling and squaring of exponentials.nim twice (Al-Mohy and Higham, SIAM
## J. Matrix Anal. Appl. 30 (2009) 1639, for once), and the Jacobian as
## QEX's expProjMulLogJac: J = 1 + φ(-ad_F) D, F = P(m), D the derivative of
## the coordinates of F along those of the perturbation u → e^ω u.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/exponentials
import qremix/linalg/logarithms
import qremix/linalg/inverses
import qremix/linalg/basics
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import qremix/linalg/adjoint

include private/special

const
  Theta = 0.779
  MostSquarings = 60
  Degree = 16
  InverseFactorial = [
    1.0, 1.0, 1.0/2.0, 1.0/6.0, 1.0/24.0, 1.0/120.0, 1.0/720.0,
    1.0/5040.0, 1.0/40320.0, 1.0/362880.0, 1.0/3628800.0, 1.0/39916800.0,
    1.0/479001600.0, 1.0/6227020800.0, 1.0/87178291200.0,
    1.0/1307674368000.0, 1.0/20922789888000.0, 1.0/355687428096000.0
  ]

{.push inline, noinit.}

func negated[T; N: static[int]; G](x: Matrix[T, N, G]): Matrix[T, N, G] {.
  untyped
.} =
  trusted(Matrix[T, N, G], -general(x))

func dexp*[T; N: static[int]; G, H](
  x: Matrix[T, N, G];
  y: Matrix[T, N, H]
): Matrix[T, N] {.untyped.} =
  ## dexp_x(y) = expTangent(x, y) e^(-x), in the algebra of x for x and y in
  ## it
  expTangent(x, y)*general(exp(negated(x)))

func dexpInverse*[T; N: static[int]; G, H](
  x: Matrix[T, N, G];
  z: Matrix[T, N, H]
): Matrix[T, N] {.untyped.} =
  ## y with dexp_x(y) = z: logTangent(e^x, z e^x), projected onto the algebra
  ## for x of an algebra
  let u = exp(x)
  logTangent(u, general(z)*general(u))

# φ(a) = Σ_k a^k/(k + 1)! by scaling and doubling: φ(b) of b = a/2^s by its
# Taylor polynomial of degree 16, r = e^b - 1 = b φ(b), then s times
# φ → φ (r + 2)/2 and r → r (r + 2)

func phiOne[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  let
    n = sqrt(norm2(a))
    s = squarings(n, Theta, MostSquarings)
    b = halvings(s, n)*a
  var p = identity(Matrix[T, N])*InverseFactorial[Degree + 1]
  for k in countdown(Degree - 1, 0): p = b*p + InverseFactorial[k + 1]
  var r = b*p
  for k in 0..<largestLane(s):
    p = remixChoose(k < s, 0.5*(p*(r + 2.0)), p)
    r = remixChoose(k < s, r*(r + 2.0), r)
  p

func phiOne[T; N: static[int]](
  a, da: Matrix[T, N]
): (Matrix[T, N], Matrix[T, N]) {.untyped.} =
  ## The same with its tangent along da
  let
    n = sqrt(norm2(a))
    s = squarings(n, Theta, MostSquarings)
    h = halvings(s, n)
    b = h*a
    db = h*da
  var
    p = identity(Matrix[T, N])*InverseFactorial[Degree + 1]
    dp = 0.0*da
  for k in countdown(Degree - 1, 0):
    dp = db*p + b*dp
    p = b*p + InverseFactorial[k + 1]
  var
    r = b*p
    dr = db*p + b*dp
  for k in 0..<largestLane(s):
    let
      np = 0.5*(p*(r + 2.0))
      ndp = 0.5*(dp*(r + 2.0) + p*dr)
      nr = r*(r + 2.0)
      ndr = dr*(r + 2.0) + r*dr
    p = remixChoose(k < s, np, p)
    dp = remixChoose(k < s, ndp, dp)
    r = remixChoose(k < s, nr, r)
    dr = remixChoose(k < s, ndr, dr)
  (p, dp)

{.pop.}

template dexpCoordinates*[T; N: static[int]; G](
  x: Matrix[T, N, Algebra[G]]
): untyped {.untyped.} =
  ## φ(ad_x), with coordinates(dexp_x(y)) = dexpCoordinates(x)
  ## coordinates(y): a real matrix of the dimension of the algebra
  phiOne(adjointAction(x))

template dexpInverseCoordinates*[T; N: static[int]; G](
  x: Matrix[T, N, Algebra[G]]
): untyped {.untyped.} =
  ## φ(ad_x)⁻¹, for the coordinates of dexpInverse
  inverse(phiOne(adjointAction(x)))

{.push inline, noinit.}

func secondTangent[T; N: static[int]](
  x, a, b: Matrix[T, N]
): Matrix[T, N] {.untyped.} =
  ## e^y - 1 = Σ y^k/k! of y = x/2^s by Horner's rule and r → r (r + 2),
  ## each step differentiated along a, along b, and along both
  let
    n = sqrt(norm2(x))
    s = squarings(n, Theta, MostSquarings)
    h = halvings(s, n)
    y = h*x
    ya = h*a
    yb = h*b
  var
    p = identity(Matrix[T, N])*InverseFactorial[Degree]
    pa = 0.0*a
    pb = 0.0*a
    pab = 0.0*a
  for k in countdown(Degree - 1, 1):
    pab = ya*pb + yb*pa + y*pab
    pa = ya*p + y*pa
    pb = yb*p + y*pb
    p = y*p + InverseFactorial[k]
  var
    r = y*p
    ra = ya*p + y*pa
    rb = yb*p + y*pb
    rab = ya*pb + yb*pa + y*pab
  for k in 0..<largestLane(s):
    let
      nrab = rab*(r + 2.0) + ra*rb + rb*ra + r*rab
      nra = ra*(r + 2.0) + r*ra
      nrb = rb*(r + 2.0) + r*rb
      nr = r*(r + 2.0)
    rab = remixChoose(k < s, nrab, rab)
    ra = remixChoose(k < s, nra, ra)
    rb = remixChoose(k < s, nrb, rb)
    r = remixChoose(k < s, nr, r)
  rab

func expSecondTangent*[T; N: static[int]; G, H, I](
  x: Matrix[T, N, G];
  a: Matrix[T, N, H];
  b: Matrix[T, N, I]
): Matrix[T, N] {.untyped.} =
  ## ∂²/∂s∂t e^(x + s a + t b) at s = t = 0, a general matrix, symmetric in a
  ## and b; computed in double precision for half precision
  when sizeof(wideType(T)) == 4*sizeof(T):
    convertPrecision(Matrix[T, N], secondTangent(
      widen(general(x)), widen(general(a)), widen(general(b))
    ))
  else: secondTangent(general(x), general(a), general(b))

{.pop.}

# The Jacobian of u → e^(P(m)) u, m = u s. For u → e^ω u, m → e^ω m and the
# coordinates of the image move by Ad(e^F)(ω + φ(-ad_F) D ω), with D the
# real matrix of ω → coordinates(P(ω m)); Ad has determinant one.

template jacobianParts(m, target: untyped): untyped {.untyped.} =
  ## (F, D, ad_F) of m for the group of target, of m's numbers
  block:
    type R = typeof(reOf(m.data[0][0]))
    const k = algebraDimension(target)
    let
      f = lieAlgebraProjection(m, target)
      t = generators(target)
    var d = default(Matrix[R, k])
    for c in 0..<k:
      let v = coordinates(lieAlgebraProjection(
        general(t[c])*general(m), target
      ))
      for b in 0..<k: d.data[b][c] = v.data[b]
    (f, d, adjointAction(f))

template expProjectionLogJacobian*[T; N: static[int]; E; U; G: LieGroup](
  m: Matrix[T, N, E];
  target: typedesc[Matrix[U, N, G]]
): untyped {.untyped.} =
  ## ln det J of u → e^(P(m)) u at m = u s, J = 1 + φ(-ad_F) D, for the
  ## fundamental representation of the group of target: a real number of
  ## m's precision and lanes
  block:
    type V = Matrix[T, N, G]
    let (f, d, ad) = jacobianParts(m, V)
    logDeterminant(1.0 + phiOne(-ad)*d)

template expProjectionLogJacobianTangent*[T; N: static[int]; E, H; U;
                                          G: LieGroup](
  m: Matrix[T, N, E];
  dm: Matrix[T, N, H];
  target: typedesc[Matrix[U, N, G]]
): untyped {.untyped.} =
  ## The tangent of expProjectionLogJacobian at m along dm: tr(J⁻¹ dJ)
  block:
    type V = Matrix[T, N, G]
    let
      (f, d, ad) = jacobianParts(m, V)
      df = lieAlgebraProjection(dm, V)
      t = generators(V)
      (phi, dphi) = phiOne(-ad, -adjointActionTangent(f, df))
    const k = algebraDimension(V)
    var dd = 0.0*d
    for c in 0..<k:
      let v = coordinates(lieAlgebraProjection(
        general(t[c])*general(dm), V
      ))
      for b in 0..<k: dd.data[b][c] = v.data[b]
    let
      ji = inverse(1.0 + phi*d)
      dj = dphi*d + phi*dd
    var total = 0.0*d.data[0][0]
    for i in 0..<k:
      for j in 0..<k: total = total + ji.data[i][j]*dj.data[j][i]
    total

template expProjectionLogJacobianCotangent*[T; N: static[int]; E; R; U;
                                            G: LieGroup](
  m: Matrix[T, N, E];
  sigma: R;
  target: typedesc[Matrix[U, N, G]]
): untyped {.untyped.} =
  ## The cotangent of expProjectionLogJacobian at m of the real number
  ## sigma: the general matrix g with Re tr(g† dm) = sigma tr(J⁻¹ dJ), from
  ## Γ = sigma J⁻ᵀ: 2 Σ_bc (φᵀΓ)_bc t_c† t_b - P(ad*(L_φ(-ad_Fᵀ)[Γ Dᵀ]))
  block:
    type V = Matrix[T, N, G]
    let
      (f, d, ad) = jacobianParts(m, V)
      t = generators(V)
      phi = phiOne(-ad)
      gamma = sigma*transpose(inverse(1.0 + phi*d))
      lambda = transpose(phi)*gamma
      (unused, xi) = phiOne(-transpose(ad), gamma*transpose(d))
    const k = algebraDimension(V)
    var g = -general(lieAlgebraProjection(
      adjointActionCotangent(f, xi), V
    ))
    for b in 0..<k:
      for c in 0..<k:
        g = g + (2.0*lambda.data[b][c])*(adj(general(t[c]))*general(t[b]))
    g

# Counts of real floating-point operations, as scalars.nim counts them, with
# the steps that depend on the matrices given as for expFlops and logFlops:
# `squarings` of the exponentials and of φ, and `roots`, `iterations` and
# `moved` of the logarithms. Copies, negations and conversions of precision
# are not counted.

func phiOneFlops*(k, squarings: int; complex, tangent: bool): int =
  ## φ(a) of a k by k matrix by scaling and doubling, with its tangent where
  ## tangent is true
  let
    p = matrixProductFlops(k, complex)
    a = k*k*addFlops(complex)
    s = k*k*realTimesFlops(complex)
  result = k*k*modulusSquaredFlops(complex) + 3 + 2*s + Degree*(p + k) + p +
    squarings*(2*p + 2*k + s)
  if tangent:
    result += 2*s + Degree*(2*p + a) + 2*p + a + squarings*(4*p + 2*k + 2*a + s)

func secondTangentFlops*(n, squarings: int; complex: bool): int =
  ## expSecondTangent of n by n matrices
  let
    p = matrixProductFlops(n, complex)
    a = n*n*addFlops(complex)
    s = n*n*realTimesFlops(complex)
  n*n*modulusSquaredFlops(complex) + 3 + 7*s +
    (Degree - 1)*(8*p + 4*a + n) + 8*p + 4*a +
    squarings*(9*p + 5*a + 4*n)

template dexpFlops*[T; N: static[int]; G](
  m: typedesc[Matrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of dexp at a site of type m
  expTangentFlops(m, squarings) + expFlops(m, squarings) +
    matrixProductFlops(N, isComplexType(T))

template dexpInverseFlops*[T; N: static[int]; G](
  m: typedesc[Matrix[T, N, G]];
  squarings: int = 0;
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false
): int {.untyped.} =
  ## Real floating-point operations of dexpInverse at a site of type m
  expFlops(m, squarings) + matrixProductFlops(N, isComplexType(T)) +
    logTangentFlops(typeof(exp(default(Matrix[T, N, G]))), roots, iterations,
                    moved)

template dexpCoordinatesFlops*[T; N: static[int]; G](
  m: typedesc[Matrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of dexpCoordinates at a site of type m,
  ## of an algebra
  adjointActionFlops(m) +
    phiOneFlops(algebraDimension(m), squarings, false, false)

template dexpInverseCoordinatesFlops*[T; N: static[int]; G](
  m: typedesc[Matrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of dexpInverseCoordinates at a site of
  ## type m, of an algebra
  dexpCoordinatesFlops(m, squarings) +
    inverseFlops(algebraDimension(m), false) +
    2*algebraDimension(m)*algebraDimension(m)

template expSecondTangentFlops*[T; N: static[int]; G](
  m: typedesc[Matrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expSecondTangent at a site of type m
  secondTangentFlops(N, squarings, isComplexType(T))

template jacobianPartsFlops[T; N: static[int]; G](
  m: typedesc[Matrix[T, N, G]]
): int {.untyped.} =
  ## F = P(m), the k columns of D and ad_F, for m of the group G
  lieAlgebraProjectionFlops(Matrix[T, N], m) +
    algebraDimension(m)*(matrixProductFlops(N, isComplexType(T)) +
      lieAlgebraProjectionFlops(Matrix[T, N], m) +
      coordinatesFlops(Matrix[T, N, Algebra[G]])) +
    adjointActionFlops(Matrix[T, N, Algebra[G]])

template expProjectionLogJacobianFlops*[T; N: static[int]; G](
  target: typedesc[Matrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expProjectionLogJacobian(m, target),
  ## m general, with the squarings of φ(-ad_F)
  jacobianPartsFlops(target) +
    phiOneFlops(algebraDimension(target), squarings, false, false) +
    matrixProductFlops(algebraDimension(target), false) +
    algebraDimension(target) +
    algebraDimension(target)*algebraDimension(target) + 4 +
    determinantFlops(algebraDimension(target), false)

template expProjectionLogJacobianTangentFlops*[T; N: static[int]; G](
  target: typedesc[Matrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expProjectionLogJacobianTangent
  jacobianPartsFlops(target) + lieAlgebraProjectionFlops(Matrix[T, N], target) +
    adjointActionTangentFlops(Matrix[T, N, Algebra[G]]) +
    phiOneFlops(algebraDimension(target), squarings, false, true) +
    algebraDimension(target)*(matrixProductFlops(N, isComplexType(T)) +
      lieAlgebraProjectionFlops(Matrix[T, N], target) +
      coordinatesFlops(Matrix[T, N, Algebra[G]])) +
    3*matrixProductFlops(algebraDimension(target), false) +
    2*algebraDimension(target)*algebraDimension(target) +
    2*algebraDimension(target) +
    inverseFlops(algebraDimension(target), false) +
    2*algebraDimension(target)*algebraDimension(target)

template expProjectionLogJacobianCotangentFlops*[T; N: static[int]; G](
  target: typedesc[Matrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expProjectionLogJacobianCotangent
  jacobianPartsFlops(target) +
    phiOneFlops(algebraDimension(target), squarings, false, false) +
    phiOneFlops(algebraDimension(target), squarings, false, true) +
    3*matrixProductFlops(algebraDimension(target), false) +
    algebraDimension(target) +
    3*algebraDimension(target)*algebraDimension(target) +
    inverseFlops(algebraDimension(target), false) +
    adjointActionCotangentFlops(Matrix[T, N, Algebra[G]]) +
    lieAlgebraProjectionFlops(Matrix[T, N], target) +
    algebraDimension(target)*algebraDimension(target)*(
      matrixProductFlops(N, isComplexType(T)) +
      N*N*(realTimesFlops(isComplexType(T)) + addFlops(isComplexType(T))) + 1)
