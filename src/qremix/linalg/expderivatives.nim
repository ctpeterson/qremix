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
## φ(w)(e^w + 1)/2 (Skaflestad and Wright, Appl. Numer. Math. 59 (2009)
## 783), the second derivative by differentiating every step of the
## scaling and squaring of exponentials.nim twice (Al-Mohy and Higham, SIAM
## J. Matrix Anal. Appl. 30 (2009) 1639, for once), and the Jacobian as
## QEX's expProjMulLogJac: J = 1 + φ(-ad_F) D, F = P(m), D the derivative of
## the coordinates of F along those of the perturbation u → e^ω u.
##
## Open limit: the log-Jacobian, its tangent and its cotangent hold J, a real
## k × k matrix with k = N² - 1, in each site. They form J by columns, the
## log-Jacobian from 3 × 3 and its tangent and cotangent above 4 × 4, and
## otherwise hold ad_F, D and φ(-ad_F) as well. Their memory grows as N⁴ and
## their work as N⁶. On a GPU, J is in the scratch of a thread, which LLVM
## caps: at 131,056 bytes on AMD GPUs of CDNA 3, and 2,097,144 on those of
## GFX12. A kernel past the cap fails to build, with LLVM's message that its
## stack frame exceeds the limit. In double precision, on CDNA 3 the
## log-Jacobian builds up to 9 × 9 (117,272 bytes) and needs 175,288 bytes
## at 10 × 10, and its tangent and cotangent build up to 8 × 8 (113,448 and
## 117,912 bytes) and need 174,504 and 178,208 bytes at 9 × 9. On GFX12 the
## log-Jacobian builds up to 18 × 18 (1,762,552 bytes) and needs 2,177,552
## bytes at 19 × 19, and its tangent and cotangent stop at 7 × 7 for now, as
## the general method of exp, its tangent and its second derivative, which
## they use, do there (see largestGeneralExp in exponentials.nim). Beyond,
## J would have to be factored across the field, by a batched LU over the
## sites, rather than in each site.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/exponentials
import qremix/linalg/logarithms
import qremix/linalg/inverses
import qremix/linalg/basics
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import qremix/linalg/adjoint
from qremix/linalg/eigensystems import jacobiEigensystem, WithVectors,
  jacobiEigensystemFlops
from qremix/linalg/factorizations import eliminate, substituteBackward,
  luFlops, triangularSolveFlops

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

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

{.push noinit.}

func negated[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, G] {.acceleratorInline.} =
  trusted(TaggedMatrix[T, N, G], -general(x))

func dexp*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  y: TaggedMatrix[T, N, H]
): Matrix[T, N] {.acceleratorInline.} =
  ## dexp_x(y) = expTangent(x, y) e^(-x), in the algebra of x for x and y in
  ## it
  expTangent(x, y)*general(exp(negated(x)))

func dexpInverse*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  z: TaggedMatrix[T, N, H]
): Matrix[T, N] {.acceleratorInline.} =
  ## y with dexp_x(y) = z: logTangent(e^x, z e^x), projected onto the algebra
  ## for x of an algebra
  let u = exp(x)
  logTangent(u, general(z)*general(u))

func afterSquaring[K: int|Word; T; N: static[int]](
  k: int;
  s: K;
  next, current: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## k < s gives a bool at one site and a mask on a word of sites.
  remixChoose(k < s, next, current)

# φ(a) = Σ_k a^k/(k + 1)! by scaling and doubling: φ(b) of b = a/2^s by its
# Taylor polynomial of degree 16, r = e^b - 1 = b φ(b), then s times
# φ → φ (r + 2)/2 and r → r (r + 2)

func phiOne[T; N: static[int]](
  a: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  let
    n = sqrt(norm2(a))
    s = squarings(n, Theta, MostSquarings)
    b = halvings(s, n)*a
  var p = identity(Matrix[T, N])*InverseFactorial[Degree + 1]
  for k in countdown(Degree - 1, 0): p = b*p + InverseFactorial[k + 1]
  var r = b*p
  for k in 0..<largestLane(s):
    p = afterSquaring(k, s, 0.5*(p*(r + 2.0)), p)
    r = afterSquaring(k, s, r*(r + 2.0), r)
  p

func phiOne[T; N: static[int]](
  a, da: Matrix[T, N]
): (Matrix[T, N], Matrix[T, N]) {.untyped, acceleratorInline.} =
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
    p = afterSquaring(k, s, np, p)
    dp = afterSquaring(k, s, ndp, dp)
    r = afterSquaring(k, s, nr, r)
    dr = afterSquaring(k, s, ndr, dr)
  (p, dp)

{.pop.}

template dexpCoordinates*[T; N: static[int]; G](
  x: TaggedMatrix[T, N, Algebra[G]]
): untyped {.untyped.} =
  ## φ(ad_x), with coordinates(dexp_x(y)) = dexpCoordinates(x)
  ## coordinates(y): a real matrix of the dimension of the algebra
  phiOne(adjointAction(x))

template dexpInverseCoordinates*[T; N: static[int]; G](
  x: TaggedMatrix[T, N, Algebra[G]]
): untyped {.untyped.} =
  ## φ(ad_x)⁻¹, for the coordinates of dexpInverse
  inverse(phiOne(adjointAction(x)))

{.push noinit.}

func secondTangent[T; N: static[int]; R: Real|Word; K: int|Word](
  x, a, b: Matrix[T, N];
  h: R;
  s: K;
  steps: int
): Matrix[T, N] {.acceleratorInline.} =
  ## e^y - 1 = Σ y^k/k! of y = x/2^s by Horner's rule and r → r (r + 2),
  ## each step differentiated along a, along b, and along both
  when N > largestGeneralExp: {.error: generalExpLimit.}
  let
    y = h*x
    ya = h*a
    yb = h*b
  var
    p = identity(Matrix[T, N])*InverseFactorial[Degree]
    pa = 0.0*a
    pb = 0.0*a
    pab = 0.0*a
  for k in countdown(Degree - 1, 1):
    pab = productOf(ya, pb) + productOf(yb, pa) + productOf(y, pab)
    pa = productOf(ya, p) + productOf(y, pa)
    pb = productOf(yb, p) + productOf(y, pb)
    p = productOf(y, p) + InverseFactorial[k]
  var
    r = productOf(y, p)
    ra = productOf(ya, p) + productOf(y, pa)
    rb = productOf(yb, p) + productOf(y, pb)
    rab = productOf(ya, pb) + productOf(yb, pa) + productOf(y, pab)
  for k in 0..<steps:
    let
      next = r + 2.0
      nrab = productOf(rab, next) + productOf(ra, rb) + productOf(rb, ra) +
        productOf(r, rab)
      nra = productOf(ra, next) + productOf(r, ra)
      nrb = productOf(rb, next) + productOf(r, rb)
      nr = productOf(r, next)
    rab = afterSquaring(k, s, nrab, rab)
    ra = afterSquaring(k, s, nra, ra)
    rb = afterSquaring(k, s, nrb, rb)
    r = afterSquaring(k, s, nr, r)
  rab

func expSecondTangent*[T; N: static[int]; G, H, I](
  x: TaggedMatrix[T, N, G];
  a: TaggedMatrix[T, N, H];
  b: TaggedMatrix[T, N, I]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## ∂²/∂s∂t e^(x + s a + t b) at s = t = 0, a general matrix, symmetric in a
  ## and b; computed in double precision for half precision
  const half = sizeof(wideType(T)) == 4*sizeof(T)
  let
    y = (when half: widen(general(x)) else: general(x))
    n = sqrt(norm2(y))
    s = squarings(n, Theta, MostSquarings)
    h = halvings(s, n)
  when half:
    convertPrecision(Matrix[T, N], secondTangent(
      y, widen(general(a)), widen(general(b)), h, s, largestLane(s)
    ))
  else: secondTangent(y, general(a), general(b), h, s, largestLane(s))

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
    var d = default(Matrix[R, tensorExtent(k)])
    for c in 0..<k:
      let v = coordinates(lieAlgebraProjection(
        general(t[c])*general(m), target
      ))
      for b in 0..<k: d.data[b][c] = v.data[b]
    (f, d, adjointAction(f))

# J by columns. The k × k real matrices of ad_F, D and φ(-ad_F), k = N² - 1,
# take memory that grows as N⁴ and work that grows as N⁶ in each site. For
# matrices of complex numbers, J is formed one column at a time from N × N
# matrices, J e_c = e_c + coordinates(φ(-ad_F)(P(t_c m))), and is the only
# k × k matrix held, factored in place: for the log-Jacobian from 3 × 3, and
# for its tangent and cotangent above 4 × 4. At 3 × 3 and 4 × 4 the columns
# made the log-Jacobian 1.1 to 4.4 times faster than the k × k form, on a
# processor and on a GPU, but its tangent and cotangent 1.6 to 4 times
# slower.

{.push noinit.}

func timesMinusI[T; N: static[int]](f: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## -i f
  for a in 0..<N:
    for b in 0..<N:
      result.data[a][b] = entryOf(T, imOf(f.data[a][b]),
                                  (-1.0)*reOf(f.data[a][b]))

func phiOfAdjoint[T; N: static[int]](
  f: Matrix[T, N]
): (Matrix[T, N], Matrix[T, N]) {.untyped, acceleratorInline.} =
  ## (V, Φ) of an antihermitian f = V diag(iμ) V†: Φ_ab = φ(-i(μ_a - μ_b))
  ## = e^(-iδ) sin δ/δ with δ = (μ_a - μ_b)/2, from the Jacobi eigensystem
  ## of the Hermitian -i f. ad_f scales v_a v_b† by i(μ_a - μ_b), so that
  ## φ(-ad_f)(y) = V (Φ ∘ (V† y V)) V†: the form of Daleckii and Krein for a
  ## function of a normal matrix (Daleckii and Krein, Amer. Math. Soc.
  ## Transl. (2) 47 (1965) 1; Higham, "Functions of Matrices" (SIAM, 2008),
  ## theorem 3.11). Φ is smooth in μ, so equal eigenvalues need no care.
  var
    e = default(Vector[typeof(reOf(f.data[0][0])), N])
    v = default(Matrix[T, N])
    phi = default(Matrix[T, N])
  jacobiEigensystem(timesMinusI(f), e, v, WithVectors)
  for a in 0..<N:
    for b in 0..<N:
      let
        d = 0.5*(e.data[a] - e.data[b])
        s = sinc(d)
      phi.data[a][b] = entryOf(T, s*cos(d), (-1.0)*(s*sin(d)))
  (v, phi)

func phiAction[T; N: static[int]](v, phi, y: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## V (Φ ∘ (V† y V)) V†: φ(-ad_F)(y) for (V, Φ) of phiOfAdjoint, and
  ## φ(ad_F)(y) for Φ transposed
  var z = adjointProductOf(v, productOf(y, v))
  for a in 0..<N:
    for b in 0..<N: z.data[a][b] = phi.data[a][b]*z.data[a][b]
  productAdjointOf(productOf(v, z), v)

func timesGenerator[T; N: static[int]; E; V; R; K: static[int]](
  m: TaggedMatrix[T, N, E];
  target: typedesc[V];
  unit: Vector[R, K]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## P(t_c m) for the unit vector of c
  general(lieAlgebraProjection(
    productOf(general(fromCoordinates(V, unit)), general(m)), V
  ))

func columnsOf[T; N: static[int]; E; V; R; K: static[int]](
  j: var Matrix[R, K];
  m: TaggedMatrix[T, N, E];
  target: typedesc[V];
  v, phi: Matrix[T, N]
) {.untyped, acceleratorInline.} =
  ## J, column by column
  var unit = default(Vector[R, K])
  for c in 0..<K:
    unit.data[c] = constant(R, 1.0)
    let x = coordinates(lieAlgebraProjection(
      phiAction(v, phi, timesGenerator(m, V, unit)), V
    ))
    unit.data[c] = default(R)
    for b in 0..<K: j.data[b][c] = x.data[b]
    j.data[c][c] = j.data[c][c] + constant(R, 1.0)

func factorInPlace[R; K: static[int]](
  j: var Matrix[R, K];
  order: var Vector[R, K]
) {.untyped, acceleratorInline.} =
  ## Gaussian elimination with partial pivoting in place, as `eliminate`
  ## does it: U above the diagonal of j, the multipliers of L below it, and
  ## the rows of the input in their new order
  var
    sign = constant(R, 1.0)
    unused = default(Vector[R, K])
  for i in 0..<K: order.data[i] = constant(R, float64(i))
  eliminate(j, unused, order, sign)

func logAbsDeterminantOf[R; K: static[int]](j: Matrix[R, K]): R {.
  untyped, acceleratorInline
.} =
  ## ln |det J| from the diagonal of its factor
  result = default(R)
  for i in 0..<K: result = result + ln(abs(j.data[i][i]))

func solveFactored[R; K: static[int]](
  j: Matrix[R, K];
  order, b: Vector[R, K]
): Vector[R, K] {.untyped, acceleratorInline.} =
  ## J⁻¹ b from the factor of J: P b, then L, then U
  for i in 0..<K:
    var s = default(R)
    for c in 0..<K:
      s = s + remixChoose(order.data[i] == constant(R, float64(c)),
                          b.data[c], default(R))
    result.data[i] = s
  for i in 0..<K:
    for c in 0..<i:
      result.data[i] = result.data[i] - j.data[i][c]*result.data[c]
  substituteBackward(j, result)

func solveFactoredTransposed[R; K: static[int]](
  j: Matrix[R, K];
  order, b: Vector[R, K]
): Vector[R, K] {.untyped, acceleratorInline.} =
  ## J⁻ᵀ b from the factor of J: Uᵀ, then Lᵀ, then Pᵀ
  var z = b
  for i in 0..<K:
    for c in 0..<i: z.data[i] = z.data[i] - j.data[c][i]*z.data[c]
    z.data[i] = z.data[i]/j.data[i][i]
  for step in 0..<K:
    let i = K - 1 - step
    for c in i + 1..<K: z.data[i] = z.data[i] - j.data[c][i]*z.data[c]
  for c in 0..<K:
    var s = default(R)
    for i in 0..<K:
      s = s + remixChoose(order.data[i] == constant(R, float64(c)),
                          z.data[i], default(R))
    result.data[c] = s

func logJacobianByColumns[T; N: static[int]; E; V; R](
  m: TaggedMatrix[T, N, E];
  target: typedesc[V];
  real: typedesc[R]
): R {.untyped, acceleratorInline.} =
  ## ln |det J|, J formed by columns
  const k = algebraDimension(V)
  let (v, phi) = phiOfAdjoint(general(lieAlgebraProjection(m, V)))
  var
    j = default(Matrix[R, tensorExtent(k)])
    order = default(Vector[R, tensorExtent(k)])
  columnsOf(j, m, V, v, phi)
  factorInPlace(j, order)
  logAbsDeterminantOf(j)

func logJacobianTangentByColumns[T; N: static[int]; E, H; V; R](
  m: TaggedMatrix[T, N, E];
  dm: TaggedMatrix[T, N, H];
  target: typedesc[V];
  real: typedesc[R]
): R {.untyped, acceleratorInline.} =
  ## tr(J⁻¹ dJ) = Σ_c (J⁻¹ dJ e_c)_c, with dJ e_c the coordinates of
  ## dφ(Y_c) + φ(-ad_F)(P(t_c dm)), Y_c = P(t_c m). φ(-ad_F) is dexp at -F,
  ## φ(-ad_F)(Y) = L(-F, Y) e^F with L(x, y) = expTangent(x, y) (Hairer,
  ## Lubich and Wanner, "Geometric Numerical Integration", 2nd ed.
  ## (Springer, 2006), lemma III.4.2), so that along dF = P(dm), dφ(Y) =
  ## S(-F; Y, -dF) e^F + φ(-ad_F)(Y) e^(-F) L(F, dF), with S(x; a, b) =
  ## expSecondTangent(x, a, b), the derivative of L (Al-Mohy and Higham,
  ## SIAM J. Matrix Anal. Appl. 30 (2009) 1639)
  const k = algebraDimension(V)
  let
    x = lieAlgebraProjection(m, V)
    dx = lieAlgebraProjection(dm, V)
    f = general(x)
    (v, phi) = phiOfAdjoint(f)
    e = general(exp(x))
    l = productOf(adj(e), expTangent(x, dx))
  var
    j = default(Matrix[R, tensorExtent(k)])
    order = default(Vector[R, tensorExtent(k)])
    unit = default(Vector[R, tensorExtent(k)])
  columnsOf(j, m, V, v, phi)
  factorInPlace(j, order)
  result = default(R)
  for c in 0..<k:
    unit.data[c] = constant(R, 1.0)
    let
      y = timesGenerator(m, V, unit)
      dphi = productOf(expSecondTangent(-f, y, -general(dx)), e) +
        productOf(phiAction(v, phi, y), l) +
        phiAction(v, phi, timesGenerator(dm, V, unit))
      w = solveFactored(j, order, coordinates(lieAlgebraProjection(dphi, V)))
    result = result + w.data[c]
    unit.data[c] = default(R)

func logJacobianCotangentByColumns[T; N: static[int]; E; V; R](
  m: TaggedMatrix[T, N, E];
  sigma: R;
  target: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## 2 P(Σ_c S(F; G_c e^(-F), Y_c) + L(-F, Σ_c e^F φ(-ad_F)(Y_c)† G_c)) +
  ## 2 Σ_c t_c† φ(ad_F)(G_c), with G_c the algebra element of the
  ## coordinates sigma J⁻ᵀ e_c and Y_c = P(t_c m): the adjoint of the tangent
  ## of logJacobianTangentByColumns (lemma III.4.2 of Hairer, Lubich and
  ## Wanner, and the second derivative of Al-Mohy and Higham, as there),
  ## by the adjoints that the real power series of exp gives,
  ## Re tr(M† L(x, y)) = Re tr(L(x†, M)† y) and Re tr(M† S(x; a, b)) =
  ## Re tr(S(x†; M, a†)† b), and (-ad_F)* = ad_F for an antihermitian F
  const k = algebraDimension(V)
  let
    x = lieAlgebraProjection(m, V)
    f = general(x)
    (v, phi) = phiOfAdjoint(f)
    phiT = transpose(phi)
    e = general(exp(x))
    ei = adj(e)
  var
    j = default(Matrix[R, tensorExtent(k)])
    order = default(Vector[R, tensorExtent(k)])
    unit = default(Vector[R, tensorExtent(k)])
    s = 0.0*f
    q = 0.0*f
    p = 0.0*f
  columnsOf(j, m, V, v, phi)
  factorInPlace(j, order)
  for c in 0..<k:
    unit.data[c] = constant(R, 1.0)
    let
      t = general(fromCoordinates(V, unit))
      y = general(lieAlgebraProjection(productOf(t, general(m)), V))
      g = general(fromCoordinates(V,
        sigma*solveFactoredTransposed(j, order, unit)))
    s = s + expSecondTangent(f, productOf(g, ei), y)
    q = q + productOf(productOf(e, adj(phiAction(v, phi, y))), g)
    p = p + adjointProductOf(t, phiAction(v, phiT, g))
    unit.data[c] = default(R)
  2.0*general(lieAlgebraProjection(s + expTangent(-f, q), V)) + 2.0*p

{.pop.}

template expProjectionLogJacobian*[T; N: static[int]; E; U; G: LieGroup](
  m: TaggedMatrix[T, N, E];
  target: typedesc[TaggedMatrix[U, N, G]]
): untyped {.untyped.} =
  ## ln det J of u → e^(P(m)) u at m = u s, J = 1 + φ(-ad_F) D, for the
  ## fundamental representation of the group of target: a real number of
  ## m's precision and lanes. From 3 × 3, of complex numbers, J is formed by
  ## columns and factored in place; otherwise from the k × k matrices.
  ## J can be ill-conditioned, so that the accuracy of the log-Jacobian and
  ## of its derivatives is about cond₁(J) ε, whatever the method: in tests
  ## of SU(8) at m = u s with a general s, cond₁(J) reaches 10⁷.
  block:
    type V = TaggedMatrix[T, N, G]
    when N > 2 and isComplexType(T):
      logJacobianByColumns(m, V, typeof(reOf(m.data[0][0])))
    else:
      let (f, d, ad) = jacobianParts(m, V)
      logDeterminant(1.0 + phiOne(-ad)*d)

template expProjectionLogJacobianTangent*[T; N: static[int]; E, H; U;
                                          G: LieGroup](
  m: TaggedMatrix[T, N, E];
  dm: TaggedMatrix[T, N, H];
  target: typedesc[TaggedMatrix[U, N, G]]
): untyped {.untyped.} =
  ## The tangent of expProjectionLogJacobian at m along dm: tr(J⁻¹ dJ), by
  ## columns above 4 × 4 of complex numbers
  block:
    type V = TaggedMatrix[T, N, G]
    when N > 4 and isComplexType(T):
      logJacobianTangentByColumns(m, dm, V, typeof(reOf(m.data[0][0])))
    else:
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
  m: TaggedMatrix[T, N, E];
  sigma: R;
  target: typedesc[TaggedMatrix[U, N, G]]
): untyped {.untyped.} =
  ## The cotangent of expProjectionLogJacobian at m of the real number
  ## sigma: the general matrix g with Re tr(g† dm) = sigma tr(J⁻¹ dJ), from
  ## Γ = sigma J⁻ᵀ: 2 Σ_bc (φᵀΓ)_bc t_c† t_b - P(ad*(L_φ(-ad_Fᵀ)[Γ Dᵀ]));
  ## by columns above 4 × 4 of complex numbers
  block:
    type V = TaggedMatrix[T, N, G]
    when N > 4 and isComplexType(T):
      logJacobianCotangentByColumns(m, sigma, V)
    else:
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
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of dexp at a site of type m
  expTangentFlops(m, squarings) + expFlops(m, squarings) +
    matrixProductFlops(N, isComplexType(T))

template dexpInverseFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0;
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false
): int {.untyped.} =
  ## Real floating-point operations of dexpInverse at a site of type m
  expFlops(m, squarings) + matrixProductFlops(N, isComplexType(T)) +
    logTangentFlops(typeof(exp(default(TaggedMatrix[T, N, G]))),
      roots, iterations,
                    moved)

template dexpCoordinatesFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of dexpCoordinates at a site of type m,
  ## of an algebra
  adjointActionFlops(m) +
    phiOneFlops(algebraDimension(m), squarings, false, false)

template dexpInverseCoordinatesFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of dexpInverseCoordinates at a site of
  ## type m, of an algebra
  dexpCoordinatesFlops(m, squarings) +
    inverseFlops(algebraDimension(m), false) +
    2*algebraDimension(m)*algebraDimension(m)

template expSecondTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expSecondTangent at a site of type m
  secondTangentFlops(N, squarings, isComplexType(T))

template jacobianPartsFlops[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## F = P(m), the k columns of D and ad_F, for m of the group G
  lieAlgebraProjectionFlops(Matrix[T, N], m) +
    algebraDimension(m)*(matrixProductFlops(N, isComplexType(T)) +
      lieAlgebraProjectionFlops(Matrix[T, N], m) +
      coordinatesFlops(TaggedMatrix[T, N, Algebra[G]])) +
    adjointActionFlops(TaggedMatrix[T, N, Algebra[G]])

func phiActionFlops(n: int): int =
  ## phiAction of n by n complex matrices
  4*matrixProductFlops(n, true) + n*n*multiplyFlops(true)

func solveFactoredFlops(k: int): int =
  ## solveFactored or solveFactoredTransposed of a k by k real factor
  k*k + triangularSolveFlops(k, 1, true, false) +
    triangularSolveFlops(k, 1, false, false)

template timesGeneratorFlops[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## P(t_c m) from the unit vector of c
  fromCoordinatesFlops(TaggedMatrix[T, N, Algebra[G]]) +
    matrixProductFlops(N, true) + lieAlgebraProjectionFlops(Matrix[T, N], m)

template byColumnsFlops[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## F = P(m), (V, Φ) of phiOfAdjoint, J by columns and its factor
  lieAlgebraProjectionFlops(Matrix[T, N], m) +
    jacobiEigensystemFlops(N, true, true) + 7*N*N +
    algebraDimension(m)*(timesGeneratorFlops(m) + phiActionFlops(N) +
      lieAlgebraProjectionFlops(Matrix[T, N], m) +
      coordinatesFlops(TaggedMatrix[T, N, Algebra[G]]) + 1) +
    luFlops(algebraDimension(m), false) +
    triangularSolveFlops(algebraDimension(m), 1, true, false)

template expProjectionLogJacobianFlops*[T; N: static[int]; G](
  target: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expProjectionLogJacobian(m, target),
  ## m general, with the squarings of φ(-ad_F); by columns, for matrices
  ## of complex numbers from 3 × 3, with none
  when N > 2 and isComplexType(T):
    byColumnsFlops(target) + 2*algebraDimension(target)
  else:
    jacobianPartsFlops(target) +
      phiOneFlops(algebraDimension(target), squarings, false, false) +
      matrixProductFlops(algebraDimension(target), false) +
      algebraDimension(target) +
      algebraDimension(target)*algebraDimension(target) + 4 +
      determinantFlops(algebraDimension(target), false)

template expProjectionLogJacobianTangentFlops*[T; N: static[int]; G](
  target: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expProjectionLogJacobianTangent, with
  ## the squarings of φ(-ad_F), or by columns those of e^F
  when N > 4 and isComplexType(T):
    byColumnsFlops(target) + lieAlgebraProjectionFlops(Matrix[T, N], target) +
      expFlops(TaggedMatrix[T, N, Algebra[G]], squarings) +
      expTangentFlops(TaggedMatrix[T, N, Algebra[G]], squarings) +
      matrixProductFlops(N, true) +
      algebraDimension(target)*(2*timesGeneratorFlops(target) +
        secondTangentFlops(N, squarings, true) +
        2*matrixProductFlops(N, true) + 2*phiActionFlops(N) +
        2*N*N*addFlops(true) + lieAlgebraProjectionFlops(Matrix[T, N], target) +
        coordinatesFlops(TaggedMatrix[T, N, Algebra[G]]) +
        solveFactoredFlops(algebraDimension(target)) + 1)
  else:
    jacobianPartsFlops(target) +
      lieAlgebraProjectionFlops(Matrix[T, N], target) +
      adjointActionTangentFlops(TaggedMatrix[T, N, Algebra[G]]) +
      phiOneFlops(algebraDimension(target), squarings, false, true) +
      algebraDimension(target)*(matrixProductFlops(N, isComplexType(T)) +
        lieAlgebraProjectionFlops(Matrix[T, N], target) +
        coordinatesFlops(TaggedMatrix[T, N, Algebra[G]])) +
      3*matrixProductFlops(algebraDimension(target), false) +
      2*algebraDimension(target)*algebraDimension(target) +
      2*algebraDimension(target) +
      inverseFlops(algebraDimension(target), false) +
      2*algebraDimension(target)*algebraDimension(target)

template expProjectionLogJacobianCotangentFlops*[T; N: static[int]; G](
  target: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expProjectionLogJacobianCotangent,
  ## with the squarings of φ(-ad_F), or by columns those of e^F
  when N > 4 and isComplexType(T):
    byColumnsFlops(target) +
      expFlops(TaggedMatrix[T, N, Algebra[G]], squarings) +
      expTangentFlops(TaggedMatrix[T, N, Algebra[G]], squarings) +
      lieAlgebraProjectionFlops(Matrix[T, N], target) +
      2*N*N*realTimesFlops(true) + 2*N*N*addFlops(true) +
      algebraDimension(target)*(timesGeneratorFlops(target) +
        solveFactoredFlops(algebraDimension(target)) +
        algebraDimension(target) +
        fromCoordinatesFlops(TaggedMatrix[T, N, Algebra[G]]) +
        secondTangentFlops(N, squarings, true) +
        4*matrixProductFlops(N, true) + 2*phiActionFlops(N) +
        3*N*N*addFlops(true))
  else:
    jacobianPartsFlops(target) +
      phiOneFlops(algebraDimension(target), squarings, false, false) +
      phiOneFlops(algebraDimension(target), squarings, false, true) +
      3*matrixProductFlops(algebraDimension(target), false) +
      algebraDimension(target) +
      3*algebraDimension(target)*algebraDimension(target) +
      inverseFlops(algebraDimension(target), false) +
      adjointActionCotangentFlops(TaggedMatrix[T, N, Algebra[G]]) +
      lieAlgebraProjectionFlops(Matrix[T, N], target) +
      algebraDimension(target)*algebraDimension(target)*(
        matrixProductFlops(N, isComplexType(T)) +
        N*N*(realTimesFlops(isComplexType(T)) +
          addFlops(isComplexType(T))) + 1)
