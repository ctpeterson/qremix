#[
file: src/qremix/linalg/polar.nim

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

## The polar decomposition m = w h of site matrices, w unitary and h
## Hermitian positive semidefinite, with the tangent and cotangent of w, as
## the unitary projection of HISQ smearing needs, with its force filter.
## The design follows Grid-HISQ's MatrixMath and UnitaryProjection
## (https://github.com/ctpeterson/Grid-HISQ), which follow QEX
## (https://github.com/jcosborn/qex): up to N = 3, w = m (m†m)^(-1/2) by the
## Cayley-Hamilton theorem, checked at every site, and the sites that fail
## the checks, or larger N, by the singular value decomposition. Grid-HISQ
## is a fork of Grid (https://github.com/paboyle/Grid); see ATTRIBUTION.md.
##
##   let w = polar(m)                       # unitary, nearest to m
##   let d = polarDecomposition(m)          # m = d.unitary d.positive
##   let f = polarCotangent(m, g)           # the force through w
##   let ff = polarCotangent(m, g, ForceFilter(cutoff: 5e-5))
##
## Everything is computed in double precision. The derivatives of w are
## singular where m is: there the force filter keeps them finite. Per site,
## the Cayley-Hamilton w is about 2 (N = 2) and 4 (N = 3) times faster than
## the singular value decomposition on a CPU and 2 and 1.3 to 1.6 times on
## a GPU, and its cotangent for N = 3 about 1.5 and 1.4 times faster.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/inverses
import qremix/linalg/eigensystems
import qremix/linalg/hermitian

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  PolarDecomposition*[T; N: static[int]] = object
    ## m = unitary positive, with unitary unitary and positive Hermitian
    ## positive semidefinite
    unitary*: Matrix[T, N]
    positive*: Matrix[T, N]

  ForceFilter* = object
    ## The force filter of HISQ (Bazavov et al., Phys. Rev. D 82 (2010)
    ## 074501, eqs. (B12) and (C23)): where the smallest eigenvalue of m†m
    ## is below cutoff, the derivative of the unitary projection takes
    ## m†m + cutoff in its place. MILC and Grid-HISQ take cutoff = 5·10⁻⁵.
    cutoff*: float64

const
  eigenvalueTolerance = 1e-8
    ## Relative agreement of the product of the eigenvalues of m†m with
    ## |det m|², as Grid-HISQ's checkEigs and step 2 of the force of Bazavov
    ## et al., Phys. Rev. D 82 (2010) 074501, appendix C, before eq. (C22)
  polarTolerance = 1e-12
    ## Of the unitarity, hermiticity and positivity checks, as Grid-HISQ's
    ## isPolar
  closeness = 4.0*1.4901161193847656e-8
    ## 4 √ε in double precision: how near the force filter's shift an
    ## eigenvalue must be for rounding to decide whether the filter applies

{.push noinit.}

# Checks

template eigenvaluesAgree*[T; N: static[int]; R](
  e: Vector[R, N];
  a: Matrix[T, N];
  delta: R
): untyped {.untyped.} =
  ## Whether the eigenvalues e of a†a, ascending, can be trusted for the
  ## Cayley-Hamilton projection: all positive, with a product that agrees
  ## with |det a|² to 10⁻⁸, and, for a force filter of the shift delta > 0,
  ## not so near delta that rounding decides whether it applies (as
  ## Grid-HISQ's checkEigs)
  block:
    let det2 = norm2(determinantOf(a))
    var product = e.data[0]

    for i in 1..<N: product = product*e.data[i]

    let
      close = abs(e.data[0] - delta) <=
              closeness*abs(e.data[N - 1])
      filtered = delta > 0.0

    e.data[0] > 0.0 and det2 > 0.0 and
      abs(product - det2) <= eigenvalueTolerance*det2 and
      not (filtered and close)

template isPolar*[T; N: static[int]](a, w: Matrix[T, N]): untyped {.
  untyped
.} =
  ## Whether w is unitary and w†a Hermitian positive semidefinite, to
  ## 10⁻¹², by its diagonal, the diagonal of its adjugate and its
  ## determinant (as Grid-HISQ's isPolar)
  block:
    let
      t = polarTolerance
      gramError = norm2(adj(w)*w - identity(Matrix[T, N]))
      p = adj(w)*a
      asymmetry = norm2(p - adj(p))
      h = hermitianPart(p)
      adjugate = adjugateOf(h)
    var ok = gramError <= t*t and asymmetry <= (t*t)*norm2(a) and
             realComponent(determinantOf(h)) >= -t

    for i in 0..<N:
      ok = ok and realComponent(h.data[i][i]) >= -t and
           realComponent(adjugate.data[i][i]) >= -t
    ok

# The unitary factor

func polarUnitaryGeneral*[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## w = u v† from the singular value decomposition a = u s v†, in the
  ## working precision of a (Higham, "Functions of Matrices" (2008),
  ## theorem 8.1)
  var
    u, v = a
    s = default(Vector[typeof(realComponent(a.data[0][0])), N])

  oneSidedJacobi(a, u, s, v, WithVectors)
  productAdjointOf(u, v)

func polarUnitaryOf*[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The unitary factor of x in its working precision: by Cayley-Hamilton
  ## up to N = 3 where eigenvaluesAgree and isPolar hold, and by the
  ## singular value decomposition at other sites and for larger N
  let
    scale = scaleOf(x)
    a = x*inv(scale)

  when N <= 3:
    let q = adj(a)*a
    var e = default(Vector[typeof(scale), N])

    hermitianEigenvalues(q, e)
    result = a*cayleyHamiltonInverseSqrt(q, e)

    let ok = eigenvaluesAgree(e, a, realConstant(T, 0.0)) and isPolar(a, result)

    fallBack(ok, result, polarUnitaryGeneral, a)
  else: result = polarUnitaryGeneral(a)

# Derivatives. With a = m/scale, z = (a†a + δ)^(-1/2), h = (a†a + δ)^(1/2)
# and L_h(x) = h x + x h, the cotangent of w = a z for the cotangent g of w
# is f = (g z - a L_h⁻¹(z (a†g + g†a) z))/scale and the tangent along dm is
# (dm z - a z L_h⁻¹(dm†a + a†dm) z)/scale. δ = 0 gives the exact derivative,
# and the force filter takes δ = cutoff/scale² where the smallest eigenvalue
# of a†a is below it (Bazavov et al., Phys. Rev. D 82 (2010) 074501, eqs.
# (B12) and (C23)).

func shiftOf[R](smallest, delta: R): R {.untyped, acceleratorInline.} =
  remixChoose(smallest < delta, delta, realConstant(R, 0.0))

func polarDerivativeClosed*[T; N: static[int]; R; M; V](
  a, d: Matrix[T, N];
  delta: R;
  ok: var M;
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## With WithVectors, the tangent of the unitary factor of the scaled a
  ## along d, and otherwise its cotangent for the cotangent d, times the
  ## scale, for N ≤ 3 by Cayley-Hamilton and the closed Sylvester solution
  ## (Grid-HISQ's polarDerivCayleyHamilton); ok is false where the checks
  ## fail
  let q0 = adj(a)*a
  var e = default(Vector[R, N])

  hermitianEigenvalues(q0, e)
  ok = eigenvaluesAgree(e, a, delta)

  let shift = shiftOf(e.data[0], delta)

  for i in 0..<N: e.data[i] = e.data[i] + shift

  let
    q = q0 + element(T, shift)
    h = cayleyHamiltonSqrt(q, e)
    adjugate = adjugateOf(h)
    z = adjugate*inv(realComponent(determinantOf(h)))
  var solved = ok

  when V is WithVectors:
    let x = sylvesterClosed(h, adj(d)*a + adj(a)*d, solved)

    result = d*z - a*(z*x*z)
  else:
    let
      c = adj(a)*d
      x = sylvesterClosed(h, z*(c + adj(c))*z, solved)

    result = d*z - a*x
  ok = ok and solved and isFinite(result)

func polarDerivativeGeneral*[T; N: static[int]; R; V](
  a, d: Matrix[T, N];
  delta: R;
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## polarDerivativeClosed for any N and every site, from the singular
  ## value decomposition a = u s v†: h = v (s² + δ)^(1/2) v†, and L_h is
  ## inverted in the eigenbasis v of h (Grid-HISQ's polarDeriv)
  var
    u, v = a
    s = default(Vector[R, N])

  oneSidedJacobi(a, u, s, v, WithVectors)

  let shift = shiftOf(s.data[N - 1]*s.data[N - 1], delta)
  var hs, zs = s

  for i in 0..<N:
    hs.data[i] = sqrt(s.data[i]*s.data[i] + shift)
    zs.data[i] = inv(hs.data[i])

  let z = fromEigensystem(v, zs)
  var c = default(Matrix[T, N])

  when V is WithVectors: c = adjointProductOf(d, a) + adjointProductOf(a, d)
  else:
    let b = adjointProductOf(a, d)

    c = productOf(productOf(z, b + adj(b)), z)

  var y = productOf(adjointProductOf(v, c), v)

  for i in 0..<N:
    for j in 0..<N: y.data[i][j] = y.data[i][j]*inv(hs.data[i] + hs.data[j])

  let x = productAdjointOf(productOf(v, y), v)

  when V is WithVectors:
    productOf(d, z) - productOf(a, productOf(productOf(z, x), z))
  else: productOf(d, z) - productOf(a, x)

func polarCotangentGeneralOf[T; N: static[int]; R](
  a, d: Matrix[T, N];
  delta: R
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarDerivativeGeneral(a, d, delta, WithoutVectors)

func polarTangentGeneralOf[T; N: static[int]; R](
  a, d: Matrix[T, N];
  delta: R
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarDerivativeGeneral(a, d, delta, WithVectors)

func polarDerivativeOf*[T; N: static[int]; V](
  x, d: Matrix[T, N];
  cutoff: float64;
  direction: typedesc[V]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent (WithVectors) or cotangent of the unitary factor of x, in
  ## its working precision, with a force filter of that cutoff where it is
  ## positive
  let
    scale = max(scaleOf(x), sqrt(realConstant(T, cutoff)))
    a = x*inv(scale)
    delta = (cutoff*inv(scale))*inv(scale)

  when N <= 3:
    var ok = allLanes(scale, true)

    result = polarDerivativeClosed(a, d, delta, ok, V)
    when V is WithVectors:
      fallBack(ok, result, polarTangentGeneralOf, a, d, delta)
    else: fallBack(ok, result, polarCotangentGeneralOf, a, d, delta)
  else: result = polarDerivativeGeneral(a, d, delta, V)
  result = result*inv(scale)

# Public functions

func polar*[T; N: static[int]; G](m: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The unitary factor w = m (m†m)^(-1/2) of the polar decomposition m = w
  ## h, the unitary matrix nearest to m in the Frobenius norm (Higham,
  ## "Functions of Matrices" (2008), theorem 8.4), orthogonal for real m.
  ## Up to N = 3 by the Cayley-Hamilton theorem (Hasenfratz, Hoffmann and
  ## Schaefer, JHEP 05 (2007) 029; Bazavov et al., Phys. Rev. D 82 (2010)
  ## 074501, appendix C), as Grid-HISQ's polar: the eigenvalues of m†m in
  ## closed form, checked against |det m|² as step 2 there does, and w checked
  ## for unitarity and w†m for positivity to 10⁻¹². Sites that fail, and
  ## larger N, take the singular value decomposition m = u s v†, w = u v†,
  ## by one-sided Jacobi rotations (Hestenes, J. SIAM 6 (1958) 51). In
  ## double precision. For singular m, w is one of the nearest unitary
  ## matrices; for m of a group, w = m.
  when G is LieGroup: general(m)
  else:
    convertPrecision(Matrix[T, N], polarUnitaryOf(general(widen(m))))

func polarDecomposition*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): PolarDecomposition[T, N] {.untyped, acceleratorInline.} =
  ## m = unitary positive, with unitary = polar(m) and positive = the
  ## Hermitian part of unitary† m, which is (m†m)^(1/2)
  let
    x = general(widen(m))
    w = polarUnitaryOf(x)

  result.unitary = convertPrecision(Matrix[T, N], w)
  result.positive = convertPrecision(Matrix[T, N],
                                     hermitianPart(adjointProductOf(w, x)))

func polarTangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of polar at m along dm: dm z - w z L_h⁻¹(dm†m + m†dm) z
  ## with z = h⁻¹ and L_h(x) = h x + x h, the exact derivative of m (m†m)^(-1/2)
  ## (Hasenfratz, Hoffmann and Schaefer, JHEP 05 (2007) 029; as Grid-HISQ's
  ## polarDeriv). Up to N = 3 the eigenvalues, h, z and the Sylvester
  ## solution are closed forms, checked as in polar, with the singular value
  ## decomposition elsewhere. For m of a group, (dm - m dm† m)/2. Singular
  ## where m is.
  when G is LieGroup:
    let
      u = general(m)
      d = general(dm)

    (d - productOf(productAdjointOf(u, d), u))*0.5
  else:
    convertPrecision(Matrix[T, N],
                     polarDerivativeOf(general(widen(m)), general(widen(dm)),
                                       0.0, WithVectors))

func polarTangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[T, N, H];
  filter: ForceFilter
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of polar with the force filter: m†m + cutoff in place of
  ## m†m where the smallest eigenvalue of m†m is below the cutoff
  ## (Bazavov et al., Phys. Rev. D 82 (2010) 074501, eqs. (B12) and (C23))
  convertPrecision(Matrix[T, N],
                   polarDerivativeOf(general(widen(m)), general(widen(dm)),
                                     filter.cutoff, WithVectors))

func polarCotangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of polar at m for the cotangent g of its value, under Re
  ## tr(a† b): g z - m L_h⁻¹(z (m†g + g†m) z) with z = (m†m)^(-1/2), h =
  ## (m†m)^(1/2) and L_h(x) = h x + x h, which is the force of the unitary
  ## projection in HISQ smearing (Grid-HISQ's polarDerivCayleyHamilton;
  ## Follana et al., Phys. Rev. D 75 (2007) 054502, eqs. (42)-(43); Bazavov
  ## et al., Phys. Rev. D 82 (2010) 074501, appendix C). Computed as
  ## polarTangent is. For m of a group, (g - m g† m)/2.
  when G is LieGroup:
    let
      u = general(m)
      c = general(g)

    (c - productOf(productAdjointOf(u, c), u))*0.5
  else:
    convertPrecision(Matrix[T, N],
                     polarDerivativeOf(general(widen(m)), general(widen(g)),
                                       0.0, WithoutVectors))

func polarCotangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H];
  filter: ForceFilter
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of polar with the force filter of HISQ (Bazavov et al.,
  ## Phys. Rev. D 82 (2010) 074501, eqs. (B12) and (C23)): m†m + cutoff in
  ## place of m†m in z and h where the smallest eigenvalue of m†m is below
  ## the cutoff, as MILC and Grid-HISQ apply it. The value w is not
  ## filtered.
  convertPrecision(Matrix[T, N],
                   polarDerivativeOf(general(widen(m)), general(widen(g)),
                                     filter.cutoff, WithoutVectors))

template forceFilterApplies*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G];
  filter: ForceFilter
): untyped {.untyped.} =
  ## Whether the force filter shifts m†m at the site: bool for one site and
  ## Word[bool, L] for a word, as comparisons give
  block:
    let e = eigenvalues(gram(m))

    e.data[0] < filter.cutoff

{.pop.}

# Operation counts, of the paths that sites take unless a check fails

func isPolarFlops*(n: int; complex: bool): int =
  ## The checks of isPolar
  2*matrixProductFlops(n, complex) + 3*n*n*addFlops(complex) +
    3*n*n*modulusSquaredFlops(complex) + n*n*realTimesFlops(complex) +
    adjugateFlops(n, complex) + determinantFlops(n, complex) + 3

func eigenvaluesAgreeFlops*(n: int; complex: bool): int =
  ## The checks of eigenvaluesAgree
  determinantFlops(n, complex) + modulusSquaredFlops(complex) + n + 6

func polarFlops*(n: int; complex: bool): int =
  ## The unitary factor of an n by n matrix
  let p = matrixProductFlops(n, complex)

  if n <= 3:
    1 + n*n*realTimesFlops(complex) + p +
      hermitianEigenvaluesFlops(n, complex) +
      cayleyHamiltonInverseSqrtFlops(n, complex) + p +
      eigenvaluesAgreeFlops(n, complex) + isPolarFlops(n, complex)
  else:
    1 + n*n*realTimesFlops(complex) + oneSidedJacobiFlops(n, complex, true) + p

func polarDerivativeFlops*(n: int; complex: bool): int =
  ## The tangent or cotangent of the unitary factor, with or without the
  ## force filter
  let p = matrixProductFlops(n, complex)

  if n <= 3:
    3 + n*n*realTimesFlops(complex) + p +
      hermitianEigenvaluesFlops(n, complex) +
      eigenvaluesAgreeFlops(n, complex) + 2*n +
      cayleyHamiltonSqrtFlops(n, complex) + adjugateFlops(n, complex) +
      determinantFlops(n, complex) + 1 + n*n*realTimesFlops(complex) +
      4*p + 2*n*n*addFlops(complex) + sylvesterClosedFlops(n, complex) +
      n*n*realTimesFlops(complex)
  else:
    3 + n*n*realTimesFlops(complex) + oneSidedJacobiFlops(n, complex, true) +
      4*n + fromEigensystemFlops(n, complex) + 8*p +
      n*n*(2 + realTimesFlops(complex) + addFlops(complex)) +
      n*n*realTimesFlops(complex)

template polarFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of polar for one site of type m
  when G is LieGroup: 0
  else: polarFlops(N, isComplexType(T))

template polarDecompositionFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  polarFlops(N, isComplexType(T)) + matrixProductFlops(N, isComplexType(T)) +
    N*N*(addFlops(isComplexType(T)) + realTimesFlops(isComplexType(T)))

template polarTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Also of polarCotangent, and of both with a force filter
  when G is LieGroup:
    2*matrixProductFlops(N, isComplexType(T)) +
      N*N*(addFlops(isComplexType(T)) + realTimesFlops(isComplexType(T)))
  else: polarDerivativeFlops(N, isComplexType(T))

template polarCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  polarTangentFlops(m)
