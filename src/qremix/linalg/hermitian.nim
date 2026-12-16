#[
file: src/qremix/linalg/hermitian.nim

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

## Functions of Hermitian site matrices through their eigensystems, with
## tangents and cotangents by the Daleckii-Krein formula: square roots,
## inverse square roots, real powers, logarithms and exponentials, and any
## other function of the real numbers given as a spectral function. Up to
## N = 3 the square root and inverse square root are polynomials in the
## matrix by the Cayley-Hamilton theorem, as Grid-HISQ's MatrixMath
## (https://github.com/ctpeterson/Grid-HISQ) computes them for its unitary
## projection, with the sites where they lose accuracy computed from the
## eigensystem instead, about 2.8 times faster per site on a CPU and 2.3
## to 2.6 times on a GPU. Grid-HISQ is a fork of Grid
## (https://github.com/paboyle/Grid); see ATTRIBUTION.md.
##
## Only the Hermitian part (h + h†)/2 of h is read, the results are General
## Hermitian matrices, and everything is computed in double precision.
##
##   let s = hermitianSqrt(h)              # s s = h for h ≥ 0
##   let ds = hermitianSqrtTangent(h, dh)
##   let f = hermitianFunction(h, Power(exponent: 0.25))
##
## A spectral function is any object f for which value(f, x), slope(f, x)
## and dividedDifference(f, x, y) are defined for real site numbers x and
## y (Real[P] or Word[Real[P], L]): f(x), f'(x) and (f(x) - f(y))/(x - y),
## which has to equal slope(f, x) where x = y.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/inverses
import qremix/linalg/eigensystems

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  SquareRoot* = object
    ## √x, for x ≥ 0
  InverseSquareRoot* = object
    ## 1/√x, for x > 0
  Power* = object
    ## x^exponent, for x ≥ 0
    exponent*: float64
  Logarithm* = object
    ## ln x, for x > 0
  Exponential* = object
    ## e^x

const
  backwardTolerance = 1e-12
    ## Of the checks of the closed forms, as Grid-HISQ's isPolar

{.push noinit.}

# The spectral functions. Their divided differences are written so that
# nothing cancels: through √x + √y, or through ln1p and expm1 of the ratio
# r = (min - max)/max, which is in [-1, 0].

func value*[R](f: SquareRoot; x: R): R {.untyped, acceleratorInline.} = sqrt(x)

func slope*[R](
  f: SquareRoot;
  x: R
): R {.untyped, acceleratorInline.} = 0.5*rsqrt(x)

func dividedDifference*[R](
  f: SquareRoot;
  x, y: R
): R {.untyped, acceleratorInline.} =
  inv(sqrt(x) + sqrt(y))

func value*[R](
  f: InverseSquareRoot;
  x: R
): R {.untyped, acceleratorInline.} = rsqrt(x)

func slope*[R](f: InverseSquareRoot; x: R): R {.untyped, acceleratorInline.} =
  -0.5*rsqrt(x)*inv(x)

func dividedDifference*[R](
  f: InverseSquareRoot;
  x, y: R
): R {.untyped, acceleratorInline.} =
  -(rsqrt(x)*rsqrt(y))*inv(sqrt(x) + sqrt(y))

func value*[R](
  f: Power;
  x: R
): R {.untyped, acceleratorInline.} = exp(f.exponent*ln(x))

func slope*[R](f: Power; x: R): R {.untyped, acceleratorInline.} =
  f.exponent*exp((f.exponent - 1.0)*ln(x))

func dividedDifference*[R](
  f: Power;
  x, y: R
): R {.untyped, acceleratorInline.} =
  let
    base = max(x, y)
    r = (min(x, y) - base)/base
    ratio = expm1(f.exponent*ln1p(r))/r

  remixChoose(r == 0.0 or not (base > 0.0), slope(f, base),
              exp((f.exponent - 1.0)*ln(base))*ratio)

func value*[R](f: Logarithm; x: R): R {.untyped, acceleratorInline.} = ln(x)

func slope*[R](f: Logarithm; x: R): R {.untyped, acceleratorInline.} = inv(x)

func dividedDifference*[R](
  f: Logarithm;
  x, y: R
): R {.untyped, acceleratorInline.} =
  let
    base = max(x, y)
    r = (min(x, y) - base)/base

  remixChoose(r == 0.0 or not (base > 0.0), inv(base), ln1p(r)/(base*r))

func value*[R](f: Exponential; x: R): R {.untyped, acceleratorInline.} = exp(x)

func slope*[R](f: Exponential; x: R): R {.untyped, acceleratorInline.} = exp(x)

func dividedDifference*[R](
  f: Exponential;
  x, y: R
): R {.untyped, acceleratorInline.} =
  let
    base = max(x, y)
    r = min(x, y) - base

  exp(base)*remixChoose(r == 0.0, realConstant(R, 1.0), expm1(r)/r)

# Through the eigensystem

func roundedToZero[R; N: static[int]](
  e: var Vector[R, N];
  epsilon: float64
) {.untyped, acceleratorInline.} =
  # Eigenvalues below zero by no more than rounding, 16 N epsilon times the
  # largest for the epsilon of the precision the matrix came in, are zero:
  # for √x, ln x and x^p they would be NaN, and for any function continuous
  # at zero the change is within rounding
  var largest = abs(e.data[0])

  for i in 1..<N: largest = max(largest, abs(e.data[i]))

  let limit = (16.0*float64(N)*epsilon)*largest

  for i in 0..<N:
    e.data[i] = remixChoose(e.data[i] < 0.0 and -limit <= e.data[i],
                            realConstant(R, 0.0), e.data[i])

func fromEigensystem*[T; N: static[int]; R](
  v: Matrix[T, N];
  d: Vector[R, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## v diag(d) v†, exactly Hermitian
  for i in 0..<N:
    for j in i..<N:
      var s = default(T)

      for k in 0..<N:
        s = s + (d.data[k]*v.data[i][k])*conj(v.data[j][k])
      if i == j: result.data[i][i] = element(T, realComponent(s))
      else:
        result.data[i][j] = s
        result.data[j][i] = conj(s)

func spectralValue[T; N: static[int]; F](
  h: Matrix[T, N];
  f: F;
  epsilon: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  var
    e = default(Vector[typeof(realComponent(h.data[0][0])), N])
    v = default(Matrix[T, N])

  jacobiEigensystem(h, e, v, WithVectors)
  roundedToZero(e, epsilon)
  for i in 0..<N: e.data[i] = value(f, e.data[i])
  fromEigensystem(v, e)

func spectralTangent[T; N: static[int]; F](
  h: Matrix[T, N];
  dh: Matrix[T, N];
  f: F;
  epsilon: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  # The Daleckii-Krein formula: v (Γ ∘ (v† dh v)) v†, with Γ the divided
  # differences of f between the eigenvalues
  var
    e = default(Vector[typeof(realComponent(h.data[0][0])), N])
    v = default(Matrix[T, N])

  jacobiEigensystem(h, e, v, WithVectors)
  roundedToZero(e, epsilon)

  var y = productOf(adjointProductOf(v, dh), v)

  for i in 0..<N:
    for j in 0..<N:
      let gamma =
        if i == j: slope(f, e.data[i])
        else: dividedDifference(f, e.data[i], e.data[j])

      y.data[i][j] = gamma*y.data[i][j]
  productAdjointOf(productOf(v, y), v)

func hermitianFunction*[T; N: static[int]; G; F](
  h: TaggedMatrix[T, N, G];
  f: F
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## f(h) = v diag(f(λ)) v† for the eigensystem λ, v of the Hermitian part
  ## of h (Higham, "Functions of Matrices" (2008), section 1.2), from cyclic
  ## Jacobi rotations in double precision. Eigenvalues below zero by no more
  ## than the rounding of h's own precision count as zero for functions
  ## defined on [0, ∞).
  convertPrecision(Matrix[T, N],
                   spectralValue(hermitianPart(general(widen(h))), f,
                                 epsilonOf(T)))

func hermitianFunctionTangent*[T; N: static[int]; G, H; F](
  h: TaggedMatrix[T, N, G];
  dh: TaggedMatrix[T, N, H];
  f: F
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of hermitianFunction at h along the Hermitian part of dh:
  ## v (Γ ∘ (v† dh v)) v† with Γ_ij the divided difference of f between λ_i
  ## and λ_j, f'(λ_i) where they are equal (Daleckii and Krein, Amer. Math.
  ## Soc. Transl. (2) 47 (1965) 1; Bhatia, "Matrix Analysis" (1997), theorem
  ## V.3.3). Divided differences are taken without cancellation, so nearly
  ## degenerate eigenvalues are as accurate as distinct ones.
  convertPrecision(Matrix[T, N],
                   spectralTangent(hermitianPart(general(widen(h))),
                                   hermitianPart(general(widen(dh))), f,
                                   epsilonOf(T)))

func hermitianFunctionCotangent*[T; N: static[int]; G, H; F](
  h: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H];
  f: F
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of hermitianFunction at h for the cotangent g of its
  ## value, under Re tr(a† b): the same map as the tangent, applied to the
  ## Hermitian part of g, since Γ is real and symmetric
  hermitianFunctionTangent(h, g, f)

# Square roots and inverse square roots by Cayley-Hamilton, for N ≤ 3

func cayleyHamiltonSqrt*[T; N: static[int]; R](
  q: Matrix[T, N];
  e: Vector[R, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## √q for a positive semidefinite q with N ≤ 3 and its eigenvalues e, as
  ## the polynomial in q of the Cayley-Hamilton theorem, in the manner of
  ## the inverse square root of Hasenfratz, Hoffmann and Schaefer (JHEP 05
  ## (2007) 029; Bazavov et al., Phys. Rev. D 82 (2010) 074501, appendix C),
  ## as Grid-HISQ's hermSqrt:
  ## √q = (r0 r1 + q)/(r0 + r1) for N = 2 and (u w + (u² - v) q - q²)/((r0
  ## + r1)(r0 + r2)(r1 + r2)) for N = 3, with r = √e and u, v, w their
  ## elementary symmetric polynomials. Undefined where two eigenvalues are
  ## zero.
  when N == 1: result.data[0][0] = element(T, sqrt(e.data[0]))
  elif N == 2:
    let
      r0 = sqrt(e.data[0])
      r1 = sqrt(e.data[1])

    result = (q + element(T, r0*r1))*inv(r0 + r1)
  elif N == 3:
    let
      r0 = sqrt(e.data[0])
      r1 = sqrt(e.data[1])
      r2 = sqrt(e.data[2])
      u = r0 + r1 + r2
      v = r0*r1 + r0*r2 + r1*r2
      w = r0*r1*r2
      d = inv((r0 + r1)*(r0 + r2)*(r1 + r2))

    result = ((u*u - v)*d)*q - d*(q*q)
    for i in 0..<3:
      result.data[i][i] = result.data[i][i] + element(T, u*w*d)
  else: {.error: "closed forms are for N ≤ 3".}

func cayleyHamiltonInverseSqrt*[T; N: static[int]; R](
  q: Matrix[T, N];
  e: Vector[R, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## 1/√q for a positive definite q with N ≤ 3 and its eigenvalues e, as
  ## the polynomial f0 + f1 q + f2 q² of the Cayley-Hamilton theorem
  ## (Hasenfratz, Hoffmann and Schaefer, JHEP 05 (2007) 029; Bazavov et al.,
  ## Phys. Rev. D 82 (2010) 074501, eqs. (C1)-(C8); as Grid-HISQ's
  ## hermInvSqrt)
  when N == 1: result.data[0][0] = element(T, rsqrt(e.data[0]))
  elif N == 2:
    let
      r0 = sqrt(e.data[0])
      r1 = sqrt(e.data[1])
      d = inv(r0*r1*(r0 + r1))

    result = -d*q
    for i in 0..<2:
      result.data[i][i] =
        result.data[i][i] + element(T, (e.data[0] + e.data[1] + r0*r1)*d)
  elif N == 3:
    let
      r0 = sqrt(e.data[0])
      r1 = sqrt(e.data[1])
      r2 = sqrt(e.data[2])
      u = r0 + r1 + r2
      w = r0*r1*r2
      d = inv(w*(r0 + r1)*(r0 + r2)*(r1 + r2))
      f0 = (w*u*u + e.data[0]*r0*(e.data[1] + e.data[2]) +
            e.data[1]*r1*(e.data[0] + e.data[2]) +
            e.data[2]*r2*(e.data[0] + e.data[1]))*d
      f1 = -((e.data[0] + e.data[1] + e.data[2])*u + w)*d
      f2 = u*d

    result = f1*q + f2*(q*q)
    for i in 0..<3: result.data[i][i] = result.data[i][i] + element(T, f0)
  else: {.error: "closed forms are for N ≤ 3".}

func sqrtGeneral[T; N: static[int]](
  q: Matrix[T, N];
  epsilon: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  spectralValue(q, SquareRoot(), epsilon)

func inverseSqrtGeneral[T; N: static[int]](
  q: Matrix[T, N];
  epsilon: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  spectralValue(q, InverseSquareRoot(), epsilon)

func sqrtWithin[T; N: static[int]](
  x: Matrix[T, N];
  epsilon: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  # sqrtOf for an x that came in the precision of epsilon
  when N <= 3:
    let
      scale = scaleOf(x)
      q = x*inv(scale)
    var e = default(Vector[typeof(scale), N])

    hermitianEigenvalues(q, e)
    roundedToZero(e, epsilon)
    result = cayleyHamiltonSqrt(q, e)

    let ok = norm2(result*result - q) <=
             (backwardTolerance*backwardTolerance)*norm2(q)

    fallBack(ok, result, sqrtGeneral, q, epsilon)
    result = sqrt(scale)*result
  else: result = sqrtGeneral(x, epsilon)

func sqrtOf*[T; N: static[int]](
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## √x of a Hermitian positive semidefinite x in its working precision:
  ## Cayley-Hamilton up to N = 3 where its backward error |s² - x| is below
  ## 10⁻¹² |x|, and the eigensystem elsewhere. Eigenvalues below zero by no
  ## more than rounding count as zero.
  sqrtWithin(x, epsilonOf(T))

func inverseSqrtOf*[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## 1/√x of a Hermitian positive definite x in its working precision:
  ## Cayley-Hamilton up to N = 3 where |z x z - 1| is below 10⁻¹², and the
  ## eigensystem elsewhere
  when N <= 3:
    let
      scale = scaleOf(x)
      q = x*inv(scale)
    var e = default(Vector[typeof(scale), N])

    hermitianEigenvalues(q, e)
    result = cayleyHamiltonInverseSqrt(q, e)

    let ok = norm2(result*q*result - identity(Matrix[T, N])) <=
             backwardTolerance*backwardTolerance

    fallBack(ok, result, inverseSqrtGeneral, q, epsilonOf(T))
    result = rsqrt(scale)*result
  else: result = inverseSqrtGeneral(x, epsilonOf(T))

# Public functions

func hermitianSqrt*[T; N: static[int]; G](
  h: TaggedMatrix[T, N, G]
): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The positive semidefinite square root of the Hermitian positive
  ## semidefinite h: up to N = 3 the Cayley-Hamilton polynomial (Bazavov et
  ## al., Phys. Rev. D 82 (2010) 074501, appendix C) where its backward
  ## error is below 10⁻¹², and the eigensystem by Jacobi rotations elsewhere
  ## (Higham, "Functions of Matrices" (2008), chapter 6), in double
  ## precision
  convertPrecision(Matrix[T, N],
                   sqrtWithin(hermitianPart(general(widen(h))), epsilonOf(T)))

func hermitianSqrtTangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  dh: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of hermitianSqrt, by the Daleckii-Krein formula with the
  ## divided differences 1/(√λ_i + √λ_j)
  hermitianFunctionTangent(h, dh, SquareRoot())

func hermitianSqrtCotangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of hermitianSqrt
  hermitianFunctionTangent(h, g, SquareRoot())

func hermitianInverseSqrt*[T; N: static[int]; G](
  h: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## h^(-1/2) for a Hermitian positive definite h: up to N = 3 the
  ## Cayley-Hamilton polynomial (Bazavov et al., Phys. Rev. D 82 (2010)
  ## 074501, eqs. (C1)-(C8)) where |z h z - 1| is below 10⁻¹², and the
  ## eigensystem by Jacobi rotations elsewhere, in double precision
  convertPrecision(Matrix[T, N],
                   inverseSqrtOf(hermitianPart(general(widen(h)))))

func hermitianInverseSqrtTangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  dh: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of hermitianInverseSqrt, by the Daleckii-Krein formula
  hermitianFunctionTangent(h, dh, InverseSquareRoot())

func hermitianInverseSqrtCotangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of hermitianInverseSqrt
  hermitianFunctionTangent(h, g, InverseSquareRoot())

func hermitianPower*[T; N: static[int]; G](
  h: TaggedMatrix[T, N, G];
  exponent: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## h^exponent for a Hermitian positive semidefinite h (definite for a
  ## negative exponent), through its eigensystem
  hermitianFunction(h, Power(exponent: exponent))

func hermitianPowerTangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  dh: TaggedMatrix[T, N, H];
  exponent: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of hermitianPower, by the Daleckii-Krein formula
  hermitianFunctionTangent(h, dh, Power(exponent: exponent))

func hermitianPowerCotangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H];
  exponent: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of hermitianPower
  hermitianFunctionTangent(h, g, Power(exponent: exponent))

func hermitianLog*[T; N: static[int]; G](
  h: TaggedMatrix[T, N, G]
): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The Hermitian logarithm of a Hermitian positive definite h, through its
  ## eigensystem
  hermitianFunction(h, Logarithm())

func hermitianLogTangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  dh: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of hermitianLog, by the Daleckii-Krein formula
  hermitianFunctionTangent(h, dh, Logarithm())

func hermitianLogCotangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of hermitianLog
  hermitianFunctionTangent(h, g, Logarithm())

func hermitianExp*[T; N: static[int]; G](
  h: TaggedMatrix[T, N, G]
): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## e^h for a Hermitian h, through its eigensystem: exactly Hermitian and
  ## positive definite, unlike a series
  hermitianFunction(h, Exponential())

func hermitianExpTangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  dh: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of hermitianExp, by the Daleckii-Krein formula
  hermitianFunctionTangent(h, dh, Exponential())

func hermitianExpCotangent*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  g: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of hermitianExp
  hermitianFunctionTangent(h, g, Exponential())

{.pop.}

# Operation counts, of the paths that sites take unless a check fails. A
# spectral function counts 4 operations at each eigenvalue and 8 for each
# divided difference.

func fromEigensystemFlops*(n: int; complex: bool): int =
  ## v diag(d) v†, exactly Hermitian
  (n*(n + 1) div 2)*n*(realTimesFlops(complex) + multiplyAddFlops(complex))

func hermitianFunctionFlops*(n: int; complex: bool): int =
  ## A function of an n by n Hermitian matrix through its eigensystem
  jacobiEigensystemFlops(n, complex, true) + 4*n +
    fromEigensystemFlops(n, complex)

func hermitianFunctionTangentFlops*(n: int; complex: bool): int =
  ## The Daleckii-Krein tangent
  jacobiEigensystemFlops(n, complex, true) + 8*n*n +
    4*matrixProductFlops(n, complex) + n*n*realTimesFlops(complex)

func cayleyHamiltonSqrtFlops*(n: int; complex: bool): int =
  ## The Cayley-Hamilton square root, given the eigenvalues
  case n
  of 1: 1
  of 2: 4 + 2*addFlops(complex) + 4*realTimesFlops(complex)
  else:
    3 + 10 + matrixProductFlops(n, complex) +
      2*n*n*realTimesFlops(complex) + n*n*addFlops(complex) + 2*n

func cayleyHamiltonInverseSqrtFlops*(n: int; complex: bool): int =
  ## The Cayley-Hamilton inverse square root, given the eigenvalues
  case n
  of 1: 1
  of 2: 8 + n*n*realTimesFlops(complex) + 2*n
  else:
    3 + 30 + matrixProductFlops(n, complex) +
      2*n*n*realTimesFlops(complex) + n*n*addFlops(complex) + 2*n

func closedSqrtCheckFlops(n: int; complex: bool): int =
  matrixProductFlops(n, complex) + n*n*addFlops(complex) +
    2*n*n*modulusSquaredFlops(complex) + 2

template hermitianSqrtFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of hermitianSqrt for one site of type m
  when N <= 3:
    hermitianEigenvaluesFlops(N, isComplexType(T)) +
      cayleyHamiltonSqrtFlops(N, isComplexType(T)) +
      closedSqrtCheckFlops(N, isComplexType(T)) +
      2*N*N*realTimesFlops(isComplexType(T)) + 4
  else: hermitianFunctionFlops(N, isComplexType(T))

template hermitianInverseSqrtFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when N <= 3:
    hermitianEigenvaluesFlops(N, isComplexType(T)) +
      cayleyHamiltonInverseSqrtFlops(N, isComplexType(T)) +
      2*matrixProductFlops(N, isComplexType(T)) +
      N*N*modulusSquaredFlops(isComplexType(T)) +
      2*N*N*realTimesFlops(isComplexType(T)) + 4
  else: hermitianFunctionFlops(N, isComplexType(T))

template hermitianFunctionFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## hermitianFunction, hermitianPower, hermitianLog and hermitianExp
  hermitianFunctionFlops(N, isComplexType(T))

template hermitianFunctionTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Every tangent and cotangent of this module
  hermitianFunctionTangentFlops(N, isComplexType(T)) +
    2*N*N*addFlops(isComplexType(T))
