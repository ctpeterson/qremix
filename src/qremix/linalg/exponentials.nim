#[
file: src/qremix/linalg/exponentials.nim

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

## The exponential of a matrix of one site, or of a SIMD word of sites, with
## its tangent and cotangent.
##
## `exp(x)` of a general matrix is a general matrix, by scaling and squaring.
## `exp(x)` of a matrix of a Lie algebra is in its group, with the tag of the
## group:
##
## ```nim
## let
##   x: SpecialUnitaryAlgebraMatrix[D, 3] = ...
##   u = exp(x)                    # SpecialUnitaryMatrix[D, 3]
##   e = exp(general(x))           # Matrix[Complex[D], 3], the general method
##   du = expTangent(x, dx)        # d exp(x + t dx)/dt at t = 0, general
##   g = expCotangent(x, sigma)    # its adjoint under Re tr(a† b), general
## ```
##
## The groups that lattice codes use most take closed forms: su(2) and sp(2),
## su(3) by Cayley–Hamilton as Morningstar and Peardon, u(1), u(2) and u(3) as
## a phase times su(n), so(2), so(3) by Rodrigues' formula, so(4) as two
## commuting su(2) parts, sp(4) from the two frequencies of its matrices, and
## the adjoint of su(2). Every other group, size and representation takes the
## general method, which is right for all of them, since the exponential of a
## representation of an algebra element is the representation of its
## exponential. Tangents take closed forms for su(2), su(3), u(1), u(2) and
## u(3), and differentiate the general method elsewhere. Each closed form was
## timed against the general method in packed loops on a CPU and is used
## where it was faster: su(3) and u(3) only in double precision, since in
## single precision the general method, with its Taylor polynomial of degree
## 9, was faster than the closed form.
##
## For now, a build for AMD GPUs of GFX12, or for HIP with no `remixArch`,
## stops the general method at 7 × 7, with a message at compile time: from
## 8 × 8 its kernels spill many registers, and LLVM miscompiles kernels that
## do there (llvm/llvm-project pull request 248078). `largestGeneralExp` says
## how far the general method goes.
##
## Elsewhere the general method has no stop of its own, but on a GPU each
## thread keeps what its kernel spills in scratch, which LLVM caps per
## thread: at 131,056 bytes on AMD GPUs of CDNA 3, and 2,097,144 on those of
## GFX12. A kernel past the cap fails to build, with LLVM's message that its
## stack frame exceeds the limit. On CDNA 3, in double precision, exp of
## general complex matrices builds up to 15 × 15 (126,360 bytes) and needs
## 143,720 bytes at 16 × 16, and its tangent builds up to 10 × 10 (51,720
## bytes) and needs 147,408 bytes at 11 × 11.
##
## Tangents and cotangents are general matrices, and their directions may be
## any matrices, in the algebra or not. The cotangent is the adjoint of the
## tangent under Re tr(a† b), which for the exponential is the tangent at x†:
## expCotangent(x, σ) = expTangent(x†, σ).
##
## There are no branches on values: a word of sites computes what every lane
## needs and each lane takes its own, by masks. Double and single precision
## compute at their own precision; half precision computes in double and
## rounds at the end.
##
## Squaring e^x - 1 rather than e^x, r → r(r + 2), keeps the relative accuracy
## of small exponents, as `expAH` of QEX (https://github.com/jcosborn/qex)
## does; see ATTRIBUTION.md. Grid (https://github.com/paboyle/Grid)
## exponentiates by a truncated Taylor series (`Exponentiate`, `taExp`),
## with a Cayley–Hamilton form for SU(3) that it keeps disabled.

import qremix/field/tensors
import qremix/field/groups
from qremix/linalg/basics import productOf
from qremix/backend/target import remixBackend, remixArch
from std/strutils import contains

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

include private/special

{.push noinit.}

const
  Theta = 0.779
    ## The norm within which the Taylor polynomials below have a backward
    ## error below the unit roundoff: θ₁₆ = 0.780 in double and θ₉ = 0.780
    ## in single precision, by the analysis of Al-Mohy and Higham 2011,
    ## section 3, whose Table 3.1 gives θ_m for other m
  MostSquarings = 60
    ## Squarings for matrices of any norm up to 2⁶⁰ θ; NaN and infinity
    ## take this many
  InverseFactorial = [
    1.0, 1.0, 1.0/2.0, 1.0/6.0, 1.0/24.0, 1.0/120.0, 1.0/720.0,
    1.0/5040.0, 1.0/40320.0, 1.0/362880.0, 1.0/3628800.0, 1.0/39916800.0,
    1.0/479001600.0, 1.0/6227020800.0, 1.0/87178291200.0,
    1.0/1307674368000.0, 1.0/20922789888000.0
  ]
    ## 1/k! for k = 0, ..., 16
  Su3Terms = 20
    ## Terms of the series of e^x for su(3) with |x|² < 2
  LastUseHints = remixBackend == "hip" and (remixArch == "" or
    remixArch == "native" or remixArch.contains("gfx12"))
    ## Whether LLVM may mark the last reload of a spilled register as its
    ## last use, which its scheduler after register allocation can break

const
  largestGeneralExp* = (when LastUseHints: 7 else: high(int))
    ## The largest n for which the general method of exp and its derivatives
    ## compile: 7 for now in a build for AMD GPUs of GFX12, or for HIP with
    ## no `remixArch`, and no stop of its own elsewhere, where LLVM's cap on
    ## the scratch of a GPU thread can still fail a build at large n
  generalExpLimit* = "exp by the general method stops at 7 × 7 for now in " &
    "builds for AMD GPUs of GFX12, or for HIP with no -d:remixArch: from " &
    "8 × 8 its kernels spill many registers, and LLVM miscompiles kernels " &
    "that do there. LLVM marks the last reload of each spilled value as its " &
    "last use, so that the cache may drop it, and its scheduler after " &
    "register allocation can then move that reload ahead of another reload " &
    "of the same value, which then reads memory that the spill never " &
    "reached. The fix is llvm/llvm-project pull request 248078. A build " &
    "for other architectures, named with -d:remixArch, has no such stop, " &
    "but LLVM caps the scratch of a GPU thread, and a kernel past the cap " &
    "fails to build, with LLVM's message that its stack frame exceeds the " &
    "limit: on AMD GPUs of CDNA 3, exp from 16 × 16 and its tangent from " &
    "11 × 11."
    ## Why, for a larger n

template doublePrecision(T: untyped): bool {.untyped.} =
  sizeof(wideType(T)) == sizeof(T)

template halfPrecision(T: untyped): bool {.untyped.} =
  sizeof(wideType(T)) == 4*sizeof(T)

template c(k: static[int]): float64 = InverseFactorial[k]

# The truncated Taylor series of e^a - 1, Σ_{k=1}^m a^k/k!, by the method of
# Paterson and Stockmeyer: powers up to a^b, then Horner's rule in a^b. The
# tangents differentiate each step.

func expm1Taylor16[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## Degree 16 in blocks of 4: six products
  let
    a2 = productOf(a, a)
    a3 = productOf(a2, a)
    a4 = productOf(a2, a2)
  var r = c(12) + c(13)*a + c(14)*a2 + c(15)*a3 + c(16)*a4
  r = c(8) + c(9)*a + c(10)*a2 + c(11)*a3 + productOf(r, a4)
  r = c(4) + c(5)*a + c(6)*a2 + c(7)*a3 + productOf(r, a4)
  c(1)*a + c(2)*a2 + c(3)*a3 + productOf(r, a4)

func expm1Taylor16[T; N: static[int]](
  a, da: Matrix[T, N]
): (Matrix[T, N], Matrix[T, N]) {.untyped, acceleratorInline.} =
  ## The same and its tangent along da: eighteen products
  let
    a2 = productOf(a, a)
    da2 = productOf(da, a) + productOf(a, da)
    a3 = productOf(a2, a)
    da3 = productOf(da2, a) + productOf(a2, da)
    a4 = productOf(a2, a2)
    da4 = productOf(da2, a2) + productOf(a2, da2)
  var
    r = c(12) + c(13)*a + c(14)*a2 + c(15)*a3 + c(16)*a4
    dr = c(13)*da + c(14)*da2 + c(15)*da3 + c(16)*da4
  dr = c(9)*da + c(10)*da2 + c(11)*da3 + productOf(dr, a4) + productOf(r, da4)
  r = c(8) + c(9)*a + c(10)*a2 + c(11)*a3 + productOf(r, a4)
  dr = c(5)*da + c(6)*da2 + c(7)*da3 + productOf(dr, a4) + productOf(r, da4)
  r = c(4) + c(5)*a + c(6)*a2 + c(7)*a3 + productOf(r, a4)
  (c(1)*a + c(2)*a2 + c(3)*a3 + productOf(r, a4),
   c(1)*da + c(2)*da2 + c(3)*da3 + productOf(dr, a4) + productOf(r, da4))

func expm1Taylor9[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## Degree 9 in blocks of 3: four products
  let
    a2 = productOf(a, a)
    a3 = productOf(a2, a)
  var r = c(6) + c(7)*a + c(8)*a2 + c(9)*a3
  r = c(3) + c(4)*a + c(5)*a2 + productOf(r, a3)
  c(1)*a + c(2)*a2 + productOf(r, a3)

func expm1Taylor9[T; N: static[int]](
  a, da: Matrix[T, N]
): (Matrix[T, N], Matrix[T, N]) {.untyped, acceleratorInline.} =
  ## The same and its tangent along da: twelve products
  let
    a2 = productOf(a, a)
    da2 = productOf(da, a) + productOf(a, da)
    a3 = productOf(a2, a)
    da3 = productOf(da2, a) + productOf(a2, da)
  var
    r = c(6) + c(7)*a + c(8)*a2 + c(9)*a3
    dr = c(7)*da + c(8)*da2 + c(9)*da3
  dr = c(4)*da + c(5)*da2 + productOf(dr, a3) + productOf(r, da3)
  r = c(3) + c(4)*a + c(5)*a2 + productOf(r, a3)
  (c(1)*a + c(2)*a2 + productOf(r, a3),
   c(1)*da + c(2)*da2 + productOf(dr, a3) + productOf(r, da3))

func expm1Scaled[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## e^x - 1 by scaling and squaring: x/2^s with |x|_F/2^s < θ, its Taylor
  ## polynomial, then s squarings r → r(r + 2) of r = e^y - 1, as QEX's
  ## expAH. The Frobenius norm bounds the 2-norm and is consistent, which the
  ## backward error bound needs (Al-Mohy and Higham, SIAM J. Matrix Anal.
  ## Appl. 31 (2009) 970; Al-Mohy and Higham, SIAM J. Sci. Comput. 33 (2011)
  ## 488). Taylor polynomials of degree 16 (double) and 9 (single) by
  ## Paterson and Stockmeyer (SIAM J. Comput. 2 (1973) 60).
  when N > largestGeneralExp: {.error: generalExpLimit.}
  let
    n = sqrt(norm2(x))
    s = squarings(n, Theta, MostSquarings)
    a = halvings(s, n)*x
  var r = (when doublePrecision(T): expm1Taylor16(a) else: expm1Taylor9(a))
  for k in 0..<largestLane(s):
    r = remixChoose(k < s, productOf(r, r + 2.0), r)
  r

func expm1Scaled[T; N: static[int]](
  x, dx: Matrix[T, N]
): (Matrix[T, N], Matrix[T, N]) {.untyped, acceleratorInline.} =
  ## The same and its tangent along dx, by differentiating every step, which
  ## gives the Fréchet derivative as accurately as the exponential (Al-Mohy
  ## and Higham, SIAM J. Matrix Anal. Appl. 30 (2009) 1639)
  when N > largestGeneralExp: {.error: generalExpLimit.}
  let
    n = sqrt(norm2(x))
    s = squarings(n, Theta, MostSquarings)
    h = halvings(s, n)
  var (r, dr) = (
    when doublePrecision(T): expm1Taylor16(h*x, h*dx)
    else: expm1Taylor9(h*x, h*dx)
  )
  for k in 0..<largestLane(s):
    let
      grow = k < s
      next = r + 2.0
      dnext = productOf(dr, next) + productOf(r, dr)
    r = remixChoose(grow, productOf(r, next), r)
    dr = remixChoose(grow, dnext, dr)
  (r, dr)

func generalExp[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  when halfPrecision(T):
    convertPrecision(Matrix[T, N], expm1Scaled(widen(x)) + 1.0)
  else: expm1Scaled(x) + 1.0

func generalExpTangent[T; N: static[int]](
  x, dx: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when halfPrecision(T):
    let (r, dr) = expm1Scaled(widen(x), widen(dx))
    convertPrecision(Matrix[T, N], dr)
  else:
    let (r, dr) = expm1Scaled(x, dx)
    dr

func exp*[T; N: static[int]; G](x: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## e^x of any matrix, a general matrix: by scaling and squaring a truncated
  ## Taylor series (Higham, SIAM J. Matrix Anal. Appl. 26 (2005) 1179; with
  ## the Taylor bounds of Al-Mohy and Higham, SIAM J. Sci. Comput. 33 (2011)
  ## 488). The backward error is below the unit roundoff for every norm up
  ## to 2⁶⁰·0.78; its cost is six products in double precision (four in
  ## single) and one more for each doubling of the norm past 0.78.
  generalExp(general(x))

# Closed forms. They take matrices in the algebra, and give the numbers of
# the group element as a general matrix, which the entry points tag.

func traceOfProduct[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): T {.untyped, acceleratorInline.} =
  ## tr(a b), without the rest of the product
  result = a[0, 0]*b[0, 0]
  for i in 0..<N:
    for j in 0..<N:
      if i + j > 0: result = result + a[i, j]*b[j, i]

func su2Exp[T; G](
  x: TaggedMatrix[T, 2, G]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  ## e^x = cos θ + (sin θ/θ) x, since x² = -θ² for traceless antihermitian
  ## 2×2 x, with θ² = |x|²/2 (Higham, Functions of Matrices (2008), §1.2)
  let theta = sqrt(0.5*norm2(x))
  entryOf(T, cos(theta)) + sinc(theta)*general(x)

func su2Tangent[T; G, H](
  x: TaggedMatrix[T, 2, G];
  e: TaggedMatrix[T, 2, H]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  ## The tangent of su2Exp along any e = τ + e₀, e₀ traceless. A traceless
  ## y has y² = q, q = tr y²/2, and e^y = C(q) + S(q) y with C = cosh √q and
  ## S = sinh √q/√q; C' = S/2 and S' = (C - S)/2q, which at q = -θ² is
  ## -ξ₁(θ)/2 with ξ₁ of Morningstar and Peardon. So the tangent is
  ## τ e^x + (dq/2)(sin θ/θ - ξ₁(θ) x) + (sin θ/θ) e₀, dq = tr(x e).
  let
    y = general(x)
    theta = sqrt(0.5*norm2(x))
    tau = 0.5*trace(e)
    s = sinc(theta)
    half = 0.5*traceOfProduct(y, e)
  tau*(entryOf(T, cos(theta)) + s*y) + half*(entryOf(T, s) - xi1(theta)*y) +
    s*(general(e) - tau)

func su3Series[C](t, d: C): Vector[C, 3] {.untyped, acceleratorInline.} =
  ## The coefficients of e^x = a₀ + a₁ x + a₂ x² for traceless 3×3 x with
  ## x³ = t x + d: its Taylor series, by Horner's rule with x³ reduced
  let zero = 0.0*t
  var
    c0 = zero + 1.0
    c1 = zero
    c2 = zero
  for k in countdown(Su3Terms, 1):
    let
      over = 1.0/float64(k)
      last = c2
    c2 = over*c1
    c1 = over*(c0 + last*t)
    c0 = over*(last*d) + 1.0
  result.data = [c0, c1, c2]

func su3Series[C](t, d, dt, dd: C): (Vector[C, 3], Vector[C, 3]) {.
  untyped, acceleratorInline
.} =
  ## The same and their tangents along dt and dd
  let zero = 0.0*t
  var
    c0 = zero + 1.0
    c1 = zero
    c2 = zero
    d0 = zero
    d1 = zero
    d2 = zero
  for k in countdown(Su3Terms, 1):
    let
      over = 1.0/float64(k)
      last = c2
      dlast = d2
    c2 = over*c1
    d2 = over*d1
    c1 = over*(c0 + last*t)
    d1 = over*(d0 + dlast*t + last*dt)
    c0 = over*(last*d) + 1.0
    d0 = over*(dlast*d + last*dd)
  (Vector[C, 3](data: [c0, c1, c2]), Vector[C, 3](data: [d0, d1, d2]))

type
  Su3Closed[R, C] = object
    ## The quantities of the closed form of Morningstar and Peardon for
    ## Q = -i x with c₀ = |det Q| and c₁ = tr Q²/2
    u, w, u2, w2, xi0, cw: R
    e2, em: C
    f: Vector[C, 3]

func su3Closed[R, C](
  c0, c1: R;
  witness: C
): Su3Closed[R, C] {.untyped, acceleratorInline.} =
  ## f_j = h_j/(9u² - w²) of Morningstar and Peardon (Phys. Rev. D 69 (2004)
  ## 054501) for |c₀| and c₁ ≥ 1. Smaller c₁ is clamped to 1, where su3Exp
  ## takes the series instead; there 9u² - w² ≥ 2c₁ > 0.
  let
    one = 0.0*c1 + 1.0
    q = max(c1, one)
    third = sqrt(q/3.0)
    c0max = 2.0*third*third*third
    theta = acos(min(abs(c0)/c0max, one))
    u = third*cos(theta/3.0)
    w = sqrt(q)*sin(theta/3.0)
    u2 = u*u
    w2 = w*w
    xi0 = sinc(w)
    cw = cos(w)
    e2 = expi(2.0*u)
    em = expi(-u)
    inverse = inv(9.0*u2 - w2)
    h0 = (u2 - w2)*e2 +
      em*entryOf(C, 8.0*u2*cw, 2.0*u*(3.0*u2 + w2)*xi0)
    h1 = (2.0*u)*e2 - em*entryOf(C, 2.0*u*cw, -(3.0*u2 - w2)*xi0)
    h2 = e2 - em*entryOf(C, cw, 3.0*u*xi0)
  Su3Closed[R, C](
    u: u, w: w, u2: u2, w2: w2, xi0: xi0, cw: cw, e2: e2, em: em,
    f: Vector[C, 3](data: [inverse*h0, inverse*h1, inverse*h2])
  )

func su3Coefficients[C, B](f: Vector[C, 3]; negative: B): Vector[C, 3] {.
  untyped, acceleratorInline
.} =
  ## a₀ = f₀, a₁ = -i f₁, a₂ = -f₂, with f_j(-c₀) = (-1)^j f_j(c₀)*
  result.data = [
    remixChoose(negative, conj(f[0]), f[0]),
    timesI(remixChoose(negative, conj(f[1]), -f[1])),
    remixChoose(negative, -conj(f[2]), -f[2])
  ]

func su3ClosedTangent[R, C, B](
  m: Su3Closed[R, C];
  negative: B;
  dt, dd: C
): Vector[C, 3] {.untyped, acceleratorInline.} =
  ## The tangents of the coefficients along dt = tr(x dx) and dd = tr(x² dx),
  ## from b₁ⱼ = ∂fⱼ/∂c₁ and b₂ⱼ = ∂fⱼ/∂c₀ of Morningstar and Peardon, with
  ## b_ij(-c₀) = (-1)^(i+j+1) b_ij(c₀)*. As t = -c₁ and d = -i c₀,
  ## ∂a/∂t = (-b₁₀, i b₁₁, b₁₂) and ∂a/∂d = (i b₂₀, b₂₁, -i b₂₂).
  let
    u = m.u
    u2 = m.u2
    w2 = m.w2
    xi0 = m.xi0
    xi = xi1(m.w)
    cw = m.cw
    e2 = m.e2
    em = m.em
    r10 = 2.0*entryOf(C, u, u2 - w2)*e2 + 2.0*em*entryOf(
      C,
      8.0*u*cw + u*(3.0*u2 + w2)*xi0,
      -4.0*u2*cw + (9.0*u2 + w2)*xi0
    )
    r11 = 2.0*entryOf(C, 0.0*u + 1.0, 2.0*u)*e2 + em*entryOf(
      C,
      (3.0*u2 - w2)*xi0 - 2.0*cw,
      2.0*u*(cw + 3.0*xi0)
    )
    r12 = timesI(2.0*e2) + em*entryOf(C, -3.0*u*xi0, cw - 3.0*xi0)
    r20 = em*entryOf(C, -8.0*u2*xi0, 2.0*u*(cw + xi0 + 3.0*u2*xi)) -
      2.0*e2
    r21 = em*entryOf(C, 2.0*u*xi0, 3.0*u2*xi - cw - xi0)
    r22 = em*entryOf(C, xi0, -3.0*u*xi)
    nine = 9.0*u2 - w2
    scale = inv(2.0*nine*nine)
    p = 2.0*u
    q = 3.0*u2 - w2
    v = 2.0*(15.0*u2 + w2)
    y = 3.0*u
    z = 24.0*u
    f = m.f
    b10 = scale*(p*r10 + q*r20 - v*f[0])
    b11 = scale*(p*r11 + q*r21 - v*f[1])
    b12 = scale*(p*r12 + q*r22 - v*f[2])
    b20 = scale*(r10 - y*r20 - z*f[0])
    b21 = scale*(r11 - y*r21 - z*f[1])
    b22 = scale*(r12 - y*r22 - z*f[2])
    t0 = remixChoose(negative, -conj(b10), -b10)
    t1 = remixChoose(negative, -conj(b11), b11)
    t2 = remixChoose(negative, conj(b12), b12)
    d0 = remixChoose(negative, -conj(b20), b20)
    d1 = remixChoose(negative, conj(b21), b21)
    d2 = remixChoose(negative, conj(b22), -b22)
  result.data = [
    t0*dt + timesI(d0*dd),
    timesI(t1*dt) + d1*dd,
    t2*dt + timesI(d2*dd)
  ]

func su3Exp[T; G](
  x: TaggedMatrix[T, 3, G]
): Matrix[T, 3] {.untyped, acceleratorInline.} =
  ## e^x = a₀ + a₁ x + a₂ x² for traceless antihermitian 3×3 x, with
  ## x³ = t x + d, t = tr x²/2 = -c₁ and d = det x = -i c₀: the closed
  ## form of Morningstar and Peardon (Phys. Rev. D 69 (2004) 054501) where
  ## c₁ = |x|²/2 ≥ 1, and below that, where the closed form divides small
  ## differences, the Taylor series in the same basis, which converges fast
  ## there. Each lane takes one of the two.
  let
    y = general(x)
    y2 = y*y
    c0 = -imOf(traceOfProduct(y2, y))/3.0
    c1 = 0.5*norm2(y)
    a = remixChoose(
      c1 < 1.0,
      su3Series(entryOf(T, -c1), entryOf(T, 0.0*c0, -c0)),
      su3Coefficients(su3Closed(c0, c1, y[0, 0]).f, c0 < 0.0)
    )
  a[0] + a[1]*y + a[2]*y2

func su3Tangent[T; G, H](
  x: TaggedMatrix[T, 3, G];
  e: TaggedMatrix[T, 3, H]
): Matrix[T, 3] {.untyped, acceleratorInline.} =
  ## The tangent of su3Exp along any e = τ + e₀, e₀ traceless:
  ## τ e^x + Σⱼ daⱼ xʲ + a₁ e₀ + a₂ (e₀ x + x e₀), with the tangents daⱼ of
  ## the coefficients along dt = tr(x e₀) and dd = tr(x² e₀), from the
  ## derivatives of Morningstar and Peardon or of the series
  let
    y = general(x)
    y2 = y*y
    c0 = -imOf(traceOfProduct(y2, y))/3.0
    c1 = 0.5*norm2(y)
    tau = trace(e)*(1.0/3.0)
    e0 = general(e) - tau
    dt = traceOfProduct(y, e0)
    dd = traceOfProduct(y2, e0)
    small = c1 < 1.0
    negative = c0 < 0.0
    series = su3Series(entryOf(T, -c1), entryOf(T, 0.0*c0, -c0), dt, dd)
    closed = su3Closed(c0, c1, y[0, 0])
    a = remixChoose(small, series[0], su3Coefficients(closed.f, negative))
    da = remixChoose(
      small,
      series[1],
      su3ClosedTangent(closed, negative, dt, dd)
    )
  da[0] + da[1]*y + da[2]*y2 + a[1]*e0 + a[2]*(e0*y + y*e0) +
    tau*(a[0] + a[1]*y + a[2]*y2)

func rodrigues[T; G](
  x: TaggedMatrix[T, 3, G]
): Matrix[T, 3] {.untyped, acceleratorInline.} =
  ## e^x = 1 + (sin θ/θ) x + (1 - cos θ)/θ² x² for 3×3 x with x³ = -θ² x,
  ## θ² = |x|²/2: Rodrigues' formula (O. Rodrigues, J. Math. Pures Appl. 5
  ## (1840) 380), with 1 - cos θ = 2 sin²(θ/2) so that small θ does not
  ## cancel
  let
    y = general(x)
    theta = sqrt(0.5*norm2(x))
    s = sinc(0.5*theta)
  1.0 + sinc(theta)*y + (0.5*s*s)*(y*y)

func so2Exp[T; G](
  x: TaggedMatrix[T, 2, G]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  ## The rotation by the angle a of x = [[0, -a], [a, 0]]
  let
    a = 0.5*(x[1, 0] - x[0, 1])
    c = cos(a)
    s = sin(a)
  result[0, 0] = c
  result[0, 1] = -s
  result[1, 0] = s
  result[1, 1] = c

func so4Exp[T; G](
  x: TaggedMatrix[T, 4, G]
): Matrix[T, 4] {.untyped, acceleratorInline.} =
  ## so(4) is su(2) ⊕ su(2): x = x₊ + x₋, its self-dual and anti-self-dual
  ## parts, which commute and have x±² = -θ±², θ±² = |x±|²/4. So
  ## e^x = (cos θ₊ + (sin θ₊/θ₊) x₊)(cos θ₋ + (sin θ₋/θ₋) x₋). The splitting
  ## is the real form of so₄ℂ ≅ sl₂ℂ × sl₂ℂ (Fulton and Harris,
  ## Representation Theory (Springer, 1991), the lecture on the orthogonal
  ## Lie algebras).
  var dual = default(Matrix[T, 4])
  dual[0, 1] = x[2, 3]
  dual[0, 2] = x[3, 1]
  dual[0, 3] = x[1, 2]
  dual[1, 2] = x[0, 3]
  dual[1, 3] = x[2, 0]
  dual[2, 3] = x[0, 1]
  for i in 0..<4:
    for j in 0..<i: dual[i, j] = -dual[j, i]
  let
    y = general(x)
    plus = 0.5*(y + dual)
    minus = 0.5*(y - dual)
    tp = sqrt(0.25*norm2(plus))
    tm = sqrt(0.25*norm2(minus))
    cp = cos(tp)
    cm = cos(tm)
    sp = sinc(tp)
    sm = sinc(tm)
  cp*cm + (cm*sp)*plus + (cp*sm)*minus + (sp*sm)*(plus*minus)

func sincDifference[R](m1, m2: R): R {.untyped, acceleratorInline.} =
  ## The divided difference S[μ₁, μ₂] of S(μ) = sin(√-μ)/√-μ = Σ μ^k/(2k+1)!,
  ## by its series Σ_{k≥1} h_{k-1}(μ₁, μ₂)/(2k+1)!, with h the complete
  ## homogeneous symmetric polynomials; for |μ| ≤ 4
  let one = 0.0*m1 + 1.0
  var
    h = one
    power = one
    total = 0.0*m1
    factorial = 6.0
  for k in 1..14:
    total = total + (1.0/factorial)*h
    power = power*m2
    h = m1*h + power
    factorial = factorial*float64((2*k + 2)*(2*k + 3))
  total

func sp4Exp[T; G](
  x: TaggedMatrix[T, 4, G]
): Matrix[T, 4] {.untyped, acceleratorInline.} =
  ## e^x for x in sp(4), whose eigenvalues are ±iλ₁ and ±iλ₂, so that x²
  ## has the two eigenvalues μ = -λ²: e^x = C(x²) + x S(x²) with
  ## C(μ) = cos √-μ and S(μ) = sin √-μ/√-μ, and g(x²) = g(μ₂) + g[μ₁, μ₂]
  ## (x² - μ₂) by Hermite interpolation (Higham, Functions of Matrices
  ## (2008), §1.2). λ₁² + λ₂² = |x|²/2 and λ₁⁴ + λ₂⁴ = |x²|²/2.
  ## C[μ₁, μ₂] = sinc(σ) sinc(δ)/2 with σ, δ = (λ₁ ± λ₂)/2; S[μ₁, μ₂] is
  ## (S(μ₂) - cos σ sinc δ)/(2σλ₁) where σ ≥ 1, and its series below.
  let
    y = general(x)
    y2 = y*y
    y3 = y2*y
    p1 = 0.5*norm2(y)
    p2 = 0.5*norm2(y2)
    zero = 0.0*p1
    r = sqrt(max(2.0*p2 - p1*p1, zero))
    large = 0.5*(p1 + r)
    small = max(0.5*(p1 - r), zero)
    l1 = sqrt(large)
    l2 = sqrt(small)
    sigma = 0.5*(l1 + l2)
    delta = 0.5*(l1 - l2)
    cd = 0.5*sinc(sigma)*sinc(delta)
    s2 = sinc(l2)
    sd = remixChoose(
      sigma < 1.0,
      sincDifference(-large, -small),
      (s2 - cos(sigma)*sinc(delta))/(2.0*sigma*l1)
    )
  entryOf(T, cos(l2) + small*cd) + (s2 + small*sd)*y + cd*y2 + sd*y3

func phase[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): T {.untyped, acceleratorInline.} =
  ## tr x/N, so that x - tr x/N is traceless
  trace(x)*(1.0/float64(N))

# The entry points for algebras. Each fork takes a closed form where there
# is one, and the general method elsewhere.

func exp*[T; N: static[int]; G](
  x: TaggedMatrix[T, N, Algebra[G]]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## e^x of x in the algebra of G, in G
  trusted(TaggedMatrix[T, N, G], generalExp(general(x)))

func exp*[T; N: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[SpecialUnitary[R]]]
): TaggedMatrix[T, N, SpecialUnitary[R]] {.untyped, acceleratorInline.} =
  ## e^x in SU(n): closed forms for su(2), su(3) and the adjoint of su(2)
  type M = TaggedMatrix[T, N, SpecialUnitary[R]]
  when halfPrecision(T): convertPrecision(M, exp(widen(x)))
  elif R is Fundamental and N == 2: trusted(M, su2Exp(x))
  elif R is Fundamental and N == 3 and doublePrecision(T):
    trusted(M, su3Exp(x))
  elif R is Adjoint and N == 3: trusted(M, rodrigues(x))
  else: trusted(M, generalExp(general(x)))

func exp*[T; N: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[Unitary[R]]]
): TaggedMatrix[T, N, Unitary[R]] {.untyped, acceleratorInline.} =
  ## e^x in U(n): e^(tr x/n) times the exponential of the traceless part,
  ## for n ≤ 3
  type M = TaggedMatrix[T, N, Unitary[R]]
  when halfPrecision(T): convertPrecision(M, exp(widen(x)))
  elif R is Fundamental and N == 1:
    result = default(M)
    result[0, 0] = exp(x[0, 0])
  elif R is Fundamental and N == 2:
    let tau = phase(x)
    trusted(M, exp(tau)*su2Exp(general(x) - tau))
  elif R is Fundamental and N == 3 and doublePrecision(T):
    let tau = phase(x)
    trusted(M, exp(tau)*su3Exp(general(x) - tau))
  else: trusted(M, generalExp(general(x)))

func orthogonalExp[T; N: static[int]; R; G](
  x: TaggedMatrix[T, N, G];
  representation: typedesc[R]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when R is Fundamental and N == 1: identity(Matrix[T, 1])
  elif R is Fundamental and N == 2: so2Exp(x)
  elif R is Fundamental and N == 3: rodrigues(x)
  elif R is Fundamental and N == 4: so4Exp(x)
  else: generalExp(general(x))

func exp*[T; N: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[SpecialOrthogonal[R]]]
): TaggedMatrix[T, N, SpecialOrthogonal[R]] {.untyped, acceleratorInline.} =
  ## e^x in SO(n): closed forms for n ≤ 4
  type M = TaggedMatrix[T, N, SpecialOrthogonal[R]]
  when halfPrecision(T): convertPrecision(M, exp(widen(x)))
  else: trusted(M, orthogonalExp(x, R))

func exp*[T; N: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[Orthogonal[R]]]
): TaggedMatrix[T, N, Orthogonal[R]] {.untyped, acceleratorInline.} =
  ## e^x in O(n), where it is in SO(n): as for SO(n)
  type M = TaggedMatrix[T, N, Orthogonal[R]]
  when halfPrecision(T): convertPrecision(M, exp(widen(x)))
  else: trusted(M, orthogonalExp(x, R))

func symplecticExp[T; N: static[int]; R; G](
  x: TaggedMatrix[T, N, G];
  representation: typedesc[R]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when R is Fundamental and N == 2: su2Exp(x)
  elif R is Fundamental and N == 4: sp4Exp(x)
  else: generalExp(general(x))

func exp*[T; N: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[Symplectic[R]]]
): TaggedMatrix[T, N, Symplectic[R]] {.untyped, acceleratorInline.} =
  ## e^x in Sp(2n): closed forms for sp(2) = su(2) and sp(4)
  type M = TaggedMatrix[T, N, Symplectic[R]]
  when halfPrecision(T): convertPrecision(M, exp(widen(x)))
  else: trusted(M, symplecticExp(x, R))

func exp*[T; N: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[SpecialSymplectic[R]]]
): TaggedMatrix[T, N, SpecialSymplectic[R]] {.untyped, acceleratorInline.} =
  ## As for Sp(2n)
  type M = TaggedMatrix[T, N, SpecialSymplectic[R]]
  when halfPrecision(T): convertPrecision(M, exp(widen(x)))
  else: trusted(M, symplecticExp(x, R))

# Tangents and cotangents

func expTangent*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  dx: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## d e^(x + t dx)/dt at t = 0, the Fréchet derivative of the exponential at
  ## x along dx, by differentiating the general method step by step
  ## (Al-Mohy and Higham, SIAM J. Matrix Anal. Appl. 30 (2009) 1639). The
  ## closed forms of su(2), su(3), u(1), u(2) and u(3) differentiate their
  ## own formulas; every other algebra takes this.
  generalExpTangent(general(x), general(dx))

func expTangent*[T; N: static[int]; R; H](
  x: TaggedMatrix[T, N, Algebra[SpecialUnitary[R]]];
  dx: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when halfPrecision(T):
    convertPrecision(Matrix[T, N], expTangent(widen(x), widen(dx)))
  elif R is Fundamental and N == 2: su2Tangent(x, dx)
  elif R is Fundamental and N == 3 and doublePrecision(T):
    su3Tangent(x, dx)
  else: generalExpTangent(general(x), general(dx))

func expTangent*[T; N: static[int]; R; H](
  x: TaggedMatrix[T, N, Algebra[Unitary[R]]];
  dx: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## e^(tr x/n) times the tangent of the traceless part's exponential along
  ## all of dx, for n ≤ 3
  when halfPrecision(T):
    convertPrecision(Matrix[T, N], expTangent(widen(x), widen(dx)))
  elif R is Fundamental and N == 1:
    result = default(Matrix[T, N])
    result[0, 0] = exp(x[0, 0])*dx[0, 0]
  elif R is Fundamental and N == 2:
    let tau = phase(x)
    exp(tau)*su2Tangent(general(x) - tau, dx)
  elif R is Fundamental and N == 3 and doublePrecision(T):
    let tau = phase(x)
    exp(tau)*su3Tangent(general(x) - tau, dx)
  else: generalExpTangent(general(x), general(dx))

func expTangent*[T; N: static[int]; R; H](
  x: TaggedMatrix[T, N, Algebra[Symplectic[R]]];
  dx: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when halfPrecision(T):
    convertPrecision(Matrix[T, N], expTangent(widen(x), widen(dx)))
  elif R is Fundamental and N == 2: su2Tangent(x, dx)
  else: generalExpTangent(general(x), general(dx))

func expTangent*[T; N: static[int]; R; H](
  x: TaggedMatrix[T, N, Algebra[SpecialSymplectic[R]]];
  dx: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  when halfPrecision(T):
    convertPrecision(Matrix[T, N], expTangent(widen(x), widen(dx)))
  elif R is Fundamental and N == 2: su2Tangent(x, dx)
  else: generalExpTangent(general(x), general(dx))

func expCotangent*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of exp at x: the g with Re tr(g† dx) =
  ## Re tr(σ† expTangent(x, dx)) for every dx. The exponential's power
  ## series has real coefficients, so g is its tangent at x† along σ
  ## (Higham, Functions of Matrices (2008), chapter 3), computed by the method
  ## of x†, which is in the same algebra as x.
  expTangent(adj(x), sigma)

{.pop.}

# Counts of real floating-point operations, as a real add or multiply counts
# one, a complex add two and a complex multiply six, and special functions
# one; masked choices count both sides.

func precisionOf[P: static[int]](x: Real[P]): int = P

template complexEntries(T: untyped): bool {.untyped.} = compiles(default(T).im)

func addFlops(complex: bool): int = (if complex: 2 else: 1)

func realTimesFlops(complex: bool): int = (if complex: 2 else: 1)

func modulusSquaredFlops(complex: bool): int = (if complex: 4 else: 2)

func matrixProductFlops(n: int; complex: bool): int =
  ## n² entries, each n multiplies and n - 1 adds
  if complex: n*n*(8*n - 2) else: n*n*(2*n - 1)

func precisionOf[P: static[int]](x: Complex[P]): int = P

func generalExpFlops(n, squarings: int; complex, single, tangent: bool): int =
  let
    p = matrixProductFlops(n, complex)
    a = n*n*addFlops(complex)
    s = n*n*realTimesFlops(complex)
    norm = n*n*modulusSquaredFlops(complex) + 1
  result =
    if single: norm + 4*p + 8*s + 6*a + 3*n + squarings*(p + n)
    else: norm + 6*p + 14*s + 12*a + 4*n + squarings*(p + n)
  if tangent:
    result += squarings*(2*p + a) +
      (if single: 8*p + 10*a + 8*s else: 12*p + 18*a + 14*s)

func su2ExpFlops(tangent: bool): int =
  if tangent: 157 else: 32

func su3ExpFlops(tangent: bool): int =
  if tangent: 2802 else: 935

func rodriguesFlops(complex: bool): int =
  let
    p = matrixProductFlops(3, complex)
    s = 9*realTimesFlops(complex)
  9*modulusSquaredFlops(complex) + 8 + p + 2*s + 9*addFlops(complex)*2 + 3

func so4ExpFlops(): int =
  let p = matrixProductFlops(4, false)
  4*16 + 2*16 + 2*34 + 4 + 4 + 4 + p + 3*16 + 3*16 + 4

func sp4ExpFlops(): int =
  let
    p = matrixProductFlops(4, true)
    norm = 16*modulusSquaredFlops(true) + 1
  2*p + 2*norm + 18 + 98 + 7 + 11 + 3*32 + 3*32

template expFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of exp for one site of type m, with the
  ## general method's squarings, which depend on the norm, given
  let
    complex = complexEntries(T)
    single = precisionOf(default(T)) == S
  when G is Algebra[SpecialUnitary[Fundamental]] and N == 2: su2ExpFlops(false)
  elif G is Algebra[SpecialUnitary[Fundamental]] and N == 3 and
       doublePrecision(T):
    su3ExpFlops(false)
  elif G is Algebra[SpecialUnitary[Adjoint]] and N == 3:
    rodriguesFlops(complex)
  elif G is Algebra[Unitary[Fundamental]] and N == 1: 5
  elif G is Algebra[Unitary[Fundamental]] and N == 2:
    su2ExpFlops(false) + 2 + 2 + 4 + 5 + 24
  elif G is Algebra[Unitary[Fundamental]] and N == 3 and doublePrecision(T):
    su3ExpFlops(false) + 4 + 2 + 6 + 5 + 54
  elif (G is Algebra[SpecialOrthogonal[Fundamental]] or
        G is Algebra[Orthogonal[Fundamental]]) and N <= 4:
    when N == 1: 0
    elif N == 2: 4
    elif N == 3: rodriguesFlops(false)
    else: so4ExpFlops()
  elif (G is Algebra[Symplectic[Fundamental]] or
        G is Algebra[SpecialSymplectic[Fundamental]]) and N == 2:
    su2ExpFlops(false)
  elif (G is Algebra[Symplectic[Fundamental]] or
        G is Algebra[SpecialSymplectic[Fundamental]]) and N == 4:
    sp4ExpFlops()
  else: generalExpFlops(N, squarings, complex, single, false)

template expTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expTangent at a matrix of type m
  let
    complex = complexEntries(T)
    single = precisionOf(default(T)) == S
  when G is Algebra[SpecialUnitary[Fundamental]] and N == 2: su2ExpFlops(true)
  elif G is Algebra[SpecialUnitary[Fundamental]] and N == 3 and
       doublePrecision(T):
    su3ExpFlops(true)
  elif G is Algebra[Unitary[Fundamental]] and N == 1: 11
  elif G is Algebra[Unitary[Fundamental]] and N == 2:
    su2ExpFlops(true) + 2 + 2 + 4 + 5 + 24
  elif G is Algebra[Unitary[Fundamental]] and N == 3 and doublePrecision(T):
    su3ExpFlops(true) + 4 + 2 + 6 + 5 + 54
  elif (G is Algebra[Symplectic[Fundamental]] or
        G is Algebra[SpecialSymplectic[Fundamental]]) and N == 2:
    su2ExpFlops(true)
  else: generalExpFlops(N, squarings, complex, single, true)

template expCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of expCotangent at a matrix of type m
  expTangentFlops(m, squarings)
