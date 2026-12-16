#[
file: src/qremix/linalg/cayley.nim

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

## The Cayley map cay(x) = (1 - x/2)⁻¹(1 + x/2), a rational alternative to
## exp for the quadratic groups, which it maps their algebras into: u(n) and
## su(n) into U(n), so(n) into SO(n), sp(2n) into Sp(2n). Its inverse,
## derivatives, and the right-trivialized derivative dcay of geometric
## integrators, with dcay_x(e) cay(x) the tangent of cay at x along e
## (Iserles, Found. Comput. Math. 1 (2001) 129; Hairer, Lubich and Wanner,
## "Geometric Numerical Integration" (Springer, 2006), section IV.8).
##
## ```nim
## let
##   u = cayley(x)              # UnitaryMatrix[D, 3] for x of su(3)
##   y = cayleyInverse(u)       # 2 (u - 1)(u + 1)⁻¹, in the algebra
##   du = cayleyTangent(x, dx)  # (1 - x/2)⁻¹ dx (1 - x/2)⁻¹
##   e = dcay(x, dx)            # (1 - x/2)⁻¹ dx (1 + x/2)⁻¹
##   f = dcayInverse(x, e)      # (1 - x/2) e (1 + x/2)
## ```
##
## The Cayley map of su(n) for n > 2 is not in SU(n), as its determinant is
## not one, and that of an algebra in another representation is not in the
## represented group: those, and matrices of no algebra, give general
## matrices. cay(x) is not defined where x has an eigenvalue 2, nor
## cayleyInverse(u) where u has an eigenvalue -1. The inverses are those of
## inverses.nim, in double precision.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/inverses
from qremix/linalg/scalars import realTimesFlops, matrixProductFlops,
  isComplexType

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func cayleyOf[T; N: static[int]; G](x: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  inverse(1.0 - 0.5*general(x))*(1.0 + 0.5*general(x))

func cayley*[T; N: static[int]; G](x: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## cay(x), general for a matrix of no algebra of a quadratic group
  cayleyOf(x)

func cayley*[T; N: static[int]](
  x: TaggedMatrix[T, N, Algebra[Unitary[Fundamental]]]
): TaggedMatrix[T, N, Unitary[Fundamental]] {.untyped, acceleratorInline.} =
  ## cay(x) in U(n)
  trusted(TaggedMatrix[T, N, Unitary[Fundamental]], cayleyOf(x))

func cayley*[T; N: static[int]](
  x: TaggedMatrix[T, N, Algebra[SpecialUnitary[Fundamental]]]
): TaggedMatrix[T, N, Unitary[Fundamental]] {.untyped, acceleratorInline.} =
  ## cay(x) in U(n)
  trusted(TaggedMatrix[T, N, Unitary[Fundamental]], cayleyOf(x))

func cayley*[T; N: static[int]](
  x: TaggedMatrix[T, N, Algebra[SpecialOrthogonal[Fundamental]]]
): TaggedMatrix[T, N, SpecialOrthogonal[Fundamental]] {.
  untyped, acceleratorInline
.} =
  ## cay(x) in SO(n)
  trusted(TaggedMatrix[T, N, SpecialOrthogonal[Fundamental]], cayleyOf(x))

func cayley*[T; N: static[int]](
  x: TaggedMatrix[T, N, Algebra[Orthogonal[Fundamental]]]
): TaggedMatrix[T, N, SpecialOrthogonal[Fundamental]] {.
  untyped, acceleratorInline
.} =
  ## cay(x) in SO(n)
  trusted(TaggedMatrix[T, N, SpecialOrthogonal[Fundamental]], cayleyOf(x))

func cayley*[T; N: static[int]](
  x: TaggedMatrix[T, N, Algebra[Symplectic[Fundamental]]]
): TaggedMatrix[T, N, Symplectic[Fundamental]] {.untyped, acceleratorInline.} =
  ## cay(x) in Sp(2n)
  trusted(TaggedMatrix[T, N, Symplectic[Fundamental]], cayleyOf(x))

func cayley*[T; N: static[int]](
  x: TaggedMatrix[T, N, Algebra[SpecialSymplectic[Fundamental]]]
): TaggedMatrix[T, N, SpecialSymplectic[Fundamental]] {.
  untyped, acceleratorInline
.} =
  ## cay(x) in Sp(2n)
  trusted(TaggedMatrix[T, N, SpecialSymplectic[Fundamental]], cayleyOf(x))

func cayleyTangent*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  dx: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of cay at x along dx: q dx q with q = (1 - x/2)⁻¹
  let q = inverse(1.0 - 0.5*general(x))
  q*general(dx)*q

func cayleyCotangent*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of cay at x of sigma: q† sigma q†
  let q = adj(inverse(1.0 - 0.5*general(x)))
  q*general(sigma)*q

func cayleyInverseOf[T; N: static[int]; G](
  u: TaggedMatrix[T, N, G]
): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  2.0*((general(u) - 1.0)*inverse(general(u) + 1.0))

func cayleyInverse*[T; N: static[int]; G](
  u: TaggedMatrix[T, N, G]
): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## cay⁻¹(u) = 2 (u - 1)(u + 1)⁻¹, general for a matrix of no quadratic
  ## group in its fundamental representation
  cayleyInverseOf(u)

func cayleyInverse*[T; N: static[int]](
  u: TaggedMatrix[T, N, Unitary[Fundamental]]
): TaggedMatrix[T, N, Algebra[Unitary[Fundamental]]] {.
  untyped, acceleratorInline
.} =
  ## cay⁻¹(u) in u(n)
  trusted(TaggedMatrix[T, N, Algebra[Unitary[Fundamental]]], cayleyInverseOf(u))

func cayleyInverse*[T; N: static[int]](
  u: TaggedMatrix[T, N, SpecialOrthogonal[Fundamental]]
): TaggedMatrix[T, N, Algebra[SpecialOrthogonal[Fundamental]]] {.untyped,
    acceleratorInline.} =
  ## cay⁻¹(u) in so(n)
  trusted(
    TaggedMatrix[T, N, Algebra[SpecialOrthogonal[Fundamental]]],
      cayleyInverseOf(u)
  )

func cayleyInverse*[T; N: static[int]](
  u: TaggedMatrix[T, N, Symplectic[Fundamental]]
): TaggedMatrix[T, N, Algebra[Symplectic[Fundamental]]] {.untyped,
    acceleratorInline.} =
  ## cay⁻¹(u) in sp(2n)
  trusted(
    TaggedMatrix[T, N, Algebra[Symplectic[Fundamental]]], cayleyInverseOf(u)
  )

func cayleyInverseTangent*[T; N: static[int]; G, H](
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of cay⁻¹ at u along du: 4 p du p with p = (u + 1)⁻¹
  let p = inverse(general(u) + 1.0)
  4.0*(p*general(du)*p)

func cayleyInverseCotangent*[T; N: static[int]; G, H](
  u: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of cay⁻¹ at u of sigma: 4 p† sigma p†
  let p = adj(inverse(general(u) + 1.0))
  4.0*(p*general(sigma)*p)

func dcay*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  e: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## dcay_x(e) = (1 - x/2)⁻¹ e (1 + x/2)⁻¹, with cayleyTangent(x, e) =
  ## dcay_x(e) cay(x)
  inverse(1.0 - 0.5*general(x))*general(e)*inverse(1.0 + 0.5*general(x))

func dcayInverse*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, G];
  e: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## dcay_x⁻¹(e) = (1 - x/2) e (1 + x/2)
  (1.0 - 0.5*general(x))*general(e)*(1.0 + 0.5*general(x))

{.pop.}

# Counts of real floating-point operations, as scalars.nim counts them: a
# shift 1 ± x/2 is n² real multiplies and n adds, and the inverses are those
# of inverses.nim for general matrices

func shiftFlops(n: int; complex: bool): int =
  n*n*realTimesFlops(complex) + n

template cayleyFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## cay(x): two shifts, an inverse and a product
  inverseFlops(Matrix[T, N]) + matrixProductFlops(N, isComplexType(T)) +
    2*shiftFlops(N, isComplexType(T))

template cayleyTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## q dx q: a shift, an inverse and two products
  inverseFlops(Matrix[T, N]) + 2*matrixProductFlops(N, isComplexType(T)) +
    shiftFlops(N, isComplexType(T))

template cayleyCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  cayleyTangentFlops(m)

template cayleyInverseFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## 2 (u - 1)(u + 1)⁻¹: two shifts by one, an inverse, a product, a scaling
  inverseFlops(Matrix[T, N]) + matrixProductFlops(N, isComplexType(T)) +
    N*N*realTimesFlops(isComplexType(T)) + 2*N

template cayleyInverseTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## 4 p du p: a shift by one, an inverse, two products and a scaling
  inverseFlops(Matrix[T, N]) + 2*matrixProductFlops(N, isComplexType(T)) +
    N*N*realTimesFlops(isComplexType(T)) + N

template cayleyInverseCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  cayleyInverseTangentFlops(m)

template dcayFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## (1 - x/2)⁻¹ e (1 + x/2)⁻¹: two shifts, two inverses and two products
  2*inverseFlops(Matrix[T, N]) + 2*matrixProductFlops(N, isComplexType(T)) +
    2*shiftFlops(N, isComplexType(T))

template dcayInverseFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## (1 - x/2) e (1 + x/2): two shifts and two products
  2*matrixProductFlops(N, isComplexType(T)) + 2*shiftFlops(N, isComplexType(T))
