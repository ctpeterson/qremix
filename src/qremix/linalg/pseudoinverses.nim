#[
file: src/qremix/linalg/pseudoinverses.nim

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

## The pseudo-inverse, least-squares solutions and condition numbers of site
## matrices, from the singular value decomposition, in double precision.
##
##   let p = pseudoInverse(a)        # a p a = a, p a p = p
##   let x = leastSquares(a, b)      # the shortest x minimizing |a x - b|
##   let k = conditionNumber(a)      # largest/smallest singular value
##
## Singular values below rcond times the largest count as zero. By default
## rcond is N ε of the precision of a, so that a single precision matrix is
## not inverted on its rounding.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/basics
import qremix/linalg/eigensystems

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func pseudoInverseOf*[T; N: static[int]](
  x: Matrix[T, N];
  rcond: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## v s⁺ u† in the working precision of x
  var
    u, v = x
    s = default(Vector[typeof(realComponent(x.data[0][0])), N])

  oneSidedJacobi(x, u, s, v, WithVectors)

  let limit = rcond*s.data[0]
  var inverted = s

  for i in 0..<N:
    inverted.data[i] = remixChoose(limit < s.data[i], inv(s.data[i]),
                                   realConstant(T, 0.0))
  for i in 0..<N:
    for j in 0..<N:
      var sum = default(T)

      for k in 0..<N:
        sum = sum + (inverted.data[k]*v.data[i][k])*conj(u.data[j][k])
      result.data[i][j] = sum

func pseudoInverse*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  rcond: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The Moore-Penrose pseudo-inverse a⁺ = v s⁺ u† from the singular value
  ## decomposition a = u s v† (Golub and Van Loan, "Matrix Computations", 4th
  ## ed. (2013), section 5.5.2), with the singular values below rcond times
  ## the largest taken as zero, in double precision. a⁻¹ where a is well
  ## conditioned; adj(a) for a matrix of a group.
  when G is LieGroup: adj(general(a))
  else:
    convertPrecision(Matrix[T, N], pseudoInverseOf(general(widen(a)), rcond))

func pseudoInverse*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## pseudoInverse(a, N ε), with ε that of the precision of a
  pseudoInverse(a, float64(N)*epsilonOf(T))

func leastSquares*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  b: Vector[T, N];
  rcond: float64
): Vector[T, N] {.untyped, acceleratorInline.} =
  ## a⁺ b: the x of least |x| among those that minimize |a x - b| (Golub and
  ## Van Loan, "Matrix Computations", 4th ed. (2013), section 5.5), with
  ## singular values below rcond times the largest taken as zero, in double
  ## precision
  convertPrecision(Vector[T, N],
                   pseudoInverseOf(general(widen(a)), rcond)*widen(b))

func leastSquares*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  b: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  ## leastSquares(a, b, N ε), with ε that of the precision of a
  leastSquares(a, b, float64(N)*epsilonOf(T))

func leastSquares*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H];
  rcond: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## a⁺ b for each column of b
  convertPrecision(Matrix[T, N],
                   pseudoInverseOf(general(widen(a)), rcond)*
                     general(widen(b)))

func leastSquares*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  leastSquares(a, b, float64(N)*epsilonOf(T))

func conditionNumberInto*[T; N: static[int]; G; R](
  a: TaggedMatrix[T, N, G];
  k: var R
) {.untyped, acceleratorInline.} =
  ## k = conditionNumber(a)
  when G is LieGroup: k = realConstant(T, 1.0)
  else:
    let x = general(widen(a))
    var
      u, v = x
      s = default(Vector[typeof(realComponent(x.data[0][0])), N])

    oneSidedJacobi(x, u, s, v, WithoutVectors)

    let infinity = realConstant(typeof(s.data[0]), Inf)

    k = convertPrecision(R, remixChoose(s.data[N - 1] > 0.0,
                                        s.data[0]/s.data[N - 1], infinity))

template conditionNumber*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The condition number of a in the 2-norm, the ratio of its largest to its
  ## smallest singular value (Golub and Van Loan, "Matrix Computations", 4th
  ## ed. (2013), section 2.6.2): of order 1/ε or +∞ for a singular a, and 1
  ## for a matrix of a group. A real number, Real[P] or Word[Real[P], L].
  block:
    var k = default(typeof(realComponent(a.data[0][0])))

    conditionNumberInto(a, k)
    k

{.pop.}

# Operation counts

template pseudoInverseFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of pseudoInverse for one site of type m
  when G is LieGroup: 0
  else:
    oneSidedJacobiFlops(N, isComplexType(T), true) + 1 + N +
      N*N*N*(realTimesFlops(isComplexType(T)) +
             multiplyAddFlops(isComplexType(T)))

template leastSquaresFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  columns: int = 1
): int {.untyped.} =
  ## For a right-hand side of that many columns
  pseudoInverseFlops(m) + columns*N*N*multiplyAddFlops(isComplexType(T))

template conditionNumberFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when G is LieGroup: 0
  else: oneSidedJacobiFlops(N, isComplexType(T), false) + 1
