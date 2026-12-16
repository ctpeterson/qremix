#[
file: src/qremix/linalg/inverses.nim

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

## Determinants, adjugates, inverses and linear solves of site matrices, the
## characteristic polynomial, and the logarithm of the determinant with its
## tangent and cotangent. A matrix of a group is inverted by its adjoint, as
## its tag says it is unitary or orthogonal. Others take closed forms up to
## N = 4, which are those of QEX's matinv (https://github.com/jcosborn/qex),
## and LU with partial pivoting beyond; half and single precision is
## computed in double precision. See ATTRIBUTION.md.
##
##   let d = determinant(a)
##   let x = solve(a, b)            # a x = b
##   let ai = inverse(u)            # adj(u), of the group of u
##   let g = logDeterminantCotangent(a, sigma)  # sigma (a⁻¹)†

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/basics
import qremix/linalg/factorizations

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

# Closed forms, after QEX's matinv. The 2 by 2 minors of the top and bottom
# rows of a 4 by 4 matrix give its determinant and adjugate (Laplace
# expansion).

func determinantOf*[T; N: static[int]](
  x: Matrix[T, N]
): T {.untyped, acceleratorInline.} =
  ## det x in the working precision of x
  when N == 1: x.data[0][0]
  elif N == 2: x.data[0][0]*x.data[1][1] - x.data[0][1]*x.data[1][0]
  elif N == 3:
    (x.data[0][0]*x.data[1][1] - x.data[0][1]*x.data[1][0])*x.data[2][2] +
      (x.data[0][2]*x.data[1][0] - x.data[0][0]*x.data[1][2])*x.data[2][1] +
      (x.data[0][1]*x.data[1][2] - x.data[0][2]*x.data[1][1])*x.data[2][0]
  elif N == 4:
    let
      s0 = x.data[0][0]*x.data[1][1] - x.data[1][0]*x.data[0][1]
      s1 = x.data[0][0]*x.data[1][2] - x.data[1][0]*x.data[0][2]
      s2 = x.data[0][0]*x.data[1][3] - x.data[1][0]*x.data[0][3]
      s3 = x.data[0][1]*x.data[1][2] - x.data[1][1]*x.data[0][2]
      s4 = x.data[0][1]*x.data[1][3] - x.data[1][1]*x.data[0][3]
      s5 = x.data[0][2]*x.data[1][3] - x.data[1][2]*x.data[0][3]
      c5 = x.data[2][2]*x.data[3][3] - x.data[3][2]*x.data[2][3]
      c4 = x.data[2][1]*x.data[3][3] - x.data[3][1]*x.data[2][3]
      c3 = x.data[2][1]*x.data[3][2] - x.data[3][1]*x.data[2][2]
      c2 = x.data[2][0]*x.data[3][3] - x.data[3][0]*x.data[2][3]
      c1 = x.data[2][0]*x.data[3][2] - x.data[3][0]*x.data[2][2]
      c0 = x.data[2][0]*x.data[3][1] - x.data[3][0]*x.data[2][1]
    s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0
  else:
    var
      w = x
      order = default(Vector[typeof(realComponent(x.data[0][0])), N])
      sign = constant(T, 1.0)
      unused = default(Vector[T, N])

    eliminate(w, unused, order, sign)
    for k in 0..<N: sign = sign*w.data[k][k]
    sign

func minor[T; N: static[int]](
  x: Matrix[T, N];
  row, col: int
): Matrix[T, N - 1] {.untyped, acceleratorInline.} =
  for i in 0..<N - 1:
    for j in 0..<N - 1:
      result.data[i][j] =
        x.data[if i < row: i else: i + 1][if j < col: j else: j + 1]

func adjugateOf*[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The adjugate of x, the transpose of its cofactors, in the working
  ## precision of x: adj(x) x = det(x) 1 for every x, singular or not
  when N == 1: result.data[0][0] = constant(T, 1.0)
  elif N == 2:
    result.data[0][0] = x.data[1][1]
    result.data[0][1] = -x.data[0][1]
    result.data[1][0] = -x.data[1][0]
    result.data[1][1] = x.data[0][0]
  elif N == 3:
    result.data[0][0] = x.data[1][1]*x.data[2][2] - x.data[1][2]*x.data[2][1]
    result.data[0][1] = x.data[2][1]*x.data[0][2] - x.data[2][2]*x.data[0][1]
    result.data[0][2] = x.data[0][1]*x.data[1][2] - x.data[0][2]*x.data[1][1]
    result.data[1][0] = x.data[1][2]*x.data[2][0] - x.data[1][0]*x.data[2][2]
    result.data[1][1] = x.data[2][2]*x.data[0][0] - x.data[2][0]*x.data[0][2]
    result.data[1][2] = x.data[0][2]*x.data[1][0] - x.data[0][0]*x.data[1][2]
    result.data[2][0] = x.data[1][0]*x.data[2][1] - x.data[1][1]*x.data[2][0]
    result.data[2][1] = x.data[2][0]*x.data[0][1] - x.data[2][1]*x.data[0][0]
    result.data[2][2] = x.data[0][0]*x.data[1][1] - x.data[0][1]*x.data[1][0]
  elif N == 4:
    let
      s0 = x.data[0][0]*x.data[1][1] - x.data[1][0]*x.data[0][1]
      s1 = x.data[0][0]*x.data[1][2] - x.data[1][0]*x.data[0][2]
      s2 = x.data[0][0]*x.data[1][3] - x.data[1][0]*x.data[0][3]
      s3 = x.data[0][1]*x.data[1][2] - x.data[1][1]*x.data[0][2]
      s4 = x.data[0][1]*x.data[1][3] - x.data[1][1]*x.data[0][3]
      s5 = x.data[0][2]*x.data[1][3] - x.data[1][2]*x.data[0][3]
      c5 = x.data[2][2]*x.data[3][3] - x.data[3][2]*x.data[2][3]
      c4 = x.data[2][1]*x.data[3][3] - x.data[3][1]*x.data[2][3]
      c3 = x.data[2][1]*x.data[3][2] - x.data[3][1]*x.data[2][2]
      c2 = x.data[2][0]*x.data[3][3] - x.data[3][0]*x.data[2][3]
      c1 = x.data[2][0]*x.data[3][2] - x.data[3][0]*x.data[2][2]
      c0 = x.data[2][0]*x.data[3][1] - x.data[3][0]*x.data[2][1]
    result.data[0][0] = x.data[1][1]*c5 - x.data[1][2]*c4 + x.data[1][3]*c3
    result.data[0][1] = x.data[0][2]*c4 - x.data[0][1]*c5 - x.data[0][3]*c3
    result.data[0][2] = x.data[3][1]*s5 - x.data[3][2]*s4 + x.data[3][3]*s3
    result.data[0][3] = x.data[2][2]*s4 - x.data[2][1]*s5 - x.data[2][3]*s3
    result.data[1][0] = x.data[1][2]*c2 - x.data[1][0]*c5 - x.data[1][3]*c1
    result.data[1][1] = x.data[0][0]*c5 - x.data[0][2]*c2 + x.data[0][3]*c1
    result.data[1][2] = x.data[3][2]*s2 - x.data[3][0]*s5 - x.data[3][3]*s1
    result.data[1][3] = x.data[2][0]*s5 - x.data[2][2]*s2 + x.data[2][3]*s1
    result.data[2][0] = x.data[1][0]*c4 - x.data[1][1]*c2 + x.data[1][3]*c0
    result.data[2][1] = x.data[0][1]*c2 - x.data[0][0]*c4 - x.data[0][3]*c0
    result.data[2][2] = x.data[3][0]*s4 - x.data[3][1]*s2 + x.data[3][3]*s0
    result.data[2][3] = x.data[2][1]*s2 - x.data[2][0]*s4 - x.data[2][3]*s0
    result.data[3][0] = x.data[1][1]*c1 - x.data[1][0]*c3 - x.data[1][2]*c0
    result.data[3][1] = x.data[0][0]*c3 - x.data[0][1]*c1 + x.data[0][2]*c0
    result.data[3][2] = x.data[3][1]*s1 - x.data[3][0]*s3 - x.data[3][2]*s0
    result.data[3][3] = x.data[2][0]*s3 - x.data[2][1]*s1 + x.data[2][2]*s0
  else:
    for i in 0..<N:
      for j in 0..<N:
        let d = determinantOf(minor(x, i, j))

        result.data[j][i] = if (i + j) mod 2 == 0: d else: -d

func inverseOf*[T; N: static[int]](x: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## x⁻¹ in the working precision of x
  when N <= 4:
    let adjugate = adjugateOf(x)
    var d = x.data[0][0]*adjugate.data[0][0]

    for i in 1..<N: d = d + x.data[0][i]*adjugate.data[i][0]
    result = adjugate*inv(d)
  else:
    var
      w = x
      order = default(Vector[typeof(realComponent(x.data[0][0])), N])
      sign = constant(T, 1.0)

    result = identity(Matrix[T, N])
    eliminate(w, result, order, sign)
    substituteBackward(w, result)

func solveOf*[T; N: static[int]; B](
  x: Matrix[T, N];
  b: B
): B {.untyped, acceleratorInline.} =
  ## y with x y = b, for a vector or a matrix b, in the working precision
  var
    w = x
    order = default(Vector[typeof(realComponent(x.data[0][0])), N])
    sign = constant(T, 1.0)

  result = b
  eliminate(w, result, order, sign)
  substituteBackward(w, result)

func determinant*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): T {.untyped, acceleratorInline.} =
  ## det m, by the closed forms of QEX up to N = 4 and by LU with partial
  ## pivoting (Golub and Van Loan, "Matrix Computations", 4th ed. (2013),
  ## section 3.4) beyond, in double precision. Computed from the numbers for
  ## every set, so that it also measures how far a matrix has left its group.
  convertPrecision(T, determinantOf(general(widen(m))))

func adjugate*[T; N: static[int]; G](m: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The adjugate, with adjugate(m)*m = determinant(m), defined for singular
  ## m too: the closed forms of QEX up to N = 4, and beyond, cofactors that
  ## are determinants of minors by LU (Golub and Van Loan, section 3.4)
  convertPrecision(Matrix[T, N], adjugateOf(general(widen(m))))

func inverse*[T; N: static[int]; G: LieGroup](
  m: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## m⁻¹. For a matrix of a group, which is unitary or orthogonal, it is
  ## adj(m), in the group. Others take adjugate/determinant up to N = 4 and
  ## beyond Gaussian elimination with partial pivoting, then back
  ## substitution on the identity (Golub and Van Loan, "Matrix
  ## Computations", 4th ed. (2013), section 3.4), in double precision, of m
  ## divided by its largest number, so that neither tiny nor huge m
  ## overflows; a singular m gives infinities or NaN.
  adj(m)

func inverse*[T; N: static[int]; G](m: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  let
    x = general(widen(m))
    s = scaleOf(x)

  convertPrecision(Matrix[T, N], inverseOf(x/s)/s)

func solve*[T; N: static[int]; G: LieGroup](
  a: TaggedMatrix[T, N, G];
  b: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  ## x with a x = b, for a vector or a matrix b: adj(a) b for a matrix of a
  ## group, and otherwise Gaussian elimination with partial pivoting (Golub
  ## and Van Loan, "Matrix Computations", 4th ed. (2013), section 3.4) in
  ## double precision, of a divided by its largest number s, which gives
  ## s x, so that neither tiny nor huge a overflows
  adj(a)*b

func solve*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  b: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  let
    x = general(widen(a))
    s = scaleOf(x)

  convertPrecision(Vector[T, N], solveOf(x/s, widen(b))/s)

func solve*[T; N: static[int]; G: LieGroup; H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  adj(general(a))*general(b)

func solve*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  let
    x = general(widen(a))
    s = scaleOf(x)

  convertPrecision(Matrix[T, N], solveOf(x/s, general(widen(b)))/s)

func characteristicOf[T; N: static[int]](x: Matrix[T, N]): Vector[T, N + 1] {.
  untyped, acceleratorInline
.} =
  result.data[N] = constant(T, 1.0)
  when N == 1: result.data[0] = -x.data[0][0]
  elif N == 2:
    result.data[1] = -trace(x)
    result.data[0] = determinantOf(x)
  elif N == 3:
    result.data[2] = -trace(x)
    result.data[1] = trace(adjugateOf(x))
    result.data[0] = -determinantOf(x)
  else:
    var product = x

    result.data[N - 1] = -trace(product)
    for k in 2..N:
      product = x*(product + result.data[N - k + 1])
      result.data[N - k] = -trace(product)/float64(k)

func characteristicPolynomial*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): Vector[T, N + 1] {.untyped, acceleratorInline.} =
  ## The coefficients c of det(λ - m) = Σ_k c[k] λ^k, with c[N] = 1: closed
  ## forms up to N = 3 and the Faddeev-LeVerrier recursion beyond (see
  ## Gantmacher, "The Theory of Matrices", Vol. 1 (1959), Chapter IV), in
  ## double precision. The recursion loses accuracy for large N and widely
  ## spread eigenvalues.
  convertPrecision(Vector[T, N + 1], characteristicOf(general(widen(m))))

func logDeterminantOf[T; N: static[int]](
  x: Matrix[T, N]
): T {.untyped, acceleratorInline.} =
  let
    scale = scaleOf(x)
    d = determinantOf(x/scale)
    shift = float64(N)*ln(scale)

  # Adding 0 turns a negative zero imaginary part positive, so that a
  # negative real determinant has the principal logarithm, with +iπ
  when isComplexType(T): ln(d + constant(T, 0.0)) + element(T, shift)
  else: ln(abs(d)) + shift

func logDeterminant*[T; N: static[int]; G](m: TaggedMatrix[T, N, G]): T {.
  untyped, acceleratorInline
.} =
  ## ln det m: the principal logarithm of the determinant for complex m,
  ## and ln |det m| for real m. m is scaled by its largest number first, so
  ## that the determinant neither overflows nor underflows where its
  ## logarithm is finite. Computed in double precision.
  convertPrecision(T, logDeterminantOf(general(widen(m))))

func logDeterminantTangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[T, N, H]
): T {.untyped, acceleratorInline.} =
  ## The tangent of logDeterminant at m along dm, tr(m⁻¹ dm) (Jacobi's
  ## formula; Magnus and Neudecker, "Matrix Differential Calculus" (1988),
  ## chapter 8)
  trace(general(inverse(m))*general(dm))

func logDeterminantCotangent*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G];
  sigma: T
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of logDeterminant at m for the cotangent sigma of its
  ## value: sigma (m⁻¹)†, the adjoint of the tangent under Re(conj(a) b)
  ## and Re tr(a† b)
  adj(general(inverse(m)))*sigma

{.pop.}

# Operation counts

func determinantFlops*(n: int; complex: bool): int =
  ## Real operations of the determinant of an n by n matrix
  let
    m = multiplyFlops(complex)
    a = addFlops(complex)

  case n
  of 1: 0
  of 2: 2*m + a
  of 3: 9*m + 5*a
  of 4: 30*m + 17*a
  else: luFlops(n, complex) + n*m

func adjugateFlops*(n: int; complex: bool): int =
  ## Real operations of the adjugate of an n by n matrix
  let
    m = multiplyFlops(complex)
    a = addFlops(complex)

  case n
  of 1, 2: 0
  of 3: 18*m + 9*a
  of 4: 72*m + 44*a
  else: n*n*determinantFlops(n - 1, complex)

func inverseFlops*(n: int; complex: bool): int =
  ## Real operations of the inverse of a general n by n matrix
  let
    m = multiplyFlops(complex)
    a = addFlops(complex)
    reciprocal = if complex: 6 else: 1

  if n <= 4: adjugateFlops(n, complex) + n*m + (n - 1)*a + reciprocal + n*n*m
  else:
    luFlops(n, complex) + triangularSolveFlops(n, n, true, complex) +
      triangularSolveFlops(n, n, false, complex)

template determinantFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of determinant for one site of type m
  determinantFlops(N, isComplexType(T))

template adjugateFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  adjugateFlops(N, isComplexType(T))

template inverseFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when G is LieGroup: 0
  else:
    inverseFlops(N, isComplexType(T)) + 2*N*N*realTimesFlops(isComplexType(T))

template solveFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  columns: int = 1
): int {.untyped.} =
  ## For a right-hand side of that many columns
  when G is LieGroup:
    columns*N*(N*multiplyFlops(isComplexType(T)) +
               (N - 1)*addFlops(isComplexType(T)))
  else:
    luFlops(N, isComplexType(T)) +
      triangularSolveFlops(N, columns, true, isComplexType(T)) +
      triangularSolveFlops(N, columns, false, isComplexType(T)) +
      (N + columns)*N*realTimesFlops(isComplexType(T))

template characteristicPolynomialFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when N <= 3:
    determinantFlops(N, isComplexType(T)) + adjugateFlops(N, isComplexType(T)) +
      (N - 1)*addFlops(isComplexType(T))
  else:
    (N - 1)*(matrixProductFlops(N, isComplexType(T)) +
             N*addFlops(isComplexType(T)) + 2) +
      N*addFlops(isComplexType(T))

template logDeterminantFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  N*N*realTimesFlops(isComplexType(T)) + 1 +
    determinantFlops(N, isComplexType(T)) + 3

template logDeterminantTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  inverseFlops(m) + N*N*multiplyAddFlops(isComplexType(T))

template logDeterminantCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  inverseFlops(m) + N*N*multiplyFlops(isComplexType(T))
