#[
file: src/qremix/linalg/factorizations.nim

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

## Factorizations of site matrices: LU with partial pivoting, Cholesky, and
## QR, with Gram-Schmidt orthonormalization as its Q. Each runs on SIMD words
## without branches: the pivot of each lane is chosen by masks, and a zero
## pivot or a zero column is handled by selection rather than a test. Half and
## single precision matrices are factorized in double precision and the
## factors rounded back.
##
##   let f = luDecomposition(a)          # f.permutation*a = f.lower*f.upper
##   let x = solve(f, b)                 # a x = b, for a vector or matrix b
##   let l = cholesky(h)                 # h = l l†, h Hermitian positive
##   let (q, r) = qrDecomposition(a)     # a = q r, r with real diagonal ≥ 0

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/basics

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  LuDecomposition*[T; N: static[int]] = object
    ## P a = L U: L lower triangular with a unit diagonal, U upper
    ## triangular, and P the permutation of rows that partial pivoting chose,
    ## whose determinant is sign
    lower*, upper*, permutation*: Matrix[T, N]
    sign*: T

  QrDecomposition*[T; N: static[int]] = object
    ## a = q r, with q unitary (orthogonal for real a) and r upper triangular
    ## with a real, non-negative diagonal
    q*, r*: Matrix[T, N]

{.push noinit.}

# Rows chosen by a mask: a bool at one site, or a mask of a word's lanes

func swapRows[T; N: static[int]; M](
  a: var Matrix[T, N];
  i, k: int;
  pick: M
) {.untyped, acceleratorInline.} =
  for j in 0..<N:
    let
      x = a.data[i][j]
      y = a.data[k][j]
    a.data[i][j] = remixChoose(pick, y, x)
    a.data[k][j] = remixChoose(pick, x, y)

func swapRows[T; N: static[int]; M](
  a: var Vector[T, N];
  i, k: int;
  pick: M
) {.untyped, acceleratorInline.} =
  let
    x = a.data[i]
    y = a.data[k]
  a.data[i] = remixChoose(pick, y, x)
  a.data[k] = remixChoose(pick, x, y)

func subtractRow[T; N: static[int]](
  a: var Matrix[T, N];
  i, k: int;
  factor: T
) {.untyped, acceleratorInline.} =
  for j in 0..<N: a.data[i][j] = a.data[i][j] - factor*a.data[k][j]

func subtractRow[T; N: static[int]](
  a: var Vector[T, N];
  i, k: int;
  factor: T
) {.untyped, acceleratorInline.} =
  a.data[i] = a.data[i] - factor*a.data[k]

func scaleRow[T; N: static[int]](
  a: var Matrix[T, N];
  i: int;
  factor: T
) {.untyped, acceleratorInline.} =
  for j in 0..<N: a.data[i][j] = a.data[i][j]*factor

func scaleRow[T; N: static[int]](
  a: var Vector[T, N];
  i: int;
  factor: T
) {.untyped, acceleratorInline.} =
  a.data[i] = a.data[i]*factor

template magnitude(x: untyped): untyped {.untyped.} =
  # |re| + |im|, which orders pivots as LAPACK does, without overflow
  abs(realComponent(x)) + abs(imagPart(x))

func eliminate*[T; N: static[int]; B; O](
  w: var Matrix[T, N];
  rhs: var B;
  order: var Vector[O, N];
  sign: var T
) {.untyped, acceleratorInline.} =
  ## Gaussian elimination with partial pivoting, in place: w becomes U above
  ## its diagonal and the multipliers of L below it, rhs (a vector or a
  ## matrix) becomes L⁻¹ P rhs, order the rows of the input in their new
  ## order and sign the determinant of P. Each lane picks the first row of
  ## largest |re| + |im|; a column with no nonzero pivot is skipped, so a
  ## singular matrix gives a zero on the diagonal of U and no NaN. Golub and
  ## Van Loan, "Matrix Computations", 4th ed. (2013), section 3.4.
  let zero = default(T)

  for k in 0..<N:
    var best = magnitude(w.data[k][k])

    for i in k + 1..<N: best = max(best, magnitude(w.data[i][k]))

    var taken = magnitude(w.data[k][k]) == best

    for i in k + 1..<N:
      let pick = magnitude(w.data[i][k]) == best and not taken

      taken = taken or pick
      swapRows(w, i, k, pick)
      swapRows(rhs, i, k, pick)
      swapRows(order, i, k, pick)
      sign = remixChoose(pick, -sign, sign)

    let
      pivot = w.data[k][k]
      reciprocal = remixChoose(best > 0.0, inv(pivot), zero)

    for i in k + 1..<N:
      let factor = w.data[i][k]*reciprocal

      w.data[i][k] = factor
      for j in k + 1..<N: w.data[i][j] = w.data[i][j] - factor*w.data[k][j]
      subtractRow(rhs, i, k, factor)

func substituteBackward*[T; N: static[int]; B](
  u: Matrix[T, N];
  rhs: var B
) {.untyped, acceleratorInline.} =
  ## rhs ← U⁻¹ rhs for the upper triangle U of u, a vector or a matrix
  for step in 0..<N:
    let i = N - 1 - step

    for j in i + 1..<N: subtractRow(rhs, i, j, u.data[i][j])
    scaleRow(rhs, i, inv(u.data[i][i]))

func substituteForward[T; N: static[int]; B](
  l: Matrix[T, N];
  rhs: var B
) {.untyped, acceleratorInline.} =
  # rhs ← L⁻¹ rhs for the unit lower triangle L of l
  for i in 0..<N:
    for j in 0..<i: subtractRow(rhs, i, j, l.data[i][j])

func factorLu[T; N: static[int]](a: Matrix[T, N]): LuDecomposition[T, N] {.
  untyped, acceleratorInline
.} =
  var
    w = a
    order = default(Vector[typeof(realComponent(a.data[0][0])), N])
    sign = constant(T, 1.0)
    unused = default(Vector[T, N])

  for i in 0..<N: order.data[i] = realConstant(T, float64(i))
  eliminate(w, unused, order, sign)
  for i in 0..<N:
    for j in 0..<N:
      let
        one = constant(T, 1.0)
        zero = default(T)
      result.lower.data[i][j] =
        if j < i: w.data[i][j] elif j == i: one else: zero
      result.upper.data[i][j] = if j < i: zero else: w.data[i][j]
      result.permutation.data[i][j] =
        remixChoose(order.data[i] == realConstant(T, float64(j)), one, zero)
  result.sign = sign

func luDecomposition*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): LuDecomposition[T, N] {.untyped, acceleratorInline.} =
  ## LU decomposition with partial pivoting, P a = L U, by Gaussian
  ## elimination (Golub and Van Loan, "Matrix Computations", 4th ed. (2013),
  ## section 3.4), in double precision. Each lane of a word has its own
  ## pivots. A singular a gives a U with zeros on its diagonal.
  let f = factorLu(general(widen(a)))

  result.lower = convertPrecision(Matrix[T, N], f.lower)
  result.upper = convertPrecision(Matrix[T, N], f.upper)
  result.permutation = convertPrecision(Matrix[T, N], f.permutation)
  result.sign = convertPrecision(T, f.sign)

func determinant*[T; N: static[int]](f: LuDecomposition[T, N]): T {.
  untyped, acceleratorInline
.} =
  ## det a = sign of P × the product of the diagonal of U
  result = f.sign
  for i in 0..<N: result = result*f.upper.data[i][i]

func solve*[T; N: static[int]](
  f: LuDecomposition[T, N];
  b: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  ## x with a x = b, from the LU decomposition of a
  result = f.permutation*b
  substituteForward(f.lower, result)
  substituteBackward(f.upper, result)

func solve*[T; N: static[int]; G](
  f: LuDecomposition[T, N];
  b: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## x with a x = b for a matrix b
  result = f.permutation*b
  substituteForward(f.lower, result)
  substituteBackward(f.upper, result)

func factorCholesky*[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The Cholesky factor of a Hermitian a, in its working precision
  result = default(Matrix[T, N])
  for j in 0..<N:
    var d = realComponent(a.data[j][j])

    for k in 0..<j: d = d - norm2(result.data[j][k])

    let
      ljj = sqrt(max(d, realConstant(T, 0.0)))
      reciprocal = remixChoose(ljj > 0.0, inv(ljj), realConstant(T, 0.0))

    result.data[j][j] = element(T, ljj)
    for i in j + 1..<N:
      var s = a.data[i][j]

      for k in 0..<j: s = s - result.data[i][k]*conj(result.data[j][k])
      result.data[i][j] = s*reciprocal

func cholesky*[T; N: static[int]; G](a: TaggedMatrix[T, N, G]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The lower triangular L with a = L L† and a real, non-negative diagonal,
  ## for a Hermitian positive semidefinite a, of which only the lower
  ## triangle is read (Golub and Van Loan, "Matrix Computations", 4th ed.
  ## (2013), section 4.2), in double precision. Where a pivot is not
  ## positive, its column of L is zero, which keeps L L† = a for a
  ## semidefinite a; an indefinite a is not detected.
  convertPrecision(Matrix[T, N], factorCholesky(general(widen(a))))

template maxAbs*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The largest |re| or |im| of the numbers of a
  block:
    let x = a
    var s = abs(realComponent(x.data[0][0]))

    for i in 0..<N:
      for j in 0..<N:
        s = max(s, abs(realComponent(x.data[i][j])))
        when isComplexType(T): s = max(s, abs(imagPart(x.data[i][j])))
    s

template scaleOf*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## maxAbs(a), or 1 where a is zero: a scale to divide a by
  block:
    let s = maxAbs(a)

    remixChoose(s > 0.0, s, realConstant(T, 1.0))

func factorQr*[T; N: static[int]](
  a: Matrix[T, N];
  q: var Matrix[T, N];
  r: var Matrix[T, N]
) {.untyped, acceleratorInline.} =
  ## Householder QR in the working precision of a: a = q r, with the
  ## diagonal of r real and non-negative
  let
    scale = scaleOf(a)
    zero = realConstant(T, 0.0)
    one = constant(T, 1.0)
  var v = default(Vector[T, N])

  r = a/scale
  q = identity(Matrix[T, N])
  for k in 0..<N - 1:
    var alpha2 = zero

    for i in k..<N: alpha2 = alpha2 + norm2(r.data[i][k])

    let
      alpha = sqrt(alpha2)
      x0 = r.data[k][k]
      size = sqrt(norm2(x0))
      phase = remixChoose(size > 0.0, x0*inv(size), one)
      length2 = 2.0*alpha*(alpha + size)
      beta = remixChoose(length2 > 0.0, 2.0/length2, zero)

    v.data[k] = x0 + phase*alpha
    for i in k + 1..<N: v.data[i] = r.data[i][k]
    for j in k..<N:
      var s = default(T)

      for i in k..<N: s = s + conj(v.data[i])*r.data[i][j]
      s = beta*s
      for i in k..<N: r.data[i][j] = r.data[i][j] - s*v.data[i]
    for i in 0..<N:
      var s = default(T)

      for l in k..<N: s = s + q.data[i][l]*v.data[l]
      s = beta*s
      for l in k..<N: q.data[i][l] = q.data[i][l] - s*conj(v.data[l])
  for k in 0..<N:
    let
      d = r.data[k][k]
      size = sqrt(norm2(d))
      phase = remixChoose(size > 0.0, d*inv(size), one)

    for j in 0..<N: r.data[k][j] = conj(phase)*r.data[k][j]*scale
    for i in 0..<N: q.data[i][k] = q.data[i][k]*phase

func qrDecomposition*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): QrDecomposition[T, N] {.untyped, acceleratorInline.} =
  ## a = q r by Householder reflections (Golub and Van Loan, "Matrix
  ## Computations", 4th ed. (2013), section 5.2), in double precision, with
  ## the diagonal of r made real and non-negative. q is unitary for every a:
  ## a column of a that depends on those before it gives a zero on the
  ## diagonal of r and a column of q that completes the basis.
  var q, r = default(Matrix[typeof(widen(a.data[0][0])), N])

  factorQr(general(widen(a)), q, r)
  result.q = convertPrecision(Matrix[T, N], q)
  result.r = convertPrecision(Matrix[T, N], r)

func gramSchmidt*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## The columns of a made orthonormal in their order: column k is the unit
  ## vector in the span of columns 0..k orthogonal to those before it, with
  ## a positive component along column k of a. This is the q of
  ## `qrDecomposition`, computed by Householder reflections rather than
  ## classical Gram-Schmidt (Golub and Van Loan, sections 5.2.7-5.2.8), so
  ## that it is unitary even when the columns of a are dependent.
  qrDecomposition(a).q

{.pop.}

# Operation counts

func luFlops*(n: int; complex: bool): int =
  ## Real operations of Gaussian elimination with partial pivoting
  result = 0
  for k in 0..<n:
    let rest = n - k - 1

    if complex: result += (n - k) + 6
    else: result += 1
    result += rest*multiplyFlops(complex) + rest*rest*multiplyAddFlops(complex)

func triangularSolveFlops*(n, columns: int; unit, complex: bool): int =
  ## Real operations of a triangular solve with that many right-hand sides
  let divisions = if unit: 0 else: n*((if complex: 6 else: 1) +
                                      columns*multiplyFlops(complex))

  columns*(n*(n - 1) div 2)*multiplyAddFlops(complex) + divisions

func householderQrFlops*(n: int; complex: bool): int =
  ## Real operations of Householder QR, with q formed and phases fixed
  result = n*n*realTimesFlops(complex)
  for k in 0..<n - 1:
    let m = n - k

    result += m*modulusSquaredFlops(complex) + 1 + 3 + 3 + 3 + 1
    result += m*(m*multiplyAddFlops(complex) + realTimesFlops(complex) +
                 m*multiplyAddFlops(complex))
    result += n*(m*multiplyAddFlops(complex) + realTimesFlops(complex) +
                 m*multiplyAddFlops(complex))
  result += n*(4 + n*(multiplyFlops(complex) + realTimesFlops(complex)) +
               n*multiplyFlops(complex))

func choleskyFlops*(n: int; complex: bool): int =
  ## Real operations of the Cholesky factorization
  result = 0
  for j in 0..<n:
    result += j*modulusSquaredFlops(complex) + 2
    result += (n - j - 1)*(j*multiplyAddFlops(complex) +
                           realTimesFlops(complex))

template luDecompositionFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of luDecomposition for one site of type m
  luFlops(N, isComplexType(T))

template choleskyFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  choleskyFlops(N, isComplexType(T))

template qrDecompositionFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  householderQrFlops(N, isComplexType(T))

template gramSchmidtFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  householderQrFlops(N, isComplexType(T))
