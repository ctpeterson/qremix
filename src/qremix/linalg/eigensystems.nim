#[
file: src/qremix/linalg/eigensystems.nim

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

## Eigenvalues, eigenvectors and singular values of site matrices, and the
## Sylvester equation h x + x h = c that derivatives of matrix functions
## lead to. Every algorithm runs on SIMD words without branches, with fixed
## iteration counts, in double precision for half and single precision
## matrices, and gives finite answers for singular, degenerate and zero
## input:
##
## - Hermitian eigenvalues in closed form for N ≤ 3 (as Grid-HISQ's
##   MatrixMath, https://github.com/ctpeterson/Grid-HISQ), and by cyclic
##   Jacobi rotations for larger N and for eigenvectors;
## - singular values and vectors by one-sided Jacobi rotations, as
##   MatrixMath's svd;
## - eigenvalues of any complex matrix by the shifted QR algorithm, and the
##   eigenphases of unitary matrices from them.
##
## The design of these follows Grid-HISQ's MatrixMath, in a fork of Grid
## (https://github.com/paboyle/Grid); see ATTRIBUTION.md.
##
## Per site, the closed eigenvalues for N = 3 are about 5 times faster than
## Jacobi's on a CPU and 4 times on a GPU, and for N = 2 about as fast and
## 1.1 times. The closed Sylvester solutions are 1.5 (N = 2) and 3.2 (N = 3)
## times faster than the eigensystem on a CPU, but on a GPU 0.7 to 0.9
## times as fast.
##
##   let e = eigenvalues(h)               # ascending, h Hermitian
##   let s = eigensystem(h)   # h = s.vectors diag(s.values) s.vectors†
##   let d = singularValueDecomposition(a) # a = d.u diag(d.values) d.v†
##   let phases = eigenphases(u)          # ascending, in (-π, π]

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/inverses

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  HermitianEigensystem*[T, R; N: static[int]] = object
    ## h = vectors diag(values) vectors†, with the values ascending and the
    ## eigenvectors orthonormal columns, each determined up to a phase
    values*: Vector[R, N]
    vectors*: Matrix[T, N]

  SingularValueDecomposition*[T, R; N: static[int]] = object
    ## a = u diag(values) v†, with u and v unitary (orthogonal for real a)
    ## and the singular values descending and non-negative
    u*: Matrix[T, N]
    values*: Vector[R, N]
    v*: Matrix[T, N]

  WithVectors* = object
    ## Tells a worker below to compute eigenvectors or singular vectors too
  WithoutVectors* = object
    ## Tells a worker below to compute values alone

const
  machineEpsilon* = 2.220446049250313e-16
    ## Of double precision, in which these algorithms work
  qrIterations = 14
    ## QR steps for each eigenvalue that the shifted QR algorithm deflates
  degenerateLimit = 1e-4
    ## Where 1 - |cos 3φ| is smaller, the closed form for N = 3 leaves its
    ## eigenvalues to Jacobi rotations

func jacobiSweeps*(n: int): int {.acceleratorInline.} =
  ## Sweeps of cyclic Jacobi rotations for an n by n Hermitian matrix: one
  ## more than random, graded and clustered spectra need to reach rounding
  if n <= 2: 1 elif n == 3: 5 elif n == 4: 6 elif n <= 8: 8
  elif n <= 16: 9 else: 12

func svdSweeps*(n: int): int {.acceleratorInline.} =
  ## Sweeps of one-sided Jacobi rotations for an n by n matrix, chosen as
  ## jacobiSweeps is
  if n <= 2: 2 elif n == 3: 5 elif n == 4: 6 elif n <= 6: 7
  elif n <= 10: 8 elif n <= 16: 9 else: 12

{.push noinit.}

template exchange(a, b, pick: untyped) {.untyped.} =
  block:
    let
      x = a
      y = b
    a = remixChoose(pick, y, x)
    b = remixChoose(pick, x, y)

func exchangeColumns[T; N: static[int]; M](
  m: var Matrix[T, N];
  i, j: int;
  pick: M
) {.untyped, acceleratorInline.} =
  for k in 0..<N: exchange(m.data[k][i], m.data[k][j], pick)

template columnLength(m, j: untyped): untyped {.untyped.} =
  block:
    var s = norm2(m.data[0][j])

    for i in 1..<m.data.len: s = s + norm2(m.data[i][j])
    sqrt(s)

func scaleColumn[T; N: static[int]; R](
  m: var Matrix[T, N];
  j: int;
  factor: R
) {.untyped, acceleratorInline.} =
  for i in 0..<N: m.data[i][j] = factor*m.data[i][j]

func sortValues*[T; N: static[int]; R; V](
  e: var Vector[R, N];
  v: var Matrix[T, N];
  vectors: typedesc[V]
) {.untyped, acceleratorInline.} =
  ## Sort e into ascending order by exchanges of neighbours, and with
  ## WithVectors the columns of v with it
  for round in 0..<N - 1:
    for i in 0..<N - 1 - round:
      let pick = e.data[i + 1] < e.data[i]

      exchange(e.data[i], e.data[i + 1], pick)
      when V is WithVectors: exchangeColumns(v, i, i + 1, pick)

# Hermitian eigenvalues in closed form

func closedEigenvalues*[T; N: static[int]; R; M](
  h: Matrix[T, N];
  e: var Vector[R, N];
  ok: var M
) {.untyped, acceleratorInline.} =
  ## The eigenvalues of a Hermitian h with N ≤ 3, ascending, in the working
  ## precision of h. N = 3 takes the trigonometric solution of the
  ## characteristic cubic (Smith, Commun. ACM 4 (1961) 168), as Grid-HISQ's
  ## hermEigs does; ok is false where two eigenvalues are so close that its
  ## arccosine may have lost accuracy.
  when N == 1:
    e.data[0] = realComponent(h.data[0][0])
    ok = allLanes(e.data[0], true)
  elif N == 2:
    let
      a = realComponent(h.data[0][0])
      d = realComponent(h.data[1][1])
      scale = max(scaleOf(h), max(abs(a), abs(d)))
      mean = 0.5*(a + d)
      half = 0.5*(a - d)/scale
      z = 0.5*(h.data[0][1] + conj(h.data[1][0]))*inv(scale)
      r = sqrt(half*half + norm2(z))*scale

    e.data[0] = mean - r
    e.data[1] = mean + r
    ok = allLanes(r, true)
  elif N == 3:
    let
      scale = scaleOf(h)
      q = h*inv(scale)
      mean = (realComponent(q.data[0][0]) + realComponent(q.data[1][1]) +
              realComponent(q.data[2][2]))/3.0
      b = q - element(T, mean)
      p = sqrt(norm2(b)/6.0)
      p3 = p*p*p
      half = 0.5*realComponent(determinantOf(b))
      cube = remixChoose(p3 > 0.0, p3, realConstant(T, 1.0))
      x = clamp(half/cube, realConstant(T, -1.0), realConstant(T, 1.0))
      phi = acos(x)/3.0
      big = mean + 2.0*p*cos(phi)
      small = mean + 2.0*p*cos(phi + 2.0943951023931957)
      middle = 3.0*mean - big - small

    e.data[0] = small*scale
    e.data[1] = middle*scale
    e.data[2] = big*scale
    ok = abs(x) < 1.0 - degenerateLimit
  else: {.error: "closed forms are for N ≤ 3".}

# Cyclic Jacobi rotations

func jacobiEigensystem*[T; N: static[int]; R; V](
  h: Matrix[T, N];
  e: var Vector[R, N];
  v: var Matrix[T, N];
  vectors: typedesc[V]
) {.untyped, acceleratorInline.} =
  ## The eigenvalues of a Hermitian h, ascending, and with WithVectors its
  ## eigenvectors as the columns of v, by cyclic Jacobi rotations (Jacobi,
  ## J. Reine Angew. Math. 30 (1846) 51; Golub and Van Loan, "Matrix
  ## Computations", 4th ed. (2013), section 8.5), with the complex rotation
  ## that a phase reduces to a real one, a fixed number of sweeps, and the
  ## scale-free rotation angle of Rutishauser (Numer. Math. 9 (1966) 1). h
  ## is scaled by its largest number first. An element
  ## already negligible, below 1e-140 of that, is not rotated.
  let
    scale = scaleOf(h)
    zero = realConstant(T, 0.0)
    one = constant(T, 1.0)
  var a = h*inv(scale)

  v = identity(Matrix[T, N])
  for sweep in 0..<jacobiSweeps(N):
    for p in 0..<N - 1:
      for q in p + 1..<N:
        let
          ap = realComponent(a.data[p][p])
          aq = realComponent(a.data[q][q])
          c = a.data[p][q]
          c2 = norm2(c)
          skip = c2 < 1e-280
          size = sqrt(c2)
          d = aq - ap
          denominator = abs(d) + sqrt(d*d + 4.0*c2)
          t = remixChoose(skip, zero, 2.0*size*sign(d)/denominator)
          cs = rsqrt(1.0 + t*t)
          w = remixChoose(skip, one, c*inv(size))
          ws = (t*cs)*w

        for k in 0..<N:
          let
            x = a.data[k][p]
            y = a.data[k][q]
          a.data[k][p] = cs*x - conj(ws)*y
          a.data[k][q] = ws*x + cs*y
        for k in 0..<N:
          let
            x = a.data[p][k]
            y = a.data[q][k]
          a.data[p][k] = cs*x - ws*y
          a.data[q][k] = conj(ws)*x + cs*y
        a.data[p][q] = default(T)
        a.data[q][p] = default(T)
        a.data[p][p] = element(T, ap - t*size)
        a.data[q][q] = element(T, aq + t*size)
        when V is WithVectors:
          for k in 0..<N:
            let
              x = v.data[k][p]
              y = v.data[k][q]
            v.data[k][p] = cs*x - conj(ws)*y
            v.data[k][q] = ws*x + cs*y
  for i in 0..<N: e.data[i] = realComponent(a.data[i][i])*scale
  sortValues(e, v, V)

template jacobiEigenvalues*[T; N: static[int]](
  h: Matrix[T, N]
): untyped {.untyped.} =
  ## The eigenvalues of a Hermitian h by Jacobi rotations, ascending
  block:
    let x = h
    var
      e = default(Vector[typeof(realComponent(x.data[0][0])), N])
      v = default(Matrix[T, N])

    jacobiEigensystem(x, e, v, WithoutVectors)
    e

func hermitianEigenvalues*[T; N: static[int]; R](
  h: Matrix[T, N];
  e: var Vector[R, N]
) {.untyped, acceleratorInline.} =
  ## The eigenvalues of a Hermitian h, ascending, in its working precision:
  ## closed forms up to N = 3, whose nearly degenerate sites fall back on
  ## Jacobi rotations, and Jacobi rotations beyond
  when N <= 3:
    var ok = allLanes(realComponent(h.data[0][0]), true)

    closedEigenvalues(h, e, ok)
    when N == 3: fallBack(ok, e, jacobiEigenvalues, h)
  else:
    var v = default(Matrix[T, N])

    jacobiEigensystem(h, e, v, WithoutVectors)

func eigenvaluesInto*[T; N: static[int]; G; R](
  h: TaggedMatrix[T, N, G];
  e: var Vector[R, N]
) {.untyped, acceleratorInline.} =
  ## e = eigenvalues(h), for a known type of e
  when G is LieGroup:
    {.error: "a matrix of a group has eigenphases, not Hermitian eigenvalues".}
  let x = hermitianPart(general(widen(h)))
  var w = default(Vector[typeof(realComponent(x.data[0][0])), N])

  hermitianEigenvalues(x, w)
  e = convertPrecision(Vector[R, N], w)

template eigenvalues*[T; N: static[int]; G](
  h: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The eigenvalues of the Hermitian matrix h (symmetric if real), in
  ## ascending order, as a vector of real numbers: Real[P] at one site and
  ## Word[Real[P], L] for a word. Only the Hermitian part (h + h†)/2 is
  ## read. Closed forms up to N = 3 (the trigonometric solution of the
  ## cubic, Smith, Commun. ACM 4 (1961) 168, as Grid-HISQ's hermEigs), with
  ## Jacobi rotations where two eigenvalues are nearly degenerate, and
  ## cyclic Jacobi rotations beyond (Golub and Van Loan, "Matrix
  ## Computations", 4th ed. (2013), section 8.5). Accurate to a few units
  ## of rounding of the largest |eigenvalue|, in double precision.
  block:
    var e = default(Vector[typeof(realComponent(h.data[0][0])), N])

    eigenvaluesInto(h, e)
    e

func eigensystemInto*[T; N: static[int]; G; R](
  h: TaggedMatrix[T, N, G];
  r: var HermitianEigensystem[T, R, N]
) {.untyped, acceleratorInline.} =
  ## r = eigensystem(h), for a known type of r
  when G is LieGroup:
    {.error: "a matrix of a group has eigenphases, not Hermitian eigenvalues".}
  let x = hermitianPart(general(widen(h)))
  var
    e = default(Vector[typeof(realComponent(x.data[0][0])), N])
    v = default(Matrix[typeof(x.data[0][0]), N])

  jacobiEigensystem(x, e, v, WithVectors)
  r.values = convertPrecision(Vector[R, N], e)
  r.vectors = convertPrecision(Matrix[T, N], v)

template eigensystem*[T; N: static[int]; G](
  h: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The eigenvalues and orthonormal eigenvectors of the Hermitian part of
  ## h, as a HermitianEigensystem: h = vectors diag(values) vectors†, values
  ## ascending. Cyclic Jacobi rotations with a fixed number of sweeps (Golub
  ## and Van Loan, "Matrix Computations", 4th ed. (2013), section 8.5), in
  ## double precision; degenerate eigenvalues give an orthonormal basis of
  ## their eigenspace.
  block:
    var r = default(
      HermitianEigensystem[T, typeof(realComponent(h.data[0][0])), N])

    eigensystemInto(h, r)
    r

# One-sided Jacobi rotations

func oneSidedJacobi*[T; N: static[int]; R; V](
  a: Matrix[T, N];
  u: var Matrix[T, N];
  s: var Vector[R, N];
  v: var Matrix[T, N];
  vectors: typedesc[V]
) {.untyped, acceleratorInline.} =
  ## The singular values of a, descending, and with WithVectors the unitary u
  ## and v of a = u diag(s) v†, in the working precision of a, by one-sided
  ## Jacobi rotations (Hestenes, J. SIAM 6 (1958) 51), with MatrixMath's
  ## rotation: columns are kept at unit length and their norms in s, so
  ## that no two singular values are ever multiplied, and the angle is that
  ## of LAPACK's zgesvj (Drmač and Veselić, SIAM J. Matrix Anal. Appl. 29
  ## (2008) 1322). A pair whose columns are already orthogonal to 8 units of
  ## rounding, or one of whose columns is zero, is not rotated. The columns
  ## of u whose singular values are below N ε of the largest are replaced by
  ## a completion of the others to a unitary matrix, by Householder QR
  ## (Golub and Van Loan, sections 5.1-5.2).
  let
    scale = scaleOf(a)
    zero = realConstant(T, 0.0)
    unit = realConstant(T, 1.0)

  u = a*inv(scale)
  v = identity(Matrix[T, N])
  for j in 0..<N:
    s.data[j] = unit
    for pass in 0..<2:
      let length = columnLength(u, j)

      s.data[j] = s.data[j]*length
      scaleColumn(u, j, remixChoose(length > 0.0, inv(length), zero))
  for sweep in 0..<svdSweeps(N):
    for p in 0..<N - 1:
      for q in p + 1..<N:
        var inner = default(T)

        for i in 0..<N: inner = inner + conj(u.data[i][p])*u.data[i][q]

        let
          sp = s.data[p]
          sq = s.data[q]
          rho = sqrt(norm2(inner))
          skip = sp == 0.0 or sq == 0.0 or rho <= 8.0*machineEpsilon
          big = max(sp, sq)
          ratio = min(sp, sq)/remixChoose(big > 0.0, big, unit)
          delta = (1.0 - ratio)*(1.0 + ratio)
          gamma = rho*ratio
          denominator = delta + sqrt(delta*delta + 4.0*gamma*gamma)
          safe = remixChoose(denominator > 0.0, denominator, unit)
          tangent = 2.0*gamma/safe
          cosine = remixChoose(skip, unit, rsqrt(1.0 + tangent*tangent))
          rotation = remixChoose(skip, default(T), (2.0*cosine/safe)*inner)
          pBig = sq < sp
          ratio2 = ratio*ratio
          sine = remixChoose(pBig, -ratio, ratio)*rotation
          cp = remixChoose(pBig, ratio2, -unit)
          cq = remixChoose(pBig, -unit, ratio2)

        for i in 0..<N:
          let
            x = u.data[i][p]
            y = u.data[i][q]
          u.data[i][p] = cosine*x + cp*(conj(rotation)*y)
          u.data[i][q] = cq*(rotation*x) + cosine*y
        when V is WithVectors:
          for i in 0..<N:
            let
              x = v.data[i][p]
              y = v.data[i][q]
            v.data[i][p] = cosine*x - conj(sine)*y
            v.data[i][q] = sine*x + cosine*y
        for j in [p, q]:
          let length = remixChoose(skip, unit, columnLength(u, j))

          s.data[j] = s.data[j]*length
          scaleColumn(u, j, remixChoose(length > 0.0, inv(length), zero))
  for j in 0..<N: s.data[j] = s.data[j]*scale
  for round in 0..<N - 1:
    for i in 0..<N - 1 - round:
      let pick = s.data[i] < s.data[i + 1]

      exchange(s.data[i], s.data[i + 1], pick)
      when V is WithVectors:
        exchangeColumns(u, i, i + 1, pick)
        exchangeColumns(v, i, i + 1, pick)
  when V is WithVectors:
    let limit = (float64(N)*machineEpsilon)*s.data[0]
    var q, r = default(Matrix[T, N])

    for j in 1..<N:
      let keep = limit < s.data[j]

      for i in 0..<N: u.data[i][j] = remixChoose(keep, u.data[i][j], default(T))
    factorQr(u, q, r)
    u = q

func singularValuesInto*[T; N: static[int]; G; R](
  a: TaggedMatrix[T, N, G];
  s: var Vector[R, N]
) {.untyped, acceleratorInline.} =
  ## s = singularValues(a), for a known type of s
  when G is LieGroup:
    for i in 0..<N: s.data[i] = realConstant(T, 1.0)
  else:
    let x = general(widen(a))
    var
      u, v = x
      w = default(Vector[typeof(realComponent(x.data[0][0])), N])

    oneSidedJacobi(x, u, w, v, WithoutVectors)
    s = convertPrecision(Vector[R, N], w)

template singularValues*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The singular values of a, descending, as a vector of real numbers. One
  ## of a group is unitary and has all its singular values 1. Others are
  ## computed by one-sided Jacobi rotations (Hestenes, J. SIAM 6 (1958) 51;
  ## Demmel and Veselić, SIAM J. Matrix Anal. Appl. 13 (1992) 1204), as
  ## Grid-HISQ's MatrixMath, in double precision, to high relative accuracy
  ## for matrices whose columns are graded in size.
  block:
    var s = default(Vector[typeof(realComponent(a.data[0][0])), N])

    singularValuesInto(a, s)
    s

func singularValueDecompositionInto*[T; N: static[int]; G; R](
  a: TaggedMatrix[T, N, G];
  d: var SingularValueDecomposition[T, R, N]
) {.untyped, acceleratorInline.} =
  ## d = singularValueDecomposition(a), for a known type of d
  when G is LieGroup:
    d.u = general(a)
    d.v = identity(Matrix[T, N])
    for i in 0..<N: d.values.data[i] = realConstant(T, 1.0)
  else:
    let x = general(widen(a))
    var
      u, v = x
      s = default(Vector[typeof(realComponent(x.data[0][0])), N])

    oneSidedJacobi(x, u, s, v, WithVectors)
    d.u = convertPrecision(Matrix[T, N], u)
    d.values = convertPrecision(Vector[R, N], s)
    d.v = convertPrecision(Matrix[T, N], v)

template singularValueDecomposition*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## a = u diag(values) v†, as a SingularValueDecomposition, with u and v
  ## unitary and the singular values descending: by one-sided Jacobi
  ## rotations (Hestenes, J. SIAM 6 (1958) 51; Demmel and Veselić, SIAM J.
  ## Matrix Anal. Appl. 13 (1992) 1204) with a fixed number of sweeps, as
  ## Grid-HISQ's MatrixMath svd, in double precision. A singular a gives a
  ## unitary u all the same: the columns of zero singular values complete
  ## the others, by Householder QR. A matrix of a group is its own u.
  block:
    var d = default(SingularValueDecomposition[
      T, typeof(realComponent(a.data[0][0])), N])

    singularValueDecompositionInto(a, d)
    d

# The Sylvester equation h x + x h = c

func sylvesterGeneral*[T; N: static[int]](
  h: Matrix[T, N];
  c: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## x with h x + x h = c for a Hermitian h, in the working precision of
  ## h, from its eigensystem: (V† x V)_ij = (V† c V)_ij/(λ_i + λ_j). Exact
  ## for any h with no λ_i + λ_j = 0, definite or not.
  var
    e = default(Vector[typeof(realComponent(h.data[0][0])), N])
    v = default(Matrix[T, N])

  jacobiEigensystem(h, e, v, WithVectors)

  var y = productOf(adjointProductOf(v, c), v)

  for i in 0..<N:
    for j in 0..<N: y.data[i][j] = y.data[i][j]*inv(e.data[i] + e.data[j])
  productAdjointOf(productOf(v, y), v)

func sylvesterClosed*[T; N: static[int]; M](
  h: Matrix[T, N];
  c: Matrix[T, N];
  ok: var M
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## x with h x + x h = c for a Hermitian h and N ≤ 3, by the polynomial
  ## solution that the Cayley-Hamilton theorem gives (Jameson, SIAM J. Appl.
  ## Math. 16 (1968) 1020), as Grid-HISQ's sylvester has it, and as QEX's
  ## sylsolve computes it too. ok is false where h is not positive
  ## definite or, for N = 3, where det h < 10⁻² tr(h) tr(adj h), and the
  ## closed form may lose accuracy.
  when N == 1:
    let d = realComponent(h.data[0][0])

    ok = d > 0.0
    result.data[0][0] = c.data[0][0]*inv(2.0*d)
  elif N == 2:
    let
      adjugate = adjugateOf(h)
      t = realComponent(trace(h))
      r = realComponent(determinantOf(h))
      c0 = 0.5*inv(t)
      c1 = c0*inv(r)

    ok = t > 0.0 and r > 0.0
    result = c0*c + c1*(adjugate*c*adjugate)
  elif N == 3:
    let
      adjugate = adjugateOf(h)
      t = realComponent(trace(h))
      s = realComponent(trace(adjugate))
      r = realComponent(determinantOf(h))
      c2 = 0.5*inv(s*t - r)
      c3 = c2*t
      c1 = c3*inv(r)
      c0 = c2*(s + t*t)
      hc = h*c
      ch = c*h

    ok = t > 0.0 and r > 0.0 and 0.01*(s*t) < r
    result = c0*c + c1*(adjugate*c*adjugate) +
      c2*(hc*h - adjugate*c - c*adjugate) - c3*(hc + ch)
  else: {.error: "closed forms are for N ≤ 3".}

func sylvesterOf*[T; N: static[int]](
  h: Matrix[T, N];
  c: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## x with h x + x h = c, in the working precision of h: closed forms up to
  ## N = 3 where they are reliable, and the eigensystem of h elsewhere. The
  ## closed forms solve (h/s) (s x) + (s x) (h/s) = c for the largest number
  ## s of h, so that the powers of h in them neither overflow nor underflow.
  when N <= 3:
    let scale = scaleOf(h)
    var ok = allLanes(realComponent(h.data[0][0]), true)

    result = sylvesterClosed(h*inv(scale), c, ok)*inv(scale)
    ok = ok and isFinite(result)
    fallBack(ok, result, sylvesterGeneral, h, c)
  else: result = sylvesterGeneral(h, c)

func sylvester*[T; N: static[int]; G, H](
  h: TaggedMatrix[T, N, G];
  c: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The x with h x + x h = c, for a Hermitian h (of which only the
  ## Hermitian part is read) with no two eigenvalues adding to zero, as a
  ## positive definite h has. Up to N = 3, the polynomial solution from the
  ## Cayley-Hamilton theorem (Jameson, SIAM J. Appl. Math. 16 (1968) 1020),
  ## as Grid-HISQ's MatrixMath has it; where
  ## h is far from well conditioned, and for larger N, the eigensystem of h,
  ## (V† x V)_ij = (V† c V)_ij/(λ_i + λ_j) (Bhatia and Rosenthal, Bull.
  ## London Math. Soc. 29 (1997) 1). In double precision. The closed forms
  ## are up to 3.2 times faster per site than the eigensystem on a CPU, and
  ## 0.7 to 0.9 times as fast on a GPU.
  convertPrecision(Matrix[T, N], sylvesterOf(hermitianPart(general(widen(h))),
                                             general(widen(c))))

# Eigenvalues of any matrix, by the shifted QR algorithm

func reduceToHessenberg[T; N: static[int]](
  h: var Matrix[T, N]
) {.untyped, acceleratorInline.} =
  # Householder similarity transformations, column by column
  let
    zero = realConstant(T, 0.0)
    one = constant(T, 1.0)
  var v = default(Vector[T, N])

  for k in 0..<N - 2:
    var alpha2 = zero

    for i in k + 1..<N: alpha2 = alpha2 + norm2(h.data[i][k])

    let
      alpha = sqrt(alpha2)
      x0 = h.data[k + 1][k]
      size = sqrt(norm2(x0))
      phase = remixChoose(size > 0.0, x0*inv(size), one)
      length2 = 2.0*alpha*(alpha + size)
      beta = remixChoose(length2 > 0.0, 2.0/length2, zero)

    v.data[k + 1] = x0 + phase*alpha
    for i in k + 2..<N: v.data[i] = h.data[i][k]
    for j in 0..<N:
      var s = default(T)

      for i in k + 1..<N: s = s + conj(v.data[i])*h.data[i][j]
      s = beta*s
      for i in k + 1..<N: h.data[i][j] = h.data[i][j] - s*v.data[i]
    for i in 0..<N:
      var s = default(T)

      for j in k + 1..<N: s = s + h.data[i][j]*v.data[j]
      s = beta*s
      for j in k + 1..<N: h.data[i][j] = h.data[i][j] - s*conj(v.data[j])

func eigenvaluesOfTwo*[T](
  a, b, c, d: T;
  first, second: var T
) {.untyped, acceleratorInline.} =
  ## The eigenvalues of [[a, b], [c, d]], complex: the larger root of the
  ## quadratic directly, and the smaller as det/larger, so that neither
  ## cancels (Higham, "Accuracy and Stability of Numerical Algorithms",
  ## 2nd ed. (2002), section 1.8)
  let
    mean = 0.5*(a + d)
    half = 0.5*(a - d)
    root = sqrt(half*half + b*c)
    plus = realComponent(conj(mean)*root) >= 0.0
    determinant = a*d - b*c

  first = remixChoose(plus, mean + root, mean - root)
  second = remixChoose(norm2(first) > 0.0, determinant/first, mean)

func shiftedQrEigenvalues*[T; N: static[int]](
  a: Matrix[T, N];
  e: var Vector[T, N]
) {.untyped, acceleratorInline.} =
  ## The eigenvalues of a complex a, in its working precision, ascending by
  ## real part and then imaginary part: reduction to Hessenberg form by
  ## Householder reflections, then for each eigenvalue a fixed number of
  ## explicitly shifted QR steps by Givens rotations with Wilkinson's shift
  ## and two exceptional shifts where the last subdiagonal stalls (Francis,
  ## Comput. J. 4 (1961) 265 and (1962) 332; Golub and Van Loan, "Matrix
  ## Computations", 4th ed. (2013), sections 7.4-7.5; the exceptional shift
  ## is that of LAPACK's zlahqr), and the last two from the quadratic.
  let
    scale = scaleOf(a)
    zero = realConstant(T, 0.0)
    one = constant(T, 1.0)
  var h = a*inv(scale)

  when N == 1: e.data[0] = a.data[0][0]
  else:
    reduceToHessenberg(h)
    for step in 0..<N - 2:
      let m = N - 1 - step

      for iteration in 0..<qrIterations:
        let
          a00 = h.data[m - 1][m - 1]
          a01 = h.data[m - 1][m]
          a10 = h.data[m][m - 1]
          a11 = h.data[m][m]
        var first, second = default(T)

        eigenvaluesOfTwo(a00, a01, a10, a11, first, second)

        var shift = remixChoose(norm2(first - a11) < norm2(second - a11),
                                first, second)

        if iteration == 3 or iteration == 6:
          let
            below = sqrt(norm2(a10))
            stalled = 1e-4*(sqrt(norm2(a00)) + sqrt(norm2(a11))) + 1e-300 <
                      below

          shift = remixChoose(stalled, a11 + element(T, 0.75*below), shift)

        var
          cosines = default(Vector[typeof(zero), N])
          sines = default(Vector[T, N])

        for i in 0..m: h.data[i][i] = h.data[i][i] - shift
        for k in 0..<m:
          let
            x = h.data[k][k]
            y = h.data[k + 1][k]
            nx = norm2(x)
            r = sqrt(nx + norm2(y))
            size = sqrt(nx)
            phase = remixChoose(size > 0.0, x*inv(size), one)
            nonzero = r > 0.0
            reciprocal = remixChoose(nonzero, inv(r), zero)
            c = remixChoose(nonzero, size*reciprocal, realConstant(T, 1.0))
            s = phase*conj(y)*reciprocal

          cosines.data[k] = c
          sines.data[k] = s
          for j in k..m:
            let
              p = h.data[k][j]
              q = h.data[k + 1][j]
            h.data[k][j] = c*p + s*q
            h.data[k + 1][j] = c*q - conj(s)*p
        for k in 0..<m:
          let
            c = cosines.data[k]
            s = sines.data[k]

          for i in 0..min(k + 2, m):
            let
              p = h.data[i][k]
              q = h.data[i][k + 1]
            h.data[i][k] = c*p + conj(s)*q
            h.data[i][k + 1] = c*q - s*p
        for i in 0..m: h.data[i][i] = h.data[i][i] + shift
      e.data[m] = h.data[m][m]
    eigenvaluesOfTwo(h.data[0][0], h.data[0][1], h.data[1][0], h.data[1][1],
                     e.data[0], e.data[1])
    for i in 0..<N: e.data[i] = e.data[i]*scale
  for round in 0..<N - 1:
    for i in 0..<N - 1 - round:
      let
        x = realComponent(e.data[i])
        y = realComponent(e.data[i + 1])
        pick = y < x or (y == x and imagPart(e.data[i + 1]) <
                                     imagPart(e.data[i]))

      exchange(e.data[i], e.data[i + 1], pick)

template complexifiedMatrix*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## a as a General matrix of complex numbers
  block:
    let x = a
    var r = default(Matrix[typeof(complexified(x.data[0][0])), N])

    for i in 0..<N:
      for j in 0..<N: r.data[i][j] = complexified(x.data[i][j])
    r

func generalEigenvaluesInto*[T; N: static[int]; G; C](
  a: TaggedMatrix[T, N, G];
  e: var Vector[C, N]
) {.untyped, acceleratorInline.} =
  ## e = generalEigenvalues(a), for a known type of e
  let x = complexifiedMatrix(widen(a))
  var w = default(Vector[typeof(x.data[0][0]), N])

  shiftedQrEigenvalues(x, w)
  e = convertPrecision(Vector[C, N], w)

template generalEigenvalues*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The eigenvalues of any matrix, complex (also for a real a), ascending
  ## by real part and then by imaginary part: Hessenberg reduction and the
  ## shifted QR algorithm with a fixed number of steps for each eigenvalue
  ## (Francis, Comput. J. 4 (1961) 265 and (1962) 332; Golub and Van Loan,
  ## "Matrix Computations", 4th ed. (2013), sections 7.4-7.5), in double
  ## precision.
  ## Backward stable: each is accurate to rounding times its condition
  ## number, which is one for normal matrices such as unitary ones; the
  ## eigenvalues of a defective block are only as accurate as the
  ## corresponding root of ε.
  block:
    var e = default(Vector[typeof(complexified(a.data[0][0])), N])

    generalEigenvaluesInto(a, e)
    e

func eigenphasesInto*[T; N: static[int]; G; R](
  u: TaggedMatrix[T, N, G];
  e: var Vector[R, N]
) {.untyped, acceleratorInline.} =
  ## e = eigenphases(u), for a known type of e
  let x = complexifiedMatrix(widen(u))
  var
    w = default(Vector[typeof(x.data[0][0]), N])
    phases = default(Vector[typeof(realComponent(x.data[0][0])), N])
    unused = default(Matrix[typeof(x.data[0][0]), N])

  shiftedQrEigenvalues(x, w)
  for i in 0..<N: phases.data[i] = arg(w.data[i])
  sortValues(phases, unused, WithoutVectors)
  e = convertPrecision(Vector[R, N], phases)

template eigenphases*[T; N: static[int]; G](
  u: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The phases θ of the eigenvalues e^{iθ} of a unitary (or orthogonal) u,
  ## in (-π, π] and ascending, as for Polyakov loops: the arguments of its
  ## eigenvalues from the shifted QR algorithm (see generalEigenvalues),
  ## accurate to rounding since a unitary matrix is normal.
  block:
    var e = default(Vector[typeof(realComponent(u.data[0][0])), N])

    eigenphasesInto(u, e)
    e

{.pop.}

# Operation counts, of the paths that sites take unless a check fails: real
# floating-point operations, with the conventions of scalars.nim, counted by
# following each algorithm's steps.

func matrixNorm2Flops(n: int; complex: bool): int =
  n*n*modulusSquaredFlops(complex)

func closedEigenvaluesFlops*(n: int; complex: bool): int =
  ## The closed forms of the eigenvalues of an n by n Hermitian matrix
  case n
  of 1: 0
  of 2: 2 + 3 + addFlops(complex) + 2*realTimesFlops(complex) + 1 + 7 + 2
  else:
    1 + n*n*realTimesFlops(complex) + 3 + n*addFlops(complex) +
      matrixNorm2Flops(n, complex) + 2 + 2 + 64*ord(complex) +
      14*ord(not complex) + 1 + 1 + 2 + 5 + 6 + 2 + 3

func jacobiRotationFlops(n: int; complex: bool): int =
  # The angle, then a pair of columns and a pair of rows
  25 + 4*n*(multiplyFlops(complex) + realTimesFlops(complex) +
            addFlops(complex)) + 4

func jacobiEigensystemFlops*(n: int; complex, vectors: bool): int =
  ## Cyclic Jacobi rotations of an n by n Hermitian matrix, with the
  ## eigenvectors where vectors is true
  let
    pairs = n*(n - 1) div 2
    vectorFlops =
      if vectors:
        2*n*(multiplyFlops(complex) + realTimesFlops(complex) +
             addFlops(complex))
      else: 0

  1 + n*n*realTimesFlops(complex) +
    jacobiSweeps(n)*pairs*(jacobiRotationFlops(n, complex) + vectorFlops) + n

func hermitianEigenvaluesFlops*(n: int; complex: bool): int =
  ## The eigenvalues of hermitianEigenvalues, by closed forms up to n = 3
  if n <= 3: closedEigenvaluesFlops(n, complex)
  else: jacobiEigensystemFlops(n, complex, false)

func oneSidedJacobiFlops*(n: int; complex, vectors: bool): int =
  ## One-sided Jacobi rotations of an n by n matrix, with the singular
  ## vectors and the completion of u by Householder QR where vectors is true
  let
    column = n*modulusSquaredFlops(complex) + 2 + n*realTimesFlops(complex) +
             1
    pair = n*multiplyAddFlops(complex) + 30 +
           2*n*(2*realTimesFlops(complex) + multiplyFlops(complex) +
                addFlops(complex)) + 2*column
    vectorPair =
      if vectors:
        2*n*(realTimesFlops(complex) + multiplyFlops(complex) +
             addFlops(complex))
      else: 0

  result = 1 + n*n*realTimesFlops(complex) + 2*n*column +
           svdSweeps(n)*(n*(n - 1) div 2)*(pair + vectorPair) + n
  if vectors: result += householderQrFlops(n, complex)

func shiftedQrFlops*(n: int; complex: bool): int =
  ## The Hessenberg reduction and the shifted QR steps of an n by n matrix
  ## of complex numbers
  let
    m = multiplyFlops(true)
    a = addFlops(true)
    ma = multiplyAddFlops(true)

  result = 1 + n*n*realTimesFlops(true)
  for k in 0..<n - 2:
    let r = n - k - 1

    result += r*modulusSquaredFlops(true) + 12 + 2*n*(r*ma + 2 + r*ma)
  for step in 0..<n - 2:
    let size = n - step

    result += qrIterations*(40 + 2*size*a + (size - 1)*(16 + 2*size*(2*m + a)) +
                            (size - 1)*(3*(2*m + a)*2))
  result += 40 + n*m

func sylvesterClosedFlops*(n: int; complex: bool): int =
  ## The closed solution of h x + x h = c for n ≤ 3
  let p = matrixProductFlops(n, complex)

  case n
  of 1: 2 + realTimesFlops(complex)
  of 2:
    adjugateFlops(n, complex) + 1 + determinantFlops(n, complex) + 4 +
      2*p + 2*n*n*realTimesFlops(complex) + n*n*addFlops(complex)
  else:
    adjugateFlops(n, complex) + 2 + determinantFlops(n, complex) + 8 +
      7*p + 6*n*n*realTimesFlops(complex) + 7*n*n*addFlops(complex)

func sylvesterGeneralFlops*(n: int; complex: bool): int =
  ## The solution of h x + x h = c from the eigensystem of h
  jacobiEigensystemFlops(n, complex, true) +
    4*matrixProductFlops(n, complex) + n*n*(2 + realTimesFlops(complex))

template eigenvaluesFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of eigenvalues for one site of type m
  hermitianEigenvaluesFlops(N, isComplexType(T)) +
    N*N*addFlops(isComplexType(T))

template eigensystemFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  jacobiEigensystemFlops(N, isComplexType(T), true) +
    N*N*addFlops(isComplexType(T))

template singularValuesFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when G is LieGroup: 0
  else: oneSidedJacobiFlops(N, isComplexType(T), false)

template singularValueDecompositionFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when G is LieGroup: 0
  else: oneSidedJacobiFlops(N, isComplexType(T), true)

template sylvesterFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when N <= 3:
    sylvesterClosedFlops(N, isComplexType(T)) + 1 +
      2*N*N*realTimesFlops(isComplexType(T))
  else: sylvesterGeneralFlops(N, isComplexType(T))

template generalEigenvaluesFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  shiftedQrFlops(N, isComplexType(T))

template eigenphasesFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  shiftedQrFlops(N, isComplexType(T)) + N
