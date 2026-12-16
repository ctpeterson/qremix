#[
file: src/qremix/linalg/vendor/batched.nim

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

## Dense linear algebra on whole fields of matrices through the libraries of
## the GPU's vendor: rocBLAS and rocSOLVER for HIP, cuBLAS and cuSOLVER for
## CUDA. Each procedure takes the matrices of every site at once, as one batch.
##
## Sites hold `TaggedMatrix[E, N, G]`, or `Vector[TaggedMatrix[E, N, G], K]` as
## a gauge field does, for real or complex E at any precision and matrices of
## any set G. A kernel copies the matrices, column by column, into a batch in
## a lexicographic field of the same lattice. The vendor routine works on the
## batch in the stream of QrEmiX's kernels, and another kernel copies its
## results into the output fields, whatever their layout. Outputs take the
## parity of the input, and need no contents before. Results are General
## matrices, but products and inverses of matrices of one Lie group can be
## kept in it.
##
## Products and LU factors are computed in single precision at least: half
## precision is widened, as the libraries have no routines for it. The
## iterative eigensystems and singular value decompositions are computed in
## double precision, and rounded to the precision of the input at the end.
##
## A routine can fail at a site: a singular matrix has no inverse, and an
## iteration may not converge. Procedures that can fail return the number of
## matrices, on all ranks together, for which they did. Every rank has to call
## them together. Their outputs at those sites are not specified.
##
## `import qremix/linalg/vendor` gives these public procedures, for fields
## `Field[M]` with M one of the shapes above. Their signatures will stay as
## they are.
##
## - `vendorLinalg`: whether this build has them, HIP or CUDA
## - `vendorSupports(routine, n)`: whether the vendor's library takes n by n
##   matrices, a constant for `when`; `vendorLargestDecomposition` is the
##   largest n of its decompositions
## - `vendorFlops(routine, n, complex, vectors = false, columns = 1)`: real
##   arithmetic per matrix
## - `vendorProduct(c, a, b, formA, formB = Plain)`: c = formA(a) formB(b),
##   with forms `Plain`, `Transposed` and `Adjoined`
## - `vendorInverse(r, a): int`: r = a⁻¹
## - `vendorSolve(x, a, b): int`: a x = b, for vectors or matrices b
## - `vendorDeterminant(d, a)`: d = det a, with `Field[E]` or
##   `Field[Vector[E, K]]` d
## - `vendorEigenvalues(values, h): int` and
##   `vendorEigensystem(values, vectors, h): int`: Hermitian h =
##   V diag(values) V†, ascending, with `Field[Vector[R, N]]` values (or
##   `Vector[Vector[R, N], K]`) for R the real numbers of E
## - `vendorSingularValues(s, a): int` and
##   `vendorSingularValueDecomposition(u, s, v, a): int`: a = U diag(s) V†,
##   descending
##
## Importing this module links the vendor's libraries into a program for a
## GPU, and nothing into one for the CPU, where the procedures do not compile.
## The routines are described in AMD's rocBLAS and rocSOLVER documentation
## and NVIDIA's cuBLAS and cuSOLVER Library documentation.
##
## The design of one handle of the vendor's BLAS, whose batched GEMM works
## on lattice data, follows GridBLAS of Grid (https://github.com/paboyle/Grid,
## Grid/algorithms/blas/BatchedBlas.h); see ATTRIBUTION.md. The batches here
## are gathered from whole fields instead, and LAPACK's routines are added.

import qremix/backend/execution
import qremix/backend/target
import qremix/field/groups/sets
import qremix/field/private/nativeaccess
import qremix/linalg/vendor/common

import qremix/linalg/vendor/cuda
import qremix/linalg/vendor/rocm

export MatrixForm

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const vendorLinalg* = remixBackend == "hip" or remixBackend == "cuda"
  ## Whether this build has the vendor's batched linear algebra

type
  VendorElement* = Real[H] | Real[S] | Real[D] | Complex[H] | Complex[S] |
    Complex[D]
    ## The numbers of the matrices that the procedures take

  VendorRoutine* = enum
    ## What the procedures of this module compute
    Products, Inverses, Solutions, Determinants, Eigensystems,
    SingularValueDecompositions

const vendorLargestDecomposition* =
  when remixBackend == "hip" or remixBackend == "cuda": largestSingularBatch
  else: 0
  ## The largest n of the vendor's batched singular value decompositions:
  ## 32 for cuSOLVER

template vendorSupports*(routine: VendorRoutine; n: int): bool =
  ## Whether the vendor's library computes the routine for n by n matrices.
  ## It folds to a constant, for `when`, if routine and n are constants.
  vendorLinalg and n >= 1 and
    (ord(routine) != ord(SingularValueDecompositions) or
      n <= vendorLargestDecomposition)

func vendorFlops*(
  routine: VendorRoutine;
  n: int;
  complex: bool;
  vectors = false;
  columns = 1
): float64 =
  ## The real arithmetic for one n by n matrix: a complex multiply counts 6,
  ## a complex add 2 and so a complex multiply-add 8, a real one 1, 1 and 2,
  ## and a reciprocal as a multiply. Solutions are for columns right-hand
  ## sides, and eigensystems and decompositions with or without vectors. The
  ## counts are exact for the unblocked forms of the routines: products n²
  ## (n multiplies and n - 1 adds); LU factors (getf2), n³/3 + 2n/3
  ## multiplies and n³/3 - n²/2 + n/6 adds; the inverse from them (trti2 and
  ## getri), 2n³/3 + n/3 and 2n³/3 - n² + n/3 more; a solution (getrs), n²
  ## and n² - n per column; a determinant, n - 1 multiplies more. For the
  ## iterative eigensystems and decompositions they are the usual leading
  ## terms of the QR algorithms (Golub and Van Loan, Matrix Computations, 4th
  ## ed., 2013, sections 8.3 and 8.6): 4n³/3, or 9n³ with vectors, for a real
  ## symmetric matrix and 8n³/3, or 21n³, for a decomposition, four times as
  ## many for complex matrices. cuSOLVER's Jacobi rotations cost a multiple
  ## of these that depends on the number of sweeps.
  let
    x = float64(n)
    multiply = if complex: 6.0 else: 1.0
    add = if complex: 2.0 else: 1.0
    widening = if complex: 4.0 else: 1.0
    factors = multiply*(x*x*x/3 + 2*x/3) + add*(x*x*x/3 - x*x/2 + x/6)
  case routine
  of Products: multiply*x*x*x + add*x*x*(x - 1)
  of Inverses:
    factors + multiply*(2*x*x*x/3 + x/3) + add*(2*x*x*x/3 - x*x + x/3)
  of Solutions: factors + float64(columns)*(multiply*x*x + add*(x*x - x))
  of Determinants: factors + multiply*(x - 1)
  of Eigensystems: widening*(if vectors: 9*x*x*x else: 4*x*x*x/3)
  of SingularValueDecompositions:
    widening*(if vectors: 21*x*x*x else: 8*x*x*x/3)

template requireVendor() =
  when not vendorLinalg:
    {.error: "vendor linear algebra needs a HIP or CUDA build".}
  else: discard

# The numbers that a batch holds, for products and LU factors, and for
# eigensystems and singular value decompositions. Only their types count.

func linear(x: Real[H]): Real[S] = makeReal[S](0)
func linear(x: Real[S]): Real[S] = x
func linear(x: Real[D]): Real[D] = x
func linear(x: Complex[H]): Complex[S] = makeComplex[S](0)
func linear(x: Complex[S]): Complex[S] = x
func linear(x: Complex[D]): Complex[D] = x

func iterative[P: static[int]](x: Real[P]): Real[D] = makeReal[D](0)

func iterative[P: static[int]](x: Complex[P]): Complex[D] = makeComplex[D](0)

func conjugated[P: static[int]](x: Real[P]): Real[P] {.acceleratorInline.} = x

func conjugated[P: static[int]](
  x: Complex[P]
): Complex[P] {.acceleratorInline.} = conj(x)

proc batchFor[F, B](a: Field[F]; site: typedesc[B]): Field[B] {.untyped.} =
  ## A lexicographic field of the lattice and parity of a
  result = a.lattice.fieldWithLayout(B, Lexicographic)
  if a.parity != UnsetParity: result.setParity(a.parity)

proc outputFor[F, T](r: var Field[T]; a: Field[F]) =
  ## Give an output the parity of the input.
  require(
    r.lattice.geometry.identity == a.lattice.geometry.identity,
    "vendor routines need fields of one lattice"
  )
  if r.parity != a.parity: r.setParity(a.parity)

proc matrixCount[F](a: Field[F]; perSite: int): int =
  ## The matrices of a batch, which the vendor routines count in 32 bits
  result = a.lattice.localSites*perSite
  require(result <= high(int32), "too many matrices for a vendor batch")

# Copies between fields and batches. A batch holds each matrix column by
# column, as a General matrix whatever the set of the field's matrices. A
# kernel reads a site's matrices one element at a time, but those
# of vectors of matrices whole, one after another.

proc gatherColumns[E, C: VendorElement; N: static[int]; G](
  batch: var Field[Matrix[C, N]];
  a: Field[TaggedMatrix[E, N, G]]
) {.untyped.} =
  let l = a.lattice
  within Accelerator:
    let x = a.view(Read)
    var y = batch.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      for i in 0..<N:
        for j in 0..<N: y[n][j, i] = convertPrecision(C, x[n][i, j])

proc gatherColumns[E, C: VendorElement; N, K: static[int]; G](
  batch: var Field[Vector[Matrix[C, N], K]];
  a: Field[Vector[TaggedMatrix[E, N, G], K]]
) {.untyped.} =
  let l = a.lattice
  within Accelerator:
    let x = a.view(Read)
    var y = batch.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      for k in 0..<K:
        let m = x[n][k]
        for i in 0..<N:
          for j in 0..<N: y[n][k][j, i] = convertPrecision(C, m[i, j])

proc scatterColumns[C, E: VendorElement; N: static[int]; G](
  a: var Field[TaggedMatrix[E, N, G]];
  batch: Field[Matrix[C, N]];
  adjoined: bool
) {.untyped.} =
  ## Adjoined, the batch holds the adjoints of the matrices of a.
  let l = a.lattice
  within Accelerator:
    let x = batch.view(Read)
    var y = a.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      for i in 0..<N:
        for j in 0..<N:
          if adjoined:
            y[n][i, j] = convertPrecision(E, conjugated(x[n][i, j]))
          else: y[n][i, j] = convertPrecision(E, x[n][j, i])

proc scatterColumns[C, E: VendorElement; N, K: static[int]; G](
  a: var Field[Vector[TaggedMatrix[E, N, G], K]];
  batch: Field[Vector[Matrix[C, N], K]];
  adjoined: bool
) {.untyped.} =
  let l = a.lattice
  within Accelerator:
    let x = batch.view(Read)
    var y = a.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      for k in 0..<K:
        let m = x[n][k]
        for i in 0..<N:
          for j in 0..<N:
            if adjoined:
              y[n][k][i, j] = convertPrecision(E, conjugated(m[i, j]))
            else: y[n][k][i, j] = convertPrecision(E, m[j, i])

proc copyEntries[T, U: VendorElement; N: static[int]](
  y: var Field[Vector[U, N]];
  x: Field[Vector[T, N]]
) {.untyped.} =
  ## Vectors are the same in a batch.
  let l = x.lattice
  within Accelerator:
    let u = x.view(Read)
    var v = y.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      for i in 0..<N: v[n][i] = convertPrecision(U, u[n][i])

proc copyEntries[T, U: VendorElement; N, K: static[int]](
  y: var Field[Vector[Vector[U, N], K]];
  x: Field[Vector[Vector[T, N], K]]
) {.untyped.} =
  let l = x.lattice
  within Accelerator:
    let u = x.view(Read)
    var v = y.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      for k in 0..<K:
        let w = u[n][k]
        for i in 0..<N: v[n][k][i] = convertPrecision(U, w[i])

proc determinants[C, E: VendorElement; N: static[int]](
  d: var Field[E];
  lu: Field[Matrix[C, N]];
  pivots: Field[Vector[int32, N]]
) {.untyped.} =
  ## The products of the diagonals of LU factors, with the signs of their
  ## row exchanges
  let l = lu.lattice
  within Accelerator:
    let
      x = lu.view(Read)
      p = pivots.view(Read)
    var y = d.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      var product = unit(C)
      for i in 0..<N:
        product = product*x[n][i, i]
        if p[n][i] != int32(i + 1): product = -product
      y[n] = convertPrecision(E, product)

proc determinants[C, E: VendorElement; N, K: static[int]](
  d: var Field[Vector[E, K]];
  lu: Field[Vector[Matrix[C, N], K]];
  pivots: Field[Vector[Vector[int32, N], K]]
) {.untyped.} =
  let l = lu.lattice
  within Accelerator:
    let
      x = lu.view(Read)
      p = pivots.view(Read)
    var y = d.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      for k in 0..<K:
        let
          m = x[n][k]
          exchanges = p[n][k]
        var product = unit(C)
        for i in 0..<N:
          product = product*m[i, i]
          if exchanges[i] != int32(i + 1): product = -product
        y[n][k] = convertPrecision(E, product)

proc failures[I: int32](info: Field[I]): int {.untyped.} =
  ## The matrices of all ranks for which a routine failed
  let l = info.lattice
  result = 0
  within Accelerator:
    let z = info.view(Read)
    result.reduce for n in l.sites(Dense):
      return z[n] != 0

proc failures[K: static[int]](info: Field[Vector[int32, K]]): int {.untyped.} =
  let l = info.lattice
  result = 0
  within Accelerator:
    let z = info.view(Read)
    result.reduce for n in l.sites(Dense):
      let outcomes = z[n]
      var failed = 0
      for k in 0..<K:
        if outcomes[k] != 0: failed += 1
      return failed

# What every procedure does, for either kind of site. C is the type of the
# numbers of a batch, B of a site of a batch of matrices, P of pivots and I
# of outcomes. K matrices are at each site.

template multiplied(c, a, b, formA, formB, C, N, K, B: untyped) {.untyped.} =
  requireVendor()
  outputFor(c, a)
  let count = matrixCount(a, K)
  var
    x = batchFor(a, B)
    y = batchFor(a, B)
    z = batchFor(a, B)
  gatherColumns(x, a)
  gatherColumns(y, b)
  within Accelerator:
    let
      p = x.view(Read)
      q = y.view(Read)
    var r = z.view(WriteDiscard)
    multiplyBatch[C](
      N, formA, formB, viewBuffer(p), viewBuffer(q), viewBuffer(r), count
    )
  scatterColumns(c, z, false)

template inverted(r, a, C, N, K, B, P, I: untyped) {.untyped.} =
  requireVendor()
  outputFor(r, a)
  let count = matrixCount(a, K)
  var
    lu = batchFor(a, B)
    inverse = batchFor(a, B)
    pivots = batchFor(a, P)
    info = batchFor(a, I)
  gatherColumns(lu, a)
  within Accelerator:
    var
      x = lu.view(Write)
      y = inverse.view(WriteDiscard)
      p = pivots.view(WriteDiscard)
      z = info.view(WriteDiscard)
    factorBatch[C](N, viewBuffer(x), viewBuffer(p), viewBuffer(z), count)
    invertBatch[C](
      N, viewBuffer(x), viewBuffer(p), viewBuffer(y), viewBuffer(z), count
    )
  scatterColumns(r, inverse, false)
  result = failures(info)

template solved(x, a, b, columns, C, N, K, B, R, P, I: untyped) {.untyped.} =
  ## R is the type of a site of a batch of right-hand sides.
  requireVendor()
  outputFor(x, a)
  let count = matrixCount(a, K)
  var
    lu = batchFor(a, B)
    sides = batchFor(a, R)
    pivots = batchFor(a, P)
    info = batchFor(a, I)
  gatherColumns(lu, a)
  when columns == 1: copyEntries(sides, b)
  else: gatherColumns(sides, b)
  within Accelerator:
    var
      u = lu.view(Write)
      v = sides.view(Write)
      p = pivots.view(WriteDiscard)
      z = info.view(WriteDiscard)
    factorBatch[C](N, viewBuffer(u), viewBuffer(p), viewBuffer(z), count)
    solveBatch[C](
      N, columns, viewBuffer(u), viewBuffer(p), viewBuffer(v), count
    )
  when columns == 1: copyEntries(x, sides)
  else: scatterColumns(x, sides, false)
  result = failures(info)

template determined(d, a, C, N, K, B, P, I: untyped) {.untyped.} =
  requireVendor()
  outputFor(d, a)
  let count = matrixCount(a, K)
  var
    lu = batchFor(a, B)
    pivots = batchFor(a, P)
    info = batchFor(a, I)
  gatherColumns(lu, a)
  within Accelerator:
    var
      x = lu.view(Write)
      p = pivots.view(WriteDiscard)
      z = info.view(WriteDiscard)
    factorBatch[C](N, viewBuffer(x), viewBuffer(p), viewBuffer(z), count)
  determinants(d, lu, pivots)

template diagonalized(
  values, vectors, h, wanted, C, N, K, B, V, I: untyped
) {.untyped.} =
  ## V is the type of a site of a batch of eigenvalues.
  requireVendor()
  outputFor(values, h)
  let count = matrixCount(h, K)
  var
    a = batchFor(h, B)
    w = batchFor(h, V)
    info = batchFor(h, I)
  gatherColumns(a, h)
  within Accelerator:
    var
      x = a.view(Write)
      y = w.view(WriteDiscard)
      z = info.view(WriteDiscard)
    hermitianBatch[C, N](
      wanted, viewBuffer(x), viewBuffer(y), viewBuffer(z), count
    )
  copyEntries(values, w)
  when wanted:
    outputFor(vectors, h)
    scatterColumns(vectors, a, false)
  result = failures(info)

template decomposed(u, s, v, a, wanted, C, N, K, B, V, I: untyped) {.untyped.} =
  requireVendor()
  when N > largestSingularBatch:
    {.error: "the vendor's batched SVD does not take matrices this large".}
  outputFor(s, a)
  let count = matrixCount(a, K)
  var
    x = batchFor(a, B)
    w = batchFor(a, V)
    info = batchFor(a, I)
  gatherColumns(x, a)
  when wanted:
    var
      left = batchFor(a, B)
      right = batchFor(a, B)
    within Accelerator:
      var
        m = x.view(Write)
        l = left.view(WriteDiscard)
        r = right.view(WriteDiscard)
        y = w.view(WriteDiscard)
        z = info.view(WriteDiscard)
      singularBatch[C](
        N, true, viewBuffer(m), viewBuffer(y), viewBuffer(l), viewBuffer(r),
        viewBuffer(z), count
      )
    outputFor(u, a)
    outputFor(v, a)
    scatterColumns(u, left, false)
    scatterColumns(v, right, rightVectorsAdjoined)
  else:
    within Accelerator:
      var
        m = x.view(Write)
        y = w.view(WriteDiscard)
        z = info.view(WriteDiscard)
      singularBatch[C](
        N, false, viewBuffer(m), viewBuffer(y), nil, nil, viewBuffer(z), count
      )
  copyEntries(s, w)
  result = failures(info)

# Matrices at sites. Each procedure takes matrices of any set G and gives
# General matrices, but for products and inverses of matrices of one Lie
# group, which keep its tag.

proc vendorProduct*[E: VendorElement; N: static[int]; GA, GB](
  c: var Field[Matrix[E, N]];
  a: Field[TaggedMatrix[E, N, GA]];
  b: Field[TaggedMatrix[E, N, GB]];
  formA, formB = Plain
) {.untyped.} =
  ## c = formA(a) formB(b), by the vendor's strided batched GEMM: rocBLAS's
  ## rocblas_Xgemm_strided_batched or cuBLAS's cublasXgemmStridedBatched
  ## (AMD, rocBLAS documentation; NVIDIA, cuBLAS Library User Guide).
  type C = typeof(linear(default(E)))
  multiplied(c, a, b, formA, formB, C, N, 1, Matrix[C, N])

proc vendorProduct*[E: VendorElement; N: static[int]; G: LieGroup](
  c: var Field[TaggedMatrix[E, N, G]];
  a, b: Field[TaggedMatrix[E, N, G]];
  formA, formB = Plain
) {.untyped.} =
  ## The product of elements of one group, in the group: its transposes and
  ## adjoints are in it too.
  type C = typeof(linear(default(E)))
  multiplied(c, a, b, formA, formB, C, N, 1, Matrix[C, N])

proc vendorInverse*[E: VendorElement; N: static[int]; G](
  r: var Field[Matrix[E, N]];
  a: Field[TaggedMatrix[E, N, G]]
): int {.untyped.} =
  ## r = a⁻¹, from LU factors with partial pivoting (Golub and Van Loan,
  ## Matrix Computations, 4th ed., 2013, sections 3.2 and 3.4) by inverting U
  ## and solving for a⁻¹ as LAPACK's xGETRI does (Du Croz and Higham, IMA J.
  ## Numer. Anal. 12 (1992) 1): rocSOLVER's getrf and getri_outofplace, or
  ## cuBLAS's getrfBatched and getriBatched. Returns the number of singular
  ## matrices: those with a zero pivot.
  type C = typeof(linear(default(E)))
  inverted(r, a, C, N, 1, Matrix[C, N], Vector[int32, N], int32)

proc vendorInverse*[E: VendorElement; N: static[int]; G: LieGroup](
  r: var Field[TaggedMatrix[E, N, G]];
  a: Field[TaggedMatrix[E, N, G]]
): int {.untyped.} =
  ## The inverse of elements of a group, in the group. Their adjoint or
  ## transpose is the same, and cheaper.
  type C = typeof(linear(default(E)))
  inverted(r, a, C, N, 1, Matrix[C, N], Vector[int32, N], int32)

proc vendorSolve*[E: VendorElement; N: static[int]; G](
  x: var Field[Vector[E, N]];
  a: Field[TaggedMatrix[E, N, G]];
  b: Field[Vector[E, N]]
): int {.untyped.} =
  ## x with a x = b, by LU factors of a with partial pivoting and forward and
  ## back substitution (Golub and Van Loan, Matrix Computations, 4th ed.,
  ## 2013, sections 3.1, 3.2 and 3.4): rocSOLVER's getrf and getrs, or
  ## cuBLAS's getrfBatched and getrsBatched. Returns the number of singular
  ## matrices.
  type C = typeof(linear(default(E)))
  solved(
    x, a, b, 1, C, N, 1, Matrix[C, N], Vector[C, N], Vector[int32, N], int32
  )

proc vendorSolve*[E: VendorElement; N: static[int]; G, GB](
  x: var Field[Matrix[E, N]];
  a: Field[TaggedMatrix[E, N, G]];
  b: Field[TaggedMatrix[E, N, GB]]
): int {.untyped.} =
  ## x with a x = b for a matrix b, in the same way
  type C = typeof(linear(default(E)))
  solved(
    x, a, b, N, C, N, 1, Matrix[C, N], Matrix[C, N], Vector[int32, N], int32
  )

proc vendorDeterminant*[E: VendorElement; N: static[int]; G](
  d: var Field[E];
  a: Field[TaggedMatrix[E, N, G]]
) {.untyped.} =
  ## d = det a: the product of the diagonal of U in a's LU factors with
  ## partial pivoting, negated for each row exchange (Golub and Van Loan,
  ## Matrix Computations, 4th ed., 2013, section 3.2): rocSOLVER's getrf or
  ## cuBLAS's getrfBatched. It is zero for a singular matrix, and can
  ## overflow or underflow where N is large.
  type C = typeof(linear(default(E)))
  determined(d, a, C, N, 1, Matrix[C, N], Vector[int32, N], int32)

proc vendorEigenvalues*[E: VendorElement; R; N: static[int]; G](
  values: var Field[Vector[R, N]];
  h: Field[TaggedMatrix[E, N, G]]
): int {.untyped.} =
  ## The eigenvalues of each Hermitian (real symmetric) matrix, from its lower
  ## triangle, in ascending order, computed in double precision. On HIP by
  ## rocSOLVER's syev or heev: Householder reduction to tridiagonal form and
  ## the symmetric QR algorithm, as LAPACK's xSYEV and xHEEV (Golub and Van
  ## Loan, Matrix Computations, 4th ed., 2013, section 8.3; Anderson et al.,
  ## LAPACK Users' Guide, 3rd ed., SIAM, 1999). On CUDA by Jacobi rotations
  ## (Jacobi, J. Reine Angew. Math. 30 (1846) 51; Golub and Van Loan, section
  ## 8.5), cuSOLVER's syevjBatched or heevjBatched, for N up to 32, and by its
  ## XsyevBatched beyond (NVIDIA, cuSOLVER Library documentation). Returns
  ## the number of matrices for which they did not converge.
  when R isnot typeof(norm2(default(E))):
    {.error: "eigenvalues are the real numbers of the matrices' precision".}
  type C = typeof(iterative(default(E)))
  var vectors = default(Field[Matrix[E, N]])
  diagonalized(
    values, vectors, h, false, C, N, 1, Matrix[C, N], Vector[Real[D], N],
    int32
  )

proc vendorEigensystem*[E: VendorElement; R; N: static[int]; G](
  values: var Field[Vector[R, N]];
  vectors: var Field[Matrix[E, N]];
  h: Field[TaggedMatrix[E, N, G]]
): int {.untyped.} =
  ## The eigenvalues as vendorEigenvalues gives them, and the eigenvectors as
  ## the columns of a unitary (orthogonal) matrix V, with h = V diag(values) V†.
  when R isnot typeof(norm2(default(E))):
    {.error: "eigenvalues are the real numbers of the matrices' precision".}
  type C = typeof(iterative(default(E)))
  diagonalized(
    values, vectors, h, true, C, N, 1, Matrix[C, N], Vector[Real[D], N], int32
  )

proc vendorSingularValues*[E: VendorElement; R; N: static[int]; G](
  s: var Field[Vector[R, N]];
  a: Field[TaggedMatrix[E, N, G]]
): int {.untyped.} =
  ## The singular values of each matrix, in descending order, computed in
  ## double precision. On HIP by rocSOLVER's gesvd: Golub-Kahan reduction to
  ## bidiagonal form and the QR algorithm, as LAPACK's xGESVD (Golub and
  ## Kahan, SIAM J. Numer. Anal. B 2 (1965) 205; Golub and Reinsch, Numer.
  ## Math. 14 (1970) 403; Golub and Van Loan, Matrix Computations, 4th ed.,
  ## 2013, section 8.6). On CUDA by Jacobi rotations (Demmel and Veselić,
  ## SIAM J. Matrix Anal. Appl. 13 (1992) 1204), cuSOLVER's gesvdjBatched,
  ## for N up to 32 only. Returns the number of matrices for which they did
  ## not converge.
  when R isnot typeof(norm2(default(E))):
    {.error: "singular values are the real numbers of the precision".}
  type C = typeof(iterative(default(E)))
  var
    u = default(Field[Matrix[E, N]])
    v = default(Field[Matrix[E, N]])
  decomposed(
    u, s, v, a, false, C, N, 1, Matrix[C, N], Vector[Real[D], N], int32
  )

proc vendorSingularValueDecomposition*[E: VendorElement; R; N: static[int]; G](
  u: var Field[Matrix[E, N]];
  s: var Field[Vector[R, N]];
  v: var Field[Matrix[E, N]];
  a: Field[TaggedMatrix[E, N, G]]
): int {.untyped.} =
  ## The singular values as vendorSingularValues gives them, and unitary
  ## (orthogonal) U and V with a = U diag(s) V†. Their columns are the left
  ## and right singular vectors.
  when R isnot typeof(norm2(default(E))):
    {.error: "singular values are the real numbers of the precision".}
  type C = typeof(iterative(default(E)))
  decomposed(
    u, s, v, a, true, C, N, 1, Matrix[C, N], Vector[Real[D], N], int32
  )

# Vectors of matrices at sites, as in gauge fields. The procedures are those
# for matrices, for each of the K matrices of a site.

proc vendorProduct*[E: VendorElement; N, K: static[int]; GA, GB](
  c: var Field[Vector[Matrix[E, N], K]];
  a: Field[Vector[TaggedMatrix[E, N, GA], K]];
  b: Field[Vector[TaggedMatrix[E, N, GB], K]];
  formA, formB = Plain
) {.untyped.} =
  type C = typeof(linear(default(E)))
  multiplied(c, a, b, formA, formB, C, N, K, Vector[Matrix[C, N], K])

proc vendorProduct*[E: VendorElement; N, K: static[int]; G: LieGroup](
  c: var Field[Vector[TaggedMatrix[E, N, G], K]];
  a, b: Field[Vector[TaggedMatrix[E, N, G], K]];
  formA, formB = Plain
) {.untyped.} =
  type C = typeof(linear(default(E)))
  multiplied(c, a, b, formA, formB, C, N, K, Vector[Matrix[C, N], K])

proc vendorInverse*[E: VendorElement; N, K: static[int]; G](
  r: var Field[Vector[Matrix[E, N], K]];
  a: Field[Vector[TaggedMatrix[E, N, G], K]]
): int {.untyped.} =
  type C = typeof(linear(default(E)))
  inverted(
    r, a, C, N, K, Vector[Matrix[C, N], K], Vector[Vector[int32, N], K],
    Vector[int32, K]
  )

proc vendorInverse*[E: VendorElement; N, K: static[int]; G: LieGroup](
  r: var Field[Vector[TaggedMatrix[E, N, G], K]];
  a: Field[Vector[TaggedMatrix[E, N, G], K]]
): int {.untyped.} =
  type C = typeof(linear(default(E)))
  inverted(
    r, a, C, N, K, Vector[Matrix[C, N], K], Vector[Vector[int32, N], K],
    Vector[int32, K]
  )

proc vendorSolve*[E: VendorElement; N, K: static[int]; G](
  x: var Field[Vector[Vector[E, N], K]];
  a: Field[Vector[TaggedMatrix[E, N, G], K]];
  b: Field[Vector[Vector[E, N], K]]
): int {.untyped.} =
  type C = typeof(linear(default(E)))
  solved(
    x, a, b, 1, C, N, K, Vector[Matrix[C, N], K], Vector[Vector[C, N], K],
    Vector[Vector[int32, N], K], Vector[int32, K]
  )

proc vendorSolve*[E: VendorElement; N, K: static[int]; G, GB](
  x: var Field[Vector[Matrix[E, N], K]];
  a: Field[Vector[TaggedMatrix[E, N, G], K]];
  b: Field[Vector[TaggedMatrix[E, N, GB], K]]
): int {.untyped.} =
  type C = typeof(linear(default(E)))
  solved(
    x, a, b, N, C, N, K, Vector[Matrix[C, N], K], Vector[Matrix[C, N], K],
    Vector[Vector[int32, N], K], Vector[int32, K]
  )

proc vendorDeterminant*[E: VendorElement; N, K: static[int]; G](
  d: var Field[Vector[E, K]];
  a: Field[Vector[TaggedMatrix[E, N, G], K]]
) {.untyped.} =
  type C = typeof(linear(default(E)))
  determined(
    d, a, C, N, K, Vector[Matrix[C, N], K], Vector[Vector[int32, N], K],
    Vector[int32, K]
  )

proc vendorEigenvalues*[E: VendorElement; R; N, K: static[int]; G](
  values: var Field[Vector[Vector[R, N], K]];
  h: Field[Vector[TaggedMatrix[E, N, G], K]]
): int {.untyped.} =
  when R isnot typeof(norm2(default(E))):
    {.error: "eigenvalues are the real numbers of the matrices' precision".}
  type C = typeof(iterative(default(E)))
  var vectors = default(Field[Vector[Matrix[E, N], K]])
  diagonalized(
    values, vectors, h, false, C, N, K, Vector[Matrix[C, N], K],
    Vector[Vector[Real[D], N], K], Vector[int32, K]
  )

proc vendorEigensystem*[E: VendorElement; R; N, K: static[int]; G](
  values: var Field[Vector[Vector[R, N], K]];
  vectors: var Field[Vector[Matrix[E, N], K]];
  h: Field[Vector[TaggedMatrix[E, N, G], K]]
): int {.untyped.} =
  when R isnot typeof(norm2(default(E))):
    {.error: "eigenvalues are the real numbers of the matrices' precision".}
  type C = typeof(iterative(default(E)))
  diagonalized(
    values, vectors, h, true, C, N, K, Vector[Matrix[C, N], K],
    Vector[Vector[Real[D], N], K], Vector[int32, K]
  )

proc vendorSingularValues*[E: VendorElement; R; N, K: static[int]; G](
  s: var Field[Vector[Vector[R, N], K]];
  a: Field[Vector[TaggedMatrix[E, N, G], K]]
): int {.untyped.} =
  when R isnot typeof(norm2(default(E))):
    {.error: "singular values are the real numbers of the precision".}
  type C = typeof(iterative(default(E)))
  var
    u = default(Field[Vector[Matrix[E, N], K]])
    v = default(Field[Vector[Matrix[E, N], K]])
  decomposed(
    u, s, v, a, false, C, N, K, Vector[Matrix[C, N], K],
    Vector[Vector[Real[D], N], K], Vector[int32, K]
  )

proc vendorSingularValueDecomposition*[
  E: VendorElement; R; N, K: static[int]; G
](
  u: var Field[Vector[Matrix[E, N], K]];
  s: var Field[Vector[Vector[R, N], K]];
  v: var Field[Vector[Matrix[E, N], K]];
  a: Field[Vector[TaggedMatrix[E, N, G], K]]
): int {.untyped.} =
  when R isnot typeof(norm2(default(E))):
    {.error: "singular values are the real numbers of the precision".}
  type C = typeof(iterative(default(E)))
  decomposed(
    u, s, v, a, true, C, N, K, Vector[Matrix[C, N], K],
    Vector[Vector[Real[D], N], K], Vector[int32, K]
  )
