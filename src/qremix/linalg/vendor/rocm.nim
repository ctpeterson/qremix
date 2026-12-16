#[
file: src/qremix/linalg/vendor/rocm.nim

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

## rocBLAS and rocSOLVER, the BLAS and LAPACK of ROCm, on batches of n by n
## matrices that lie one after another in device memory, each column by
## column. A program built for HIP links both when it imports this module.
##
## rocSOLVER, not hipSOLVER, because every routine here has a strided batched
## form in rocSOLVER, for any n, that reports each matrix's outcome in an
## array on the device and finds its own workspace. hipSOLVER copies
## cuSOLVER's interface onto rocSOLVER, with cuSOLVER's limits on the size of
## batched Jacobi routines and its workspace queries. rocBLAS, not hipBLAS,
## because rocSOLVER takes rocBLAS's handle, so one handle serves both.
##
## Eigensystems and singular value decompositions use rocSOLVER's syev, heev
## and gesvd, not its Jacobi routines syevj, heevj and gesvdj. In the tests of
## this module, the Jacobi routines gave wrong eigenvalues and singular values
## for some matrices while reporting success: for n that are not powers of
## two, different matrices from one run to the next, and for matrices of norm
## near 10⁻⁶, whose convergence test is absolute.
##
## The handle is made for the rank's device when a routine is first called. It
## works in the stream of QrEmiX's kernels, and goes in remix.finalize().

import qremix/backend/device
import qremix/backend/memory
import qremix/backend/session
import qremix/backend/target
import qremix/field/tensors
import qremix/linalg/vendor/common

# Other builds compile this module too, when they import the vendor module,
# and must find nothing here.
when remixBackend == "hip":
  const
    PerformanceDegraded = cint(7) ## Success with less memory than it wanted
    Lower = cint(122)
    AllVectors = cint(191)
    NoVectors = cint(194)
    OutOfPlace = cint(201) ## gesvd may use more memory to go faster
    OriginalVectors = cint(211)
    NoEigenvectors = cint(213)

  const
    rightVectorsAdjoined* = true
      ## Whether the right singular vectors come as the rows of V†
    largestSingularBatch* = high(int32)
      ## The largest n of a batched singular value decomposition

  {.passL: "-lrocsolver".}
  {.passL: "-lrocblas".}

  template foreign(
    prefix: static[string],
    header: static[string];
    body: untyped
  ) {.plugin: "../../compiler/foreign".}

  # Declared ahead: what foreign declares calls it, and it calls
  # status_to_string.
  proc check(status: cint)

  foreign "rocblas_", "":
    proc status_to_string(status: cint): cstring = discard
    proc create_handle(h: ptr Address) = discard
    proc destroy_handle(h: Address) = discard
    proc set_stream(h, stream: Address) = discard

  # The routines for each type of number have one name, and the type of their
  # matrices tells them apart.

  template products(prefix, E: untyped) {.untyped.} =
    foreign prefix, "":
      proc gemm_strided_batched(
        h: Address;
        formA, formB: cint;
        m, n, k: int32;
        alpha, a: ptr E;
        lda: int32;
        strideA: int;
        b: ptr E;
        ldb: int32;
        strideB: int;
        beta, c: ptr E;
        ldc: int32;
        strideC: int;
        count: int32
      ) = discard

  template factors(prefix, E: untyped) {.untyped.} =
    foreign prefix, "":
      proc getrf_strided_batched(
        h: Address;
        m, n: int32;
        a: ptr E;
        lda: int32;
        strideA: int;
        pivots: Address;
        strideP: int;
        info: Address;
        count: int32
      ) = discard
      proc getri_outofplace_strided_batched(
        h: Address;
        n: int32;
        a: ptr E;
        lda: int32;
        strideA: int;
        pivots: Address;
        strideP: int;
        c: ptr E;
        ldc: int32;
        strideC: int;
        info: Address;
        count: int32
      ) = discard
      proc getrs_strided_batched(
        h: Address;
        form: cint;
        n, columns: int32;
        a: ptr E;
        lda: int32;
        strideA: int;
        pivots: Address;
        strideP: int;
        b: ptr E;
        ldb: int32;
        strideB: int;
        count: int32
      ) = discard

  template eigensystems(prefix, E: untyped) {.untyped.} =
    foreign prefix, "":
      proc ev_strided_batched(
        h: Address;
        vectors, part: cint;
        n: int32;
        a: ptr E;
        lda: int32;
        strideA: int;
        values: Address;
        strideW: int;
        work: Address;
        strideE: int;
        info: Address;
        count: int32
      ) = discard

  template decompositions(prefix, E: untyped) {.untyped.} =
    foreign prefix, "":
      proc gesvd_strided_batched(
        h: Address;
        left, right: cint;
        m, n: int32;
        a: ptr E;
        lda: int32;
        strideA: int;
        s: Address;
        strideS: int;
        u: Address;
        ldu: int32;
        strideU: int;
        v: Address;
        ldv: int32;
        strideV: int;
        work: Address;
        strideE: int;
        mode: cint;
        info: Address;
        count: int32
      ) = discard

  products("rocblas_s", Real[S])
  products("rocblas_d", Real[D])
  products("rocblas_c", Complex[S])
  products("rocblas_z", Complex[D])
  factors("rocsolver_s", Real[S])
  factors("rocsolver_d", Real[D])
  factors("rocsolver_c", Complex[S])
  factors("rocsolver_z", Complex[D])
  eigensystems("rocsolver_dsy", Real[D])
  eigensystems("rocsolver_zhe", Complex[D])
  decompositions("rocsolver_d", Real[D])
  decompositions("rocsolver_z", Complex[D])

  proc check(status: cint) =
    if status != 0 and status != PerformanceDegraded:
      fail("rocBLAS: " & fromCString(status_to_string(status)))

  type
    Library = ref object
      handle, stream: Address

  let library = Library(handle: nil, stream: nil)

  proc release() =
    # In remix.finalize(), once the device has done its work. A later call
    # makes the handles again.
    if library.handle != nil: discard destroy_handleStatus(library.handle)
    library.handle = nil
    library.stream = nil

  proc handle(): Address =
    ## The handle, in the stream of QrEmiX's kernels
    let stream = kernelStream()
    if library.handle == nil:
      create_handle(addr library.handle)
      remix.atFinalize(release)
    if library.stream != stream:
      set_stream(library.handle, stream)
      library.stream = stream
    library.handle

  func operation(form: MatrixForm): cint = cint(111 + ord(form))

  proc multiplyBatch*[E: LibraryElement](
    n: int;
    formA, formB: MatrixForm;
    a, b, c: Address;
    count: int
  ) {.untyped.} =
    ## c = formA(a) formB(b) for each of the count matrices of the batches
    let m = int32(n)
    var
      one = unit(E)
      zero = default(E)

    gemm_strided_batched(
      handle(), operation(formA), operation(formB), m, m, m, addr one,
      cast[ptr E](a), m, n*n, cast[ptr E](b), m, n*n, addr zero,
      cast[ptr E](c), m, n*n, int32(count)
    )

  proc factorBatch*[E: LibraryElement](
    n: int;
    a, pivots, info: Address;
    count: int
  ) {.untyped.} =
    ## The LU factors of each matrix, with partial pivoting, in its place. An
    ## info of k > 0 means that U[k, k] is zero.
    let m = int32(n)
    getrf_strided_batched(
      handle(), m, m, cast[ptr E](a), m, n*n, pivots, n, info, int32(count)
    )

  proc invertBatch*[E: LibraryElement](
    n: int;
    lu, pivots, inverse, info: Address;
    count: int
  ) {.untyped.} =
    ## The inverse of each matrix from its LU factors. An info of k > 0 means
    ## that the matrix is singular.
    let m = int32(n)
    getri_outofplace_strided_batched(
      handle(), m, cast[ptr E](lu), m, n*n, pivots, n, cast[ptr E](inverse),
      m, n*n, info, int32(count)
    )

  proc solveBatch*[E: LibraryElement](
    n, columns: int;
    lu, pivots, b: Address;
    count: int
  ) {.untyped.} =
    ## Replace each b, n by columns, with the solution x of a x = b, from the
    ## LU factors of a.
    let m = int32(n)
    getrs_strided_batched(
      handle(), operation(Plain), m, int32(columns), cast[ptr E](lu), m, n*n,
      pivots, n, cast[ptr E](b), m, n*columns, int32(count)
    )

  proc hermitianBatch*[E: Real[D] | Complex[D]; N: static[int]](
    vectors: bool;
    a, values, info: Address;
    count: int
  ) {.untyped.} =
    ## The eigenvalues of each Hermitian matrix, from its lower triangle, in
    ## ascending order, by rocSOLVER's syev or heev: reduction to tridiagonal
    ## form and the QR algorithm. With vectors, the matrix is replaced by its
    ## eigenvectors, as columns. An info of k > 0 means that k off-diagonal
    ## entries did not converge to zero.
    let
      m = int32(N)
      work = newScratch(count*N*sizeof(float64), true)
    ev_strided_batched(
      handle(), if vectors: OriginalVectors else: NoEigenvectors, Lower, m,
      cast[ptr E](a), m, N*N, values, N, work.data, N, info, int32(count)
    )

  proc singularBatch*[E: Real[D] | Complex[D]](
    n: int;
    vectors: bool;
    a, s, u, v, info: Address;
    count: int
  ) {.untyped.} =
    ## The singular values of each matrix, in descending order, by rocSOLVER's
    ## gesvd: reduction to bidiagonal form and the QR algorithm, which
    ## overwrite it. With vectors, also the left singular vectors as the
    ## columns of u, and the right ones as the rows of v, which holds V†.
    ## Without, u and v can be nil. An info of k > 0 means that k entries of
    ## the bidiagonal form did not converge to zero.
    let
      m = int32(n)
      work = newScratch(count*n*sizeof(float64), true)
      wanted = if vectors: AllVectors else: NoVectors
    gesvd_strided_batched(
      handle(), wanted, wanted, m, m, cast[ptr E](a), m, n*n, s, n, u, m, n*n,
      v, m, n*n, work.data, n, OutOfPlace, info, int32(count)
    )
