#[
file: src/qremix/linalg/vendor/cuda.nim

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

## cuBLAS and cuSOLVER, NVIDIA's BLAS and LAPACK for CUDA, on batches of n by
## n matrices that lie one after another in device memory, each column by
## column. A program built for CUDA links both when it imports this module.
##
## cuBLAS multiplies strided batches, and factors, inverts and solves batches
## that it takes as arrays of the addresses of their matrices. These arrays
## are made on the host, copied to the device and kept for the next batch at
## the same place. cuSOLVER's batched Jacobi eigensolver and singular value
## decomposition take n up to 32; its XsyevBatched takes larger Hermitian
## matrices. Its routines get their workspace from here, and large batches
## go to them in pieces of fewer than 2³¹ entries.
##
## Neither the Jacobi routines nor the build of this module for CUDA have run
## yet: tests/linalg/tvendoreigen.nim checks them, with the matrices of norm
## near 10⁻⁶ and the sizes that are not powers of two at which rocSOLVER's
## Jacobi routines failed.
##
## The handles are made for the rank's device when a routine is first called.
## They work in the stream of QrEmiX's kernels, and go in remix.finalize().

import qremix/backend/device
import qremix/backend/memory
import qremix/backend/session
import qremix/backend/target
import qremix/field/tensors
import qremix/linalg/vendor/common

# Other builds compile this module too, when they import the vendor module,
# and must find nothing here.
when remixBackend == "cuda":
  const
    Lower = cint(0)
    NoVectors = cint(0)
    Vectors = cint(1)
    RealDouble = cint(1) ## cudaDataType CUDA_R_64F
    ComplexDouble = cint(5) ## CUDA_C_64F
    MaxSweeps = cint(100) ## Jacobi sweeps before a matrix has not converged
    JacobiLimit = 32 ## The largest n of cuSOLVER's batched Jacobi routines
    KeptTables = 16 ## Arrays of addresses kept for later batches

  const
    rightVectorsAdjoined* = false
      ## Whether the right singular vectors come as the rows of V†
    largestSingularBatch* = JacobiLimit
      ## The largest n of a batched singular value decomposition

  {.passL: "-lcusolver".}
  {.passL: "-lcublas".}

  template foreign(
    prefix: static[string],
    header: static[string];
    body: untyped
  ) {.plugin: "../../compiler/foreign".}

  # Declared ahead: what foreign declares calls it.
  proc check(status: cint)

  foreign "cublas", "":
    proc Create_v2(h: ptr Address) = discard
    proc Destroy_v2(h: Address) = discard
    proc SetStream_v2(h, stream: Address) = discard

  foreign "cusolverDn", "":
    proc Create(h: ptr Address) = discard
    proc Destroy(h: Address) = discard
    proc SetStream(h, stream: Address) = discard
    proc CreateSyevjInfo(p: ptr Address) = discard
    proc DestroySyevjInfo(p: Address) = discard
    proc XsyevjSetMaxSweeps(p: Address; sweeps: cint) = discard
    proc CreateGesvdjInfo(p: ptr Address) = discard
    proc DestroyGesvdjInfo(p: Address) = discard
    proc XgesvdjSetMaxSweeps(p: Address; sweeps: cint) = discard
    proc CreateParams(p: ptr Address) = discard
    proc DestroyParams(p: Address) = discard
    proc XsyevBatched_bufferSize(
      h, params: Address;
      vectors, part: cint;
      n: int64;
      typeA: cint;
      a: Address;
      lda: int64;
      typeW: cint;
      w: Address;
      computeType: cint;
      deviceBytes, hostBytes: ptr int;
      count: int64
    ) = discard
    proc XsyevBatched(
      h, params: Address;
      vectors, part: cint;
      n: int64;
      typeA: cint;
      a: Address;
      lda: int64;
      typeW: cint;
      w: Address;
      computeType: cint;
      device: Address;
      deviceBytes: int;
      host: Address;
      hostBytes: int;
      info: Address;
      count: int64
    ) = discard

  # The routines for each type of number have one name, and the type of their
  # matrices tells them apart.

  template products(prefix, E: untyped) {.untyped.} =
    foreign prefix, "":
      proc gemmStridedBatched(
        h: Address;
        formA, formB: cint;
        m, n, k: cint;
        alpha, a: ptr E;
        lda: cint;
        strideA: int64;
        b: ptr E;
        ldb: cint;
        strideB: int64;
        beta, c: ptr E;
        ldc: cint;
        strideC: int64;
        count: cint
      ) = discard

  template factors(prefix, E: untyped) {.untyped.} =
    foreign prefix, "":
      proc getrfBatched(
        h: Address;
        n: cint;
        a: ptr ptr E;
        lda: cint;
        pivots, info: Address;
        count: cint
      ) = discard
      proc getriBatched(
        h: Address;
        n: cint;
        a: ptr ptr E;
        lda: cint;
        pivots: Address;
        c: ptr ptr E;
        ldc: cint;
        info: Address;
        count: cint
      ) = discard
      proc getrsBatched(
        h: Address;
        form: cint;
        n, columns: cint;
        a: ptr ptr E;
        lda: cint;
        pivots: Address;
        b: ptr ptr E;
        ldb: cint;
        info: ptr cint;
        count: cint
      ) = discard

  template eigensystems(prefix, E: untyped) {.untyped.} =
    foreign prefix, "":
      proc evjBatched_bufferSize(
        h: Address;
        vectors, part: cint;
        n: cint;
        a: ptr E;
        lda: cint;
        w: Address;
        work: ptr cint;
        params: Address;
        count: cint
      ) = discard
      proc evjBatched(
        h: Address;
        vectors, part: cint;
        n: cint;
        a: ptr E;
        lda: cint;
        w: Address;
        work: ptr E;
        size: cint;
        info, params: Address;
        count: cint
      ) = discard

  template decompositions(prefix, E: untyped) {.untyped.} =
    foreign prefix, "":
      proc gesvdjBatched_bufferSize(
        h: Address;
        vectors: cint;
        m, n: cint;
        a: ptr E;
        lda: cint;
        s, u: Address;
        ldu: cint;
        v: Address;
        ldv: cint;
        work: ptr cint;
        params: Address;
        count: cint
      ) = discard
      proc gesvdjBatched(
        h: Address;
        vectors: cint;
        m, n: cint;
        a: ptr E;
        lda: cint;
        s, u: Address;
        ldu: cint;
        v: Address;
        ldv: cint;
        work: ptr E;
        size: cint;
        info, params: Address;
        count: cint
      ) = discard

  products("cublasS", Real[S])
  products("cublasD", Real[D])
  products("cublasC", Complex[S])
  products("cublasZ", Complex[D])
  factors("cublasS", Real[S])
  factors("cublasD", Real[D])
  factors("cublasC", Complex[S])
  factors("cublasZ", Complex[D])
  eigensystems("cusolverDnDsy", Real[D])
  eigensystems("cusolverDnZhe", Complex[D])
  decompositions("cusolverDnD", Real[D])
  decompositions("cusolverDnZ", Complex[D])

  proc check(status: cint) =
    if status != 0: fail("cuBLAS or cuSOLVER: status " & $status)

  type
    Table = object
      ## The addresses of the matrices of a batch, on the device
      base: Address
      stride, count: int
      data: Scratch

    Library = ref object
      blas, solver, stream: Address
      eigen, singular, params: Address ## Options of cuSOLVER's routines
      tables: seq[Table]
      device, host: Scratch ## Workspace for cuSOLVER
      deviceBytes, hostBytes: int

  let library = Library(
    blas: nil, solver: nil, stream: nil, eigen: nil, singular: nil, params: nil,
    tables: @[], deviceBytes: 0, hostBytes: 0
  )

  proc release() =
    # In remix.finalize(), once the device has done its work. A later call
    # makes the handles again.
    let l = library
    if l.blas == nil: return
    discard DestroySyevjInfoStatus(l.eigen)
    discard DestroyGesvdjInfoStatus(l.singular)
    discard DestroyParamsStatus(l.params)
    discard DestroyStatus(l.solver)
    discard Destroy_v2Status(l.blas)
    l.blas = nil
    l.stream = nil
    l.tables.shrink 0
    l.device = Scratch()
    l.host = Scratch()
    l.deviceBytes = 0
    l.hostBytes = 0

  proc opened(): Library =
    ## The handles, in the stream of QrEmiX's kernels
    let stream = kernelStream()
    result = library
    if result.blas == nil:
      Create_v2(addr result.blas)
      Create(addr result.solver)
      CreateSyevjInfo(addr result.eigen)
      XsyevjSetMaxSweeps(result.eigen, MaxSweeps)
      CreateGesvdjInfo(addr result.singular)
      XgesvdjSetMaxSweeps(result.singular, MaxSweeps)
      CreateParams(addr result.params)
      remix.atFinalize(release)
    if result.stream != stream:
      SetStream_v2(result.blas, stream)
      SetStream(result.solver, stream)
      result.stream = stream

  proc addresses(base: Address; stride, count: int): Address =
    ## The addresses of the count matrices or vectors at base, stride bytes
    ## apart, on the device
    let l = opened()
    for i in 0..<l.tables.len:
      if l.tables[i].base == base and l.tables[i].stride == stride and
          l.tables[i].count == count:
        return l.tables[i].data.data

    var table = Table(
      base: base, stride: stride, count: count,
      data: newScratch(count*sizeof(Address), true)
    )
    let
      host = newScratch(count*sizeof(Address), false)
      entries = cast[ptr UncheckedArray[uint]](host.data)
    for i in 0..<count: entries[i] = cast[uint](base) + uint(i*stride)
    copyBytes(table.data.data, host.data, count*sizeof(Address))
    result = table.data.data
    if l.tables.len >= KeptTables: l.tables.delete 0
    l.tables.add table

  proc workspace(bytes: int): Address =
    ## Device memory for cuSOLVER, until the next call
    let l = opened()
    if bytes > l.deviceBytes or l.device.data == nil:
      l.deviceBytes = max(bytes, 1)
      l.device = newScratch(l.deviceBytes, true)
    l.device.data

  proc hostWorkspace(bytes: int): Address =
    let l = opened()
    if bytes > l.hostBytes or l.host.data == nil:
      l.hostBytes = max(bytes, 1)
      l.host = newScratch(l.hostBytes, false)
    l.host.data

  func operation(form: MatrixForm): cint = cint(ord(form))

  proc multiplyBatch*[E: LibraryElement](
    n: int;
    formA, formB: MatrixForm;
    a, b, c: Address;
    count: int
  ) {.untyped.} =
    ## c = formA(a) formB(b) for each of the count matrices of the batches
    let m = cint(n)
    var
      one = unit(E)
      zero = default(E)

    gemmStridedBatched(
      opened().blas, operation(formA), operation(formB), m, m, m, addr one,
      cast[ptr E](a), m, n*n, cast[ptr E](b), m, n*n, addr zero,
      cast[ptr E](c), m, n*n, cint(count)
    )

  proc factorBatch*[E: LibraryElement](
    n: int;
    a, pivots, info: Address;
    count: int
  ) {.untyped.} =
    ## The LU factors of each matrix, with partial pivoting, in its place. An
    ## info of k > 0 means that U[k, k] is zero.
    let matrices = cast[ptr ptr E](addresses(a, n*n*sizeof(E), count))
    getrfBatched(
      opened().blas, cint(n), matrices, cint(n), pivots, info, cint(count)
    )

  proc invertBatch*[E: LibraryElement](
    n: int;
    lu, pivots, inverse, info: Address;
    count: int
  ) {.untyped.} =
    ## The inverse of each matrix from its LU factors. An info of k > 0 means
    ## that the matrix is singular.
    let
      factors = cast[ptr ptr E](addresses(lu, n*n*sizeof(E), count))
      inverses = cast[ptr ptr E](addresses(inverse, n*n*sizeof(E), count))
    getriBatched(
      opened().blas, cint(n), factors, cint(n), pivots, inverses, cint(n),
      info, cint(count)
    )

  proc solveBatch*[E: LibraryElement](
    n, columns: int;
    lu, pivots, b: Address;
    count: int
  ) {.untyped.} =
    ## Replace each b, n by columns, with the solution x of a x = b, from the
    ## LU factors of a.
    let
      factors = cast[ptr ptr E](addresses(lu, n*n*sizeof(E), count))
      sides = cast[ptr ptr E](addresses(b, n*columns*sizeof(E), count))
    var outcome = cint(0)
    getrsBatched(
      opened().blas, operation(Plain), cint(n), cint(columns), factors,
      cint(n), pivots, sides, cint(n), addr outcome, cint(count)
    )
    if outcome != 0: fail("cuBLAS getrsBatched: invalid argument")

  func shifted(p: Address; bytes: int): Address =
    ## p moved by bytes; nil stays nil
    result = p
    if p != nil: result = cast[Address](cast[uint](p) + uint(bytes))

  template pieces(n, count: int; body: untyped) {.untyped.} =
    ## Run body for first and size of pieces of the batch, for routines that
    ## count its entries, n² for each matrix, in 32 bits
    let most {.inject.} = max(1, int(high(int32)) div (n*n))
    var first {.inject.} = 0
    while first < count:
      let size {.inject.} = min(most, count - first)
      body
      first += size

  proc hermitianBatch*[E: Real[D] | Complex[D]; N: static[int]](
    vectors: bool;
    a, values, info: Address;
    count: int
  ) {.untyped.} =
    ## The eigenvalues of each Hermitian matrix, from its lower triangle, in
    ## ascending order. With vectors, the matrix is replaced by its
    ## eigenvectors, as columns. Up to N = 32, by Jacobi rotations, where an
    ## info of N + 1 means that they did not converge, and beyond by
    ## XsyevBatched, which older CUDA toolkits lack. Both take at most
    ## 2³¹ - 1 entries of matrices at once, so a large batch goes in pieces.
    let
      l = opened()
      n = N
      wanted = if vectors: Vectors else: NoVectors
      kind = when E is Real[D]: RealDouble else: ComplexDouble
    pieces(n, count):
      let
        x = shifted(a, first*n*n*sizeof(E))
        w = shifted(values, first*n*sizeof(float64))
        z = shifted(info, first*sizeof(int32))
      when N <= JacobiLimit:
        var work = cint(0)
        evjBatched_bufferSize(
          l.solver, wanted, Lower, cint(n), cast[ptr E](x), cint(n), w,
          addr work, l.eigen, cint(size)
        )
        evjBatched(
          l.solver, wanted, Lower, cint(n), cast[ptr E](x), cint(n), w,
          cast[ptr E](workspace(int(work)*sizeof(E))), work, z, l.eigen,
          cint(size)
        )
      else:
        var
          deviceBytes = 0
          hostBytes = 0
        XsyevBatched_bufferSize(
          l.solver, l.params, wanted, Lower, n, kind, x, n, RealDouble, w,
          kind, addr deviceBytes, addr hostBytes, size
        )
        XsyevBatched(
          l.solver, l.params, wanted, Lower, n, kind, x, n, RealDouble, w,
          kind, workspace(deviceBytes), deviceBytes, hostWorkspace(hostBytes),
          hostBytes, z, size
        )

  proc singularBatch*[E: Real[D] | Complex[D]](
    n: int;
    vectors: bool;
    a, s, u, v, info: Address;
    count: int
  ) {.untyped.} =
    ## The singular values of each matrix, in descending order, by Jacobi
    ## rotations, which overwrite it, for n up to 32. With vectors, also the
    ## left and right singular vectors as the columns of u and v. Without, u
    ## and v can be nil. An info of n + 1 means that the rotations did not
    ## converge.
    let
      l = opened()
      wanted = if vectors: Vectors else: NoVectors
    if n > JacobiLimit: fail("cuSOLVER's batched SVD takes n up to 32")
    pieces(n, count):
      let
        x = shifted(a, first*n*n*sizeof(E))
        w = shifted(s, first*n*sizeof(float64))
        left = shifted(u, first*n*n*sizeof(E))
        right = shifted(v, first*n*n*sizeof(E))
        z = shifted(info, first*sizeof(int32))
      var work = cint(0)
      gesvdjBatched_bufferSize(
        l.solver, wanted, cint(n), cint(n), cast[ptr E](x), cint(n), w, left,
        cint(n), right, cint(n), addr work, l.singular, cint(size)
      )
      gesvdjBatched(
        l.solver, wanted, cint(n), cint(n), cast[ptr E](x), cint(n), w, left,
        cint(n), right, cint(n), cast[ptr E](workspace(int(work)*sizeof(E))),
        work, z, l.singular, cint(size)
      )
