#[
file: benchmarks/qremix/vendor.nim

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

## The GPU vendor's batched linear algebra against simple site code of
## QrEmiX's own, for complex double precision matrices of size N = 3, 8, 16,
## 32 and 64, or those given after the usual arguments: LATTICE RANKS
## DIRECTORY [N ...]. Only QrEmiX has this program, and run.py leaves it out.
## For N where a field of matrices of the lattice would take more than 256
## MB, its longest local extents are halved until it does not.
##
## The site code: products by tensors' `*`; inverses by Gauss-Jordan
## elimination and solutions with determinants by Gaussian elimination, with
## partial pivoting (Golub and Van Loan, Matrix Computations, 4th ed., 2013,
## sections 3.2 and 3.4); eigenvalues by cyclic Jacobi rotations (Jacobi, J.
## Reine Angew. Math. 30 (1846) 51; Golub and Van Loan, section 8.5); and
## singular values as the square roots of the eigenvalues of a†a, which is
## less accurate for small ones but costs about what a Jacobi SVD does. Each
## takes one site per thread. The vendor's times include copying the
## matrices into and out of its batches.
##
## Besides the times, it prints the arithmetic of a call by vendorFlops, for
## rates, and the largest difference of the two results.

import qremix
import qremix/linalg/vendor
import bench

import std/cmdline
import std/math

const Budget = 1 shl 28 ## Bytes of a field of matrices, at most

func reciprocal(z: Complex[D]): Complex[D] {.acceleratorInline.} =
  conj(z)/norm2(z)

func inverted[N: static[int]](
  a: Matrix[Complex[D], N]
): Matrix[Complex[D], N] {.acceleratorInline.} =
  ## Gauss-Jordan elimination with partial pivoting
  var
    m = a
    r = default(Matrix[Complex[D], N])
  for i in 0..<N: r[i, i] = makeComplex[D](1, 0)
  for k in 0..<N:
    var
      p = k
      best = norm2(m[k, k]).toDouble
    for i in k + 1..<N:
      let size = norm2(m[i, k]).toDouble
      if size > best:
        best = size
        p = i
    if p != k:
      for j in 0..<N:
        let
          x = m[k, j]
          y = r[k, j]
        m[k, j] = m[p, j]
        m[p, j] = x
        r[k, j] = r[p, j]
        r[p, j] = y
    let pivot = reciprocal(m[k, k])
    for j in 0..<N:
      m[k, j] = pivot*m[k, j]
      r[k, j] = pivot*r[k, j]
    for i in 0..<N:
      if i != k:
        let f = m[i, k]
        for j in 0..<N:
          m[i, j] = m[i, j] - f*m[k, j]
          r[i, j] = r[i, j] - f*r[k, j]
  r

func eliminated[N: static[int]](
  a: Matrix[Complex[D], N];
  b: Vector[Complex[D], N];
  determinant: var Complex[D]
): Vector[Complex[D], N] {.acceleratorInline.} =
  ## Gaussian elimination with partial pivoting and back substitution
  var
    m = a
    x = b
  determinant = makeComplex[D](1, 0)
  for k in 0..<N:
    var
      p = k
      best = norm2(m[k, k]).toDouble
    for i in k + 1..<N:
      let size = norm2(m[i, k]).toDouble
      if size > best:
        best = size
        p = i
    if p != k:
      determinant = -determinant
      for j in 0..<N:
        let y = m[k, j]
        m[k, j] = m[p, j]
        m[p, j] = y
      let y = x[k]
      x[k] = x[p]
      x[p] = y
    determinant = determinant*m[k, k]
    let pivot = reciprocal(m[k, k])
    for i in k + 1..<N:
      let f = m[i, k]*pivot
      for j in k + 1..<N: m[i, j] = m[i, j] - f*m[k, j]
      x[i] = x[i] - f*x[k]
  for i in countdown(N - 1, 0):
    var sum = x[i]
    for j in i + 1..<N: sum = sum - m[i, j]*x[j]
    x[i] = sum*reciprocal(m[i, i])
  x

func jacobi[N: static[int]](
  a: Matrix[Complex[D], N]
): Vector[Real[D], N] {.acceleratorInline.} =
  ## The eigenvalues of a Hermitian matrix, ascending, by cyclic Jacobi
  ## rotations until the off-diagonal part is below 10⁻³⁰ of the whole
  var
    m = a
    whole = 0.0
  for i in 0..<N:
    for j in 0..<N: whole += norm2(m[i, j]).toDouble
  for sweep in 0..<30:
    var off = 0.0
    for i in 0..<N:
      for j in 0..<N:
        if i != j: off += norm2(m[i, j]).toDouble
    if off > 1e-30*whole:
      for p in 0..<N - 1:
        for q in p + 1..<N:
          let g = sqrt(norm2(m[p, q]).toDouble)
          if g > 0:
            let
              e = makeComplex[D](m[p, q].re/g, m[p, q].im/g)
              tau = (m[q, q].re - m[p, p].re)/(2*g)
              t = (if tau >= 0: 1.0 else: -1.0)/(abs(tau) + sqrt(1 + tau*tau))
              c = 1/sqrt(1 + t*t)
              s = t*c
            for k in 0..<N:
              let
                x = m[k, p]
                y = m[k, q]
              m[k, p] = c*x - s*conj(e)*y
              m[k, q] = s*x + c*conj(e)*y
            for k in 0..<N:
              let
                x = m[p, k]
                y = m[q, k]
              m[p, k] = c*x - s*e*y
              m[q, k] = s*x + c*e*y
  result = default(Vector[Real[D], N])
  for i in 0..<N: result[i] = makeReal[D](m[i, i].re)
  for i in 0..<N - 1:
    for j in i + 1..<N:
      if result[j].toDouble < result[i].toDouble:
        let y = result[i]
        result[i] = result[j]
        result[j] = y

proc fitted(l: Lattice[RemixLanes]; n: int): Lattice[RemixLanes] =
  ## The lattice, halved along its longest local extents until a field of n
  ## by n complex matrices takes at most Budget bytes
  let g = l.geometry
  var
    dims: seq[int] = @[]
    ranks: seq[int] = @[]
    volume = 1
  for d in 0..<g.rank:
    dims.add g.globalDims[d]
    ranks.add g.rankGrid[d]
    volume *= g.globalDims[d]
  var widest = 0
  while widest >= 0 and volume*n*n*sizeof(Complex[D]) > Budget:
    widest = -1
    for d in 0..<dims.len:
      let local = dims[d] div ranks[d]
      if local >= 8 and
          (widest < 0 or local > dims[widest] div ranks[widest]):
        widest = d
    if widest >= 0:
      volume = volume div 2
      dims[widest] = dims[widest] div 2
  newLattice(dims, mpi = ranks)

proc note(what: string; n: int; value: float64) =
  print what, " N=", n, " ", value

proc largest(l: Lattice[RemixLanes]; e: Field[Real[D]]): float64 =
  result = 0
  within Accelerator:
    let v = e.view(Read)
    result.reduce(max) for n in l.sites(Dense): return v[n]

proc measure[N: static[int]](whole: Lattice[RemixLanes]) =
  type C = Complex[D]
  let
    l = fitted(whole, N)
    sites = float64(l.globalSites)
  var
    rng = l.newRNGField(Philox4x64, uint64(N))
    a = l.newField(Matrix[C, N])
    b = l.newField(Matrix[C, N])
    h = l.newField(Matrix[C, N])
    v = l.newField(Vector[C, N])
    own = l.newField(Matrix[C, N])
    theirs = l.newField(Matrix[C, N])
    x = l.newField(Vector[C, N])
    y = l.newField(Vector[C, N])
    d = l.newField(C)
    e = l.newField(C)
    w = l.newField(Vector[Real[D], N])
    z = l.newField(Vector[Real[D], N])
    gap = l.newField(Real[D])
  rng.gaussian(a)
  rng.gaussian(b)
  rng.gaussian(v)
  within Accelerator:
    let p = a.view(Read)
    var q = h.view(WriteDiscard)
    parallel for n in l.sites(Dense): q[n] = p[n] + adj(p[n])
  note("sites", N, sites)

  bench("product in-house N=" & $N):
    within Accelerator:
      let
        p = a.view(Read)
        q = b.view(Read)
      var r = own.view(WriteDiscard)
      parallel for n in l.sites(Dense): r[n] = p[n]*q[n]
  bench("product vendor N=" & $N): vendorProduct(theirs, a, b)
  within Accelerator:
    let
      p = own.view(Read)
      q = theirs.view(Read)
    var g = gap.view(WriteDiscard)
    parallel for n in l.sites(Dense): g[n] = norm2(p[n] - q[n])
  note("flops product", N, sites*vendorFlops(Products, N, true))
  note("difference product", N, sqrt(largest(l, gap)))

  bench("inverse in-house N=" & $N):
    within Accelerator:
      let p = a.view(Read)
      var r = own.view(WriteDiscard)
      parallel for n in l.sites(Dense): r[n] = inverted(p[n])
  bench("inverse vendor N=" & $N): discard vendorInverse(theirs, a)
  within Accelerator:
    let
      p = own.view(Read)
      q = theirs.view(Read)
    var g = gap.view(WriteDiscard)
    parallel for n in l.sites(Dense): g[n] = norm2(p[n] - q[n])
  note("flops inverse", N, sites*vendorFlops(Inverses, N, true))
  note("difference inverse", N, sqrt(largest(l, gap)))

  bench("solve and determinant in-house N=" & $N):
    within Accelerator:
      let
        p = a.view(Read)
        q = v.view(Read)
      var
        r = x.view(WriteDiscard)
        s = d.view(WriteDiscard)
      parallel for n in l.sites(Dense):
        var determinant = makeComplex[D](0, 0)
        r[n] = eliminated(p[n], q[n], determinant)
        s[n] = determinant
  bench("solve vendor N=" & $N): discard vendorSolve(y, a, v)
  bench("determinant vendor N=" & $N): vendorDeterminant(e, a)
  within Accelerator:
    let
      p = x.view(Read)
      q = y.view(Read)
      s = d.view(Read)
      t = e.view(Read)
    var g = gap.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      g[n] = max(norm2(p[n] - q[n]), norm2(s[n] - t[n])/norm2(t[n]))
  note("flops solve", N, sites*vendorFlops(Solutions, N, true))
  note("flops determinant", N, sites*vendorFlops(Determinants, N, true))
  note("difference solve and determinant", N, sqrt(largest(l, gap)))

  bench("eigenvalues in-house N=" & $N):
    within Accelerator:
      let p = h.view(Read)
      var r = w.view(WriteDiscard)
      parallel for n in l.sites(Dense): r[n] = jacobi(p[n])
  bench("eigenvalues vendor N=" & $N): discard vendorEigenvalues(z, h)
  within Accelerator:
    let
      p = w.view(Read)
      q = z.view(Read)
    var g = gap.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      var worst = 0.0
      for i in 0..<N:
        worst = max(worst, abs(p[n][i].toDouble - q[n][i].toDouble))
      g[n] = makeReal[D](worst*worst)
  note("flops eigenvalues", N, sites*vendorFlops(Eigensystems, N, true))
  note("difference eigenvalues", N, sqrt(largest(l, gap)))

  when vendorSupports(SingularValueDecompositions, N):
    bench("singular values in-house N=" & $N):
      within Accelerator:
        let p = a.view(Read)
        var r = w.view(WriteDiscard)
        parallel for n in l.sites(Dense):
          let
            m = p[n]
            values = jacobi(adj(m)*m)
          var s = default(Vector[Real[D], N])
          for i in 0..<N:
            s[i] = makeReal[D](sqrt(max(values[N - 1 - i].toDouble, 0.0)))
          r[n] = s
    bench("singular values vendor N=" & $N):
      discard vendorSingularValues(z, a)
    within Accelerator:
      let
        p = w.view(Read)
        q = z.view(Read)
      var g = gap.view(WriteDiscard)
      parallel for n in l.sites(Dense):
        var worst = 0.0
        for i in 0..<N:
          worst = max(worst, abs(p[n][i].toDouble - q[n][i].toDouble))
        g[n] = makeReal[D](worst*worst)
    note(
      "flops singular values", N,
      sites*vendorFlops(SingularValueDecompositions, N, true)
    )
    note("difference singular values", N, sqrt(largest(l, gap)))

proc main() =
  when not vendorLinalg:
    print "vendor: this build has no vendor linear algebra"
  else:
    let l = lattice()
    var sizes: seq[int] = @[]
    for i in 4..paramCount():
      var size = 0
      for c in paramStr(i): size = 10*size + ord(c) - ord('0')
      sizes.add size
    if sizes.len == 0: sizes = @[3, 8, 16, 32, 64]
    for size in sizes:
      case size
      of 3: measure[3](l)
      of 8: measure[8](l)
      of 16: measure[16](l)
      of 32: measure[32](l)
      of 64: measure[64](l)
      else: require(false, "N is one of 3, 8, 16, 32 and 64")

remix.init()
main()
remix.finalize()
