#[
file: tests/linalg/tvendoreigen.nim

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

## The vendor's Hermitian eigensystems and singular value decompositions on
## fields of matrices against the exact spectra of vendorcases.nim, for
## N = 3, 8, 24, 32, 33, 48 and 64, real and complex numbers, and half,
## single and double precision. A third of the matrices have norms near 10⁻⁶
## and a third near 10⁶, a fifth have equal pairs of eigenvalues or singular
## values, and every matrix of the decompositions has a zero singular value.
## Eigenvectors and singular vectors are not unique, so the test checks that
## they are orthonormal and give back the matrix. A build for the CPU has no
## vendor routines, and only says so.

import qremix
import qremix/linalg/vendor
import vendorcases

import std/math

type Tally = ref object
  failed: int

let tally = Tally(failed: 0)

proc expect(ok: bool; what: string) =
  if not ok:
    print "FAILED: ", what
    inc tally.failed

proc worst[M: static[int]](
  l: Lattice[RemixLanes];
  errors: Field[Vector[Real[D], M]]
): array[M, float64] {.untyped.} =
  ## The largest of each error over all sites of all ranks
  result = default(array[M, float64])
  for k in 0..<M:
    within Accelerator:
      let e = errors.view(Read)
      result[k].reduce(max) for n in l.sites(Dense): return e[n][k]

proc checkEigen[E; N: static[int]](
  l: Lattice[RemixLanes];
  kind: int;
  name: string
) {.untyped.} =
  type R = typeof(norm2(default(E)))
  let
    complex = isComplex(E)
    tolerance = 30.0*float64(N)*epsilon(E)
  var
    h = l.newField(Matrix[E, N])
    values = l.newField(Vector[R, N])
    only = l.newField(Vector[R, N])
    vectors = l.newField(Matrix[E, N])
    errors = l.newField(Vector[Real[D], 4])
  fill(h, 6, 6, kind, false)
  let
    failed = vendorEigensystem(values, vectors, h)
    alone = vendorEigenvalues(only, h)
  expect(failed == 0, name & " " & $N & " eigensystems failed: " & $failed)
  expect(alone == 0, name & " " & $N & " eigenvalues failed: " & $alone)

  within Accelerator:
    let
      w = values.view(Read)
      o = only.view(Read)
      v = vectors.view(Read)
    var e = errors.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        r = reflected(site, 6, 6, kind, N, complex, false)
        size = largest(site, kind, N, complex)
      var
        e0 = 0.0
        e1 = 0.0
        e2 = 0.0
        e3 = 0.0
      for k in 0..<N:
        let exact = diagonalAt(site, kind, N, k, complex)
        e0 = max(e0, sqrt(norm2(widened(w[n][k]) - exact).toDouble))
        e1 = max(e1, sqrt(norm2(widened(o[n][k]) - exact).toDouble))
      for i in 0..<N:
        for j in 0..<N:
          var
            back = makeComplex[D](0, 0)
            inner = makeComplex[D](0, 0)
          for k in 0..<N:
            back = back + widened(v[n][i, k])*widened(w[n][k])*
              conj(widened(v[n][j, k]))
            inner = inner + conj(widened(v[n][k, i]))*widened(v[n][k, j])
          if i == j: inner = inner - makeComplex[D](1, 0)
          e2 = max(e2, sqrt(norm2(back - entry(r, i, j)).toDouble))
          e3 = max(e3, sqrt(norm2(inner).toDouble))
      var found = default(Vector[Real[D], 4])
      found[0] = makeReal[D](e0/size)
      found[1] = makeReal[D](e1/size)
      found[2] = makeReal[D](e2/size)
      found[3] = makeReal[D](e3)
      e[n] = found

  let errs = worst(l, errors)
  print name, " N=", N, " eigen: values ", errs[0], ", alone ", errs[1],
    ", reconstruction ", errs[2], ", orthonormality ", errs[3],
    "; tolerance ", tolerance
  expect(errs[0] <= tolerance, name & " " & $N & " eigenvalues")
  expect(errs[1] <= tolerance, name & " " & $N & " eigenvalues alone")
  expect(errs[2] <= tolerance, name & " " & $N & " h = V diag(λ) V†")
  expect(errs[3] <= tolerance, name & " " & $N & " V†V = 1")

proc checkSingular[E; N: static[int]](
  l: Lattice[RemixLanes];
  kind: int;
  name: string
) {.untyped.} =
  type R = typeof(norm2(default(E)))
  let
    complex = isComplex(E)
    tolerance = 30.0*float64(N)*epsilon(E)
  var
    a = l.newField(Matrix[E, N])
    s = l.newField(Vector[R, N])
    only = l.newField(Vector[R, N])
    u = l.newField(Matrix[E, N])
    v = l.newField(Matrix[E, N])
    errors = l.newField(Vector[Real[D], 5])
  fill(a, 7, 8, kind, false)
  let
    failed = vendorSingularValueDecomposition(u, s, v, a)
    alone = vendorSingularValues(only, a)
  expect(failed == 0, name & " " & $N & " decompositions failed: " & $failed)
  expect(alone == 0, name & " " & $N & " singular values failed: " & $alone)

  within Accelerator:
    let
      w = s.view(Read)
      o = only.view(Read)
      x = u.view(Read)
      y = v.view(Read)
    var e = errors.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        r = reflected(site, 7, 8, kind, N, complex, false)
        size = largest(site, kind, N, complex)
      var
        e0 = 0.0
        e1 = 0.0
        e2 = 0.0
        e3 = 0.0
        e4 = 0.0
      for k in 0..<N:
        let exact = diagonalAt(site, kind, N, k, complex)
        e0 = max(e0, sqrt(norm2(widened(w[n][k]) - exact).toDouble))
        e1 = max(e1, sqrt(norm2(widened(o[n][k]) - exact).toDouble))
      for i in 0..<N:
        for j in 0..<N:
          var
            back = makeComplex[D](0, 0)
            left = makeComplex[D](0, 0)
            right = makeComplex[D](0, 0)
          for k in 0..<N:
            back = back + widened(x[n][i, k])*widened(w[n][k])*
              conj(widened(y[n][j, k]))
            left = left + conj(widened(x[n][k, i]))*widened(x[n][k, j])
            right = right + conj(widened(y[n][k, i]))*widened(y[n][k, j])
          if i == j:
            left = left - makeComplex[D](1, 0)
            right = right - makeComplex[D](1, 0)
          e2 = max(e2, sqrt(norm2(back - entry(r, i, j)).toDouble))
          e3 = max(e3, sqrt(norm2(left).toDouble))
          e4 = max(e4, sqrt(norm2(right).toDouble))
      var found = default(Vector[Real[D], 5])
      found[0] = makeReal[D](e0/size)
      found[1] = makeReal[D](e1/size)
      found[2] = makeReal[D](e2/size)
      found[3] = makeReal[D](e3)
      found[4] = makeReal[D](e4)
      e[n] = found

  let errs = worst(l, errors)
  print name, " N=", N, " SVD: values ", errs[0], ", alone ", errs[1],
    ", reconstruction ", errs[2], ", U†U ", errs[3], ", V†V ", errs[4],
    "; tolerance ", tolerance
  expect(errs[0] <= tolerance, name & " " & $N & " singular values")
  expect(errs[1] <= tolerance, name & " " & $N & " singular values alone")
  expect(errs[2] <= tolerance, name & " " & $N & " a = U diag(s) V†")
  expect(errs[3] <= tolerance, name & " " & $N & " U†U = 1")
  expect(errs[4] <= tolerance, name & " " & $N & " V†V = 1")

proc checkBoth[E; N: static[int]](
  l: Lattice[RemixLanes];
  narrow: bool;
  name: string
) {.untyped.} =
  checkEigen[E, N](l, if narrow: NarrowSpectrum else: Spectrum, name)
  when vendorSupports(SingularValueDecompositions, N):
    checkSingular[E, N](l, if narrow: NarrowSingular else: Singular, name)
  else: print name, " N=", N, " SVD: not in the vendor's library"

proc run() =
  when not vendorLinalg:
    print "tvendoreigen: this build has no vendor linear algebra"
  else:
    let
      wide = newLattice([8, 8, 8, 8])
      narrow = newLattice([4, 4, 4, 4])
    checkBoth[Complex[D], 3](wide, false, "Complex[D]")
    checkBoth[Complex[S], 3](wide, false, "Complex[S]")
    checkBoth[Real[D], 3](wide, false, "Real[D]")
    checkBoth[Real[S], 3](wide, false, "Real[S]")
    checkBoth[Complex[H], 3](wide, true, "Complex[H]")
    checkBoth[Complex[D], 8](wide, false, "Complex[D]")
    checkBoth[Complex[S], 8](wide, false, "Complex[S]")
    checkBoth[Real[D], 8](wide, false, "Real[D]")
    checkBoth[Real[H], 8](narrow, true, "Real[H]")
    checkBoth[Complex[D], 24](narrow, false, "Complex[D]")
    checkBoth[Complex[D], 32](narrow, false, "Complex[D]")
    checkBoth[Complex[D], 33](narrow, false, "Complex[D]")
    checkBoth[Real[D], 48](narrow, false, "Real[D]")
    checkBoth[Real[S], 32](narrow, false, "Real[S]")
    checkBoth[Complex[D], 64](narrow, false, "Complex[D]")
    checkBoth[Real[D], 64](narrow, false, "Real[D]")
    require(tally.failed == 0, "tvendoreigen: some checks failed")
    print "tvendoreigen: eigensystems and singular value decompositions agree"

remix.init()
run()
remix.finalize()
