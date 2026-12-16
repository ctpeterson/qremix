#[
file: tests/linalg/tvendortags.nim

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

## The vendor procedures on fields of matrices of a Lie group. A product or an
## inverse of unitary (orthogonal) matrices into a field of the group keeps
## its tag; with a General output, or with a General operand, it is General.
## The matrices are R(u) diag(d) R(w) with |dₖ| = 1, from vendorcases.nim. A
## build for the CPU has no vendor routines, and only says so.

import qremix
import qremix/linalg/vendor
import vendorcases

import std/math

const K = 4

type Tally = ref object
  failed: int

let tally = Tally(failed: 0)

proc expect(ok: bool; what: string) =
  if not ok:
    print "FAILED: ", what
    inc tally.failed

proc distance(x: Complex[D]; y: Complex[D]): float64 {.acceleratorInline.} =
  sqrt(norm2(x - y).toDouble)

proc check[M; E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  ## M is the type of the group's matrices, TaggedMatrix[E, N, G].
  let
    complex = isComplex(E)
    tolerance = 30.0*float64(N)*epsilon(E)
  var
    a = l.newField(M)
    b = l.newField(M)
    plain = l.newField(Matrix[E, N])
    kept = l.newField(M)
    general = l.newField(Matrix[E, N])
    mixed = l.newField(Matrix[E, N])
    inverse = l.newField(M)
    generalInverse = l.newField(Matrix[E, N])
    d = l.newField(E)
    s = l.newField(Vector[typeof(norm2(default(E))), N])
    gauge = l.newField(Vector[M, K])
    gaugeProduct = l.newField(Vector[M, K])
    errors = l.newField(Vector[Real[D], 7])
  fill(a, 1, 2, UnitPhases, false)
  fill(b, 3, 4, UnitPhases, false)
  fill(plain, 3, 4, UnitPhases, false)
  fill(gauge, 10, 11, UnitPhases, false)
  vendorProduct(kept, a, b, Plain, Adjoined)
  vendorProduct(general, a, b)
  vendorProduct(mixed, a, plain)
  vendorDeterminant(d, a)
  vendorProduct(gaugeProduct, gauge, gauge, Adjoined, Plain)
  let
    singular = vendorInverse(inverse, a)
    generalSingular = vendorInverse(generalInverse, a)
    failed = vendorSingularValues(s, a)
  expect(singular == 0, name & " inverses failed")
  expect(generalSingular == 0, name & " general inverses failed")
  expect(failed == 0, name & " singular values failed")

  within Accelerator:
    let
      pk = kept.view(Read)
      pg = general.view(Read)
      pm = mixed.view(Read)
      pi = inverse.view(Read)
      pj = generalInverse.view(Read)
      pd = d.view(Read)
      ps = s.view(Read)
      pq = gaugeProduct.view(Read)
    var e = errors.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        ra = reflected(site, 1, 2, UnitPhases, N, complex, false)
        ri = reflected(site, 1, 2, UnitPhases, N, complex, true)
        rb = reflected(site, 3, 4, UnitPhases, N, complex, false)
        exact = determinantAt(site, UnitPhases, N, complex)
      var found = default(Vector[Real[D], 7])
      var
        e0 = 0.0
        e1 = 0.0
        e2 = 0.0
        e3 = 0.0
        e5 = 0.0
        e6 = 0.0
      for i in 0..<N:
        e5 = max(e5, abs(widened(ps[n][i]).re - 1))
        for j in 0..<N:
          var
            adjoined = makeComplex[D](0, 0)
            product = makeComplex[D](0, 0)
          for m in 0..<N:
            adjoined = adjoined + entry(ra, i, m)*conj(entry(rb, j, m))
            product = product + entry(ra, i, m)*entry(rb, m, j)
          e0 = max(e0, distance(widened(pk[n][i, j]), adjoined))
          e1 = max(e1, distance(widened(pg[n][i, j]), product))
          e1 = max(e1, distance(widened(pm[n][i, j]), product))
          e2 = max(e2, distance(widened(pi[n][i, j]), entry(ri, i, j)))
          e2 = max(e2, distance(widened(pj[n][i, j]), entry(ri, i, j)))
      for k in 0..<K:
        let
          rk = reflected(
            site, 10 + 2*k, 11 + 2*k, UnitPhases, N, complex, false
          )
          q = pq[n][k]
        for i in 0..<N:
          for j in 0..<N:
            var product = makeComplex[D](0, 0)
            for m in 0..<N:
              product = product + conj(entry(rk, m, i))*entry(rk, m, j)
            e6 = max(e6, distance(widened(q[i, j]), product))
      e3 = distance(widened(pd[n]), exact)
      found[0] = makeReal[D](e0)
      found[1] = makeReal[D](e1)
      found[2] = makeReal[D](e2)
      found[3] = makeReal[D](e3)
      found[5] = makeReal[D](e5)
      found[6] = makeReal[D](e6)
      e[n] = found

  var worst = default(array[7, float64])
  for q in 0..<7:
    within Accelerator:
      let e = errors.view(Read)
      worst[q].reduce(max) for n in l.sites(Dense): return e[n][q]
  print name, " N=", N, ": kept product ", worst[0], ", general products ",
    worst[1], ", inverses ", worst[2], ", determinant ", worst[3],
    ", singular values ", worst[5], ", gauge u†u ", worst[6], "; tolerance ",
    tolerance
  for q in 0..<7:
    expect(worst[q] <= tolerance, name & " error " & $q & ": " & $worst[q])

proc run() =
  when not vendorLinalg:
    print "tvendortags: this build has no vendor linear algebra"
  else:
    let l = newLattice([8, 8, 8, 8])
    check[UnitaryMatrix[D, 3], Complex[D], 3](l, "UnitaryMatrix[D, 3]")
    check[SpecialUnitaryMatrixIn[S, 8, Adjoint], Complex[S], 8](
      l, "SpecialUnitaryMatrixIn[S, 8, Adjoint]"
    )
    check[OrthogonalMatrix[D, 4], Real[D], 4](l, "OrthogonalMatrix[D, 4]")
    require(tally.failed == 0, "tvendortags: some checks failed")
    print "tvendortags: tagged fields agree"

remix.init()
run()
remix.finalize()
