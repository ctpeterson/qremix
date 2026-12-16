#[
file: tests/linalg/tvendornested.nim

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

## The vendor procedures on fields of K matrices at each site, as in gauge
## fields, against the exact references of vendorcases.nim. Matrix 1 of
## every seventh site is singular. A build for the CPU has no vendor
## routines, and only says so.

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

proc check[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  type
    M = Vector[Matrix[E, N], K]
    R = typeof(norm2(default(E)))
  let
    complex = isComplex(E)
    tolerance = 30.0*float64(N)*epsilon(E)
    singular = l.singularSites
  var
    a = l.newField(M)
    b = l.newField(M)
    c = l.newField(M)
    adjoined = l.newField(M)
    r = l.newField(M)
    x = l.newField(Vector[Vector[E, N], K])
    y = l.newField(M)
    w = l.newField(Vector[Vector[E, N], K])
    d = l.newField(Vector[E, K])
    h = l.newField(M)
    values = l.newField(Vector[Vector[R, N], K])
    vectors = l.newField(M)
    g = l.newField(M)
    s = l.newField(Vector[Vector[R, N], K])
    u = l.newField(M)
    v = l.newField(M)
    errors = l.newField(Vector[Real[D], 9])
  fill(a, 20, 21, Phases, true)
  fill(b, 40, 41, Phases, false)
  fill(w, 60)
  fill(h, 70, 70, Spectrum, false)
  fill(g, 80, 81, Singular, false)
  vendorProduct(c, a, b)
  vendorProduct(adjoined, a, b, Adjoined, Plain)
  vendorDeterminant(d, a)
  let
    inverses = vendorInverse(r, a)
    solutions = vendorSolve(x, a, w)
    matrices = vendorSolve(y, a, b)
    eigen = vendorEigensystem(values, vectors, h)
    decompositions = vendorSingularValueDecomposition(u, s, v, g)
  expect(inverses == singular, name & " singular inverses: " & $inverses)
  expect(solutions == singular, name & " singular solutions: " & $solutions)
  expect(matrices == singular, name & " singular matrix solutions")
  expect(eigen == 0, name & " eigensystems failed: " & $eigen)
  expect(decompositions == 0, name & " decompositions failed")

  within Accelerator:
    let
      pc = c.view(Read)
      pa = adjoined.view(Read)
      pr = r.view(Read)
      px = x.view(Read)
      py = y.view(Read)
      pd = d.view(Read)
      pw = values.view(Read)
      pv = vectors.view(Read)
      ps = s.view(Read)
      pu = u.view(Read)
      pq = v.view(Read)
    var e = errors.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var found = default(Vector[Real[D], 9])
      for k in 0..<K:
        let
          zero = singularAt(site) and k == 1
          ra = reflected(site, 20 + 2*k, 21 + 2*k, Phases, N, complex, false)
          ri = reflected(site, 20 + 2*k, 21 + 2*k, Phases, N, complex, true)
          rb = reflected(site, 40 + 2*k, 41 + 2*k, Phases, N, complex, false)
          rh = reflected(site, 70 + 2*k, 70 + 2*k, Spectrum, N, complex, false)
          rg = reflected(site, 80 + 2*k, 81 + 2*k, Singular, N, complex, false)
          mc = pc[n][k]
          ma = pa[n][k]
          mr = pr[n][k]
          vx = px[n][k]
          my = py[n][k]
          lw = pw[n][k]
          mv = pv[n][k]
          ls = ps[n][k]
          mu = pu[n][k]
          mq = pq[n][k]
          eigenSize = largest(site, Spectrum, N, complex)
          singularSize = largest(site, Singular, N, complex)
        var
          e = default(array[9, float64])
        for i in 0..<N:
          var sum = makeComplex[D](0, 0)
          for j in 0..<N:
            var
              plain = makeComplex[D](0, 0)
              left = makeComplex[D](0, 0)
              solution = makeComplex[D](0, 0)
              spectral = makeComplex[D](0, 0)
              decomposed = makeComplex[D](0, 0)
            for m in 0..<N:
              let
                aim = if zero and m == N - 1: makeComplex[D](0, 0)
                  else: entry(ra, i, m)
                ami = if zero and i == N - 1: makeComplex[D](0, 0)
                  else: entry(ra, m, i)
              plain = plain + aim*entry(rb, m, j)
              left = left + conj(ami)*entry(rb, m, j)
              solution = solution + entry(ri, i, m)*entry(rb, m, j)
              spectral = spectral + widened(mv[i, m])*widened(lw[m])*
                conj(widened(mv[j, m]))
              decomposed = decomposed + widened(mu[i, m])*widened(ls[m])*
                conj(widened(mq[j, m]))
            e[0] = max(e[0], distance(widened(mc[i, j]), plain).toDouble)
            e[1] = max(e[1], distance(widened(ma[i, j]), left).toDouble)
            e[6] = max(
              e[6], distance(spectral, entry(rh, i, j)).toDouble/eigenSize
            )
            e[7] = max(
              e[7], distance(decomposed, entry(rg, i, j)).toDouble/singularSize
            )
            if not zero:
              e[2] = max(e[2],
                distance(widened(mr[i, j]), entry(ri, i, j)).toDouble)
              e[4] = max(e[4], distance(widened(my[i, j]), solution).toDouble)
              sum = sum + entry(ri, i, j)*vectorEntry(site, 60 + k, j, complex)
          if not zero: e[3] = max(e[3], distance(widened(vx[i]), sum).toDouble)
          e[8] = max(
            e[8],
            distance(widened(lw[i]),
              diagonalAt(site, Spectrum, N, i, complex)).toDouble/
              eigenSize
          )
          e[8] = max(
            e[8],
            distance(widened(ls[i]),
              diagonalAt(site, Singular, N, i, complex)).toDouble/
              singularSize
          )
        let determinant = widened(pd[n][k])
        if zero: e[5] = sqrt(norm2(determinant).toDouble)
        else:
          let exact = determinantAt(site, Phases, N, complex)
          e[5] = distance(determinant, exact).toDouble/
                 sqrt(norm2(exact).toDouble)
        for q in 0..<9: found[q] = makeReal[D](max(found[q].toDouble, e[q]))
      e[n] = found

  var worst = default(array[9, float64])
  for q in 0..<9:
    within Accelerator:
      let e = errors.view(Read)
      worst[q].reduce(max) for n in l.sites(Dense): return e[n][q]
  print name, " N=", N, " K=", K, ": product ", worst[0], ", adjoint product ",
    worst[1], ", inverse ", worst[2], ", solution ", worst[3],
    ", matrix solution ", worst[4], ", determinant ", worst[5],
    ", eigensystem ", worst[6], ", SVD ", worst[7], ", spectra ", worst[8],
    "; tolerance ", tolerance
  for q in 0..<9:
    expect(worst[q] <= tolerance, name & " error " & $q & ": " & $worst[q])

proc run() =
  when not vendorLinalg:
    print "tvendornested: this build has no vendor linear algebra"
  else:
    let l = newLattice([8, 8, 8, 8])
    check[Complex[D], 3](l, "Complex[D]")
    check[Real[S], 3](l, "Real[S]")
    check[Complex[S], 8](l, "Complex[S]")
    require(tally.failed == 0, "tvendornested: some checks failed")
    print "tvendornested: fields of vectors of matrices agree"

remix.init()
run()
remix.finalize()
