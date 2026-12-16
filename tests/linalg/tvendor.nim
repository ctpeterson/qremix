#[
file: tests/linalg/tvendor.nim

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

## The vendor's products, inverses, solutions and determinants on fields of
## matrices against the exact references of vendorcases.nim, for N = 3, 8, 32
## and 64, real and complex numbers, and half, single and double precision.
## Every seventh site holds a singular matrix, which the inverse and the
## solution have to count on all ranks, and whose determinant is zero. A build
## for the CPU has no vendor routines, and only says so.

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

func operand(
  r: Reflected;
  form: MatrixForm;
  i, j, n: int;
  zero: bool
): Complex[D] {.acceleratorInline.} =
  ## Entry i, j of form(a), for a = r with a zero last column if zero
  let
    row = if form == Plain: i else: j
    column = if form == Plain: j else: i
    value =
      if zero and column == n - 1: makeComplex[D](0, 0)
      else: entry(r, row, column)
  if form == Adjoined: conj(value) else: value

proc checkProduct[E; N: static[int]](
  l: Lattice[RemixLanes];
  formA, formB: MatrixForm;
  tolerance: float64
): float64 {.untyped.} =
  let complex = isComplex(E)
  var
    a = l.newField(Matrix[E, N])
    b = l.newField(Matrix[E, N])
    c = l.newField(Matrix[E, N])
  fill(a, 1, 2, Phases, true)
  fill(b, 3, 4, Phases, false)
  vendorProduct(c, a, b, formA, formB)

  within Accelerator:
    let z = c.view(Read)
    var worst: float64
    worst.reduce(max) for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        ra = reflected(site, 1, 2, Phases, N, complex, false)
        rb = reflected(site, 3, 4, Phases, N, complex, false)
        zero = singularAt(site)
      var error = 0.0
      for i in 0..<N:
        for j in 0..<N:
          var sum = makeComplex[D](0, 0)
          for k in 0..<N:
            sum = sum + operand(ra, formA, i, k, N, zero)*
              operand(rb, formB, k, j, N, false)
          error = max(error, norm2(widened(z[n][i, j]) - sum).toDouble)
      return error
    result = sqrt(worst)
  expect(
    result <= tolerance,
    $N & " product " & $formA & " " & $formB & ": " & $result
  )

proc checkInverse[E; N: static[int]](
  l: Lattice[RemixLanes];
  tolerance: float64
): array[5, float64] {.untyped.} =
  let complex = isComplex(E)
  var
    a = l.newField(Matrix[E, N])
    r = l.newField(Matrix[E, N])
    d = l.newField(E)
    b = l.newField(Vector[E, N])
    x = l.newField(Vector[E, N])
    m = l.newField(Matrix[E, N])
    y = l.newField(Matrix[E, N])
  fill(a, 1, 2, Phases, true)
  fill(b, 5)
  fill(m, 3, 4, Phases, false)
  let
    singular = l.singularSites
    inverses = vendorInverse(r, a)
    solutions = vendorSolve(x, a, b)
    matrices = vendorSolve(y, a, m)
  vendorDeterminant(d, a)
  expect(inverses == singular, $N & " singular inverses: " & $inverses)
  expect(solutions == singular, $N & " singular solutions: " & $solutions)
  expect(matrices == singular, $N & " singular matrix solutions")

  var errors = l.newField(Vector[Real[D], 5])
  within Accelerator:
    let
      p = r.view(Read)
      q = x.view(Read)
      s = y.view(Read)
      t = d.view(Read)
    var e = errors.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var found = default(Vector[Real[D], 5])
      if singularAt(site): found[4] = norm2(widened(t[n]))
      else:
        let
          inverted = reflected(site, 1, 2, Phases, N, complex, true)
          rm = reflected(site, 3, 4, Phases, N, complex, false)
          exact = determinantAt(site, Phases, N, complex)
        var
          e0 = 0.0
          e1 = 0.0
          e2 = 0.0
        for i in 0..<N:
          var sum = makeComplex[D](0, 0)
          for j in 0..<N:
            let w = entry(inverted, i, j)
            e0 = max(e0, norm2(widened(p[n][i, j]) - w).toDouble)
            sum = sum + w*vectorEntry(site, 5, j, complex)
            var product = makeComplex[D](0, 0)
            for k in 0..<N:
              product = product + entry(inverted, i, k)*entry(rm, k, j)
            e2 = max(e2, norm2(widened(s[n][i, j]) - product).toDouble)
          e1 = max(e1, norm2(widened(q[n][i]) - sum).toDouble)
        found[0] = makeReal[D](e0)
        found[1] = makeReal[D](e1)
        found[2] = makeReal[D](e2)
        found[3] = norm2(widened(t[n]) - exact)/norm2(exact)
      e[n] = found

  var worst = default(array[5, float64])
  for k in 0..<5:
    within Accelerator:
      let e = errors.view(Read)
      worst[k].reduce(max) for n in l.sites(Dense): return e[n][k]
      worst[k] = sqrt(worst[k])
  expect(worst[0] <= tolerance, $N & " inverse: " & $worst[0])
  expect(worst[1] <= tolerance, $N & " solution: " & $worst[1])
  expect(worst[2] <= tolerance, $N & " matrix solution: " & $worst[2])
  expect(worst[3] <= tolerance, $N & " determinant: " & $worst[3])
  expect(worst[4] == 0, $N & " singular determinant: " & $worst[4])
  result = worst

proc checkAll[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  ## Errors of a few tens of roundings of numbers up to about N are allowed.
  let
    tolerance = 30.0*float64(N)*epsilon(E)
    products = max(
      checkProduct[E, N](l, Plain, Plain, tolerance),
      max(
        checkProduct[E, N](l, Adjoined, Plain, tolerance),
        checkProduct[E, N](l, Plain, Transposed, tolerance)
      )
    )
    others = checkInverse[E, N](l, tolerance)
  print name, " N=", N, ": product ", products, ", inverse ", others[0],
    ", solution ", others[1], ", matrix solution ", others[2],
    ", determinant ", others[3], " (relative); tolerance ", tolerance

proc run() =
  when not vendorLinalg:
    print "tvendor: this build has no vendor linear algebra"
  else:
    let
      wide = newLattice([8, 8, 8, 8])
      narrow = newLattice([4, 4, 4, 4])
    checkAll[Complex[D], 3](wide, "Complex[D]")
    checkAll[Complex[S], 3](wide, "Complex[S]")
    checkAll[Real[D], 3](wide, "Real[D]")
    checkAll[Real[S], 3](wide, "Real[S]")
    checkAll[Complex[H], 3](wide, "Complex[H]")
    checkAll[Complex[D], 8](wide, "Complex[D]")
    checkAll[Complex[S], 8](wide, "Complex[S]")
    checkAll[Real[D], 8](wide, "Real[D]")
    checkAll[Real[S], 8](wide, "Real[S]")
    checkAll[Real[H], 8](narrow, "Real[H]")
    checkAll[Complex[D], 32](narrow, "Complex[D]")
    checkAll[Complex[S], 32](narrow, "Complex[S]")
    checkAll[Real[D], 32](narrow, "Real[D]")
    checkAll[Complex[D], 64](narrow, "Complex[D]")
    checkAll[Real[S], 64](narrow, "Real[S]")
    require(tally.failed == 0, "tvendor: some checks failed")
    print "tvendor: products, inverses, solutions and determinants agree"

remix.init()
run()
remix.finalize()
