#[
file: tests/linalg/tbasics.nim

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

## The products of basics.nim, a b, a† b and a b†, against products in double
## precision on the host, for N = 1 to 5 and 8, so that both the unrolled
## products (N ≤ 4) and the loops (N ≥ 5) are checked, for real and complex
## numbers in double and single precision, in Packed and Dense loops. Each
## error is relative to |a| |b|, and each tolerance a small multiple of N
## and the unit roundoff.

import qremix
import qremix/linalg/basics
import decompositionchecks

import std/math

type ProductsCheck = object

func partner[T; N: static[int]](
  a: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The second factor: aᵀ, which the host forms exactly too
  transpose(a)

func apply[T; N: static[int]](
  f: typedesc[ProductsCheck];
  x: Matrix[T, N]
): Vector[T, 3*N*N] {.untyped, acceleratorInline.} =
  let
    b = partner(x)
    p = productOf(x, b)
    q = adjointProductOf(x, b)
    r = productAdjointOf(x, b)

  result = default(Vector[T, 3*N*N])
  for i in 0..<N:
    for j in 0..<N:
      result[N*i + j] = p[i, j]
      result[N*N + N*i + j] = q[i, j]
      result[2*N*N + N*i + j] = r[i, j]

func errorOf[E; N, K: static[int]](
  f: typedesc[ProductsCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, K]
): float64 {.untyped.} =
  let
    a = widenedMatrix(x)
    b = widenedMatrix(partner(x))
    size = max(matrixSize(a)*matrixSize(b), 1e-300)

  result = 0.0
  for which in 0..<3:
    var error = 0.0

    for i in 0..<N:
      for j in 0..<N:
        var s = makeComplex[D](0.0, 0.0)

        for k in 0..<N:
          s = s +
            (if which == 0: a[i, k]*b[k, j]
             elif which == 1: conj(a[k, i])*b[k, j]
             else: a[i, k]*conj(b[j, k]))
        error += norm2(widened(y[which*N*N + N*i + j]) - s).toDouble
    result = max(result, sqrt(error)/size)

proc checkProducts[E; N: static[int]](
  l: Lattice[RemixLanes];
  name: string
) {.untyped.} =
  var x = l.newField(Matrix[E, N])
  within Host:
    var v = x.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      v[n] = direction(Matrix[E, N], l.globalLinear(n, UnsetParity), 1)
  report(name & ": productOf, adjointProductOf, productAdjointOf",
         checkSites(l, x, ProductsCheck, Vector[E, 3*N*N]),
         4.0*float64(N)*roundoff(E))

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkProducts[Complex[D], 1](l, "Complex[D], N = 1")
  checkProducts[Complex[D], 2](l, "Complex[D], N = 2")
  checkProducts[Complex[D], 3](l, "Complex[D], N = 3")
  checkProducts[Complex[D], 4](l, "Complex[D], N = 4")
  checkProducts[Complex[D], 5](l, "Complex[D], N = 5")
  checkProducts[Complex[D], 8](l, "Complex[D], N = 8")
  checkProducts[Real[D], 3](l, "Real[D], N = 3")
  checkProducts[Real[D], 8](l, "Real[D], N = 8")
  checkProducts[Complex[S], 3](l, "Complex[S], N = 3")
  checkProducts[Complex[S], 8](l, "Complex[S], N = 8")
  require(failures() == 0, "tbasics: some checks failed")
  print "tbasics: every check passed"

remix.init()
run()
remix.finalize()
