#[
file: src/qremix/field/linearops.nim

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

## In-place operations for checked solvers.
import qremix/backend/execution
import qremix/backend/target
import expressions
import reductions
import transfers

type
  LinearField* = concept
    proc scaled(dest: var Self; k: float64; x: Self)
    proc copyField(dest: var Self; x: Self)
    proc norm2(x: Self): float64
    proc realInner(x, y: Self): float64
    proc addScaled(dest: var Self; k: float64; y: Self)
    proc scaleAdd(dest: var Self; k: float64; x: Self)
    proc subtractScaled(dest: var Self; k: float64; y: Self)
  FieldOperator*[F] = concept
    proc apply(o: Self; dest: var F; src: F)

proc scaled*[T](
  dest: var Field[T]; k: float64; x: Field[T]
) {.untyped, inline.} =
  within Accelerator: dest = k*x

proc addScaled*[T](
  dest: var Field[T]; k: float64; y: Field[T]
) {.untyped, inline.} =
  within Accelerator: dest = dest + k*y

proc subtractScaled*[T](
  dest: var Field[T]; k: float64; y: Field[T]
) {.untyped, inline.} =
  within Accelerator: dest = dest - k*y

proc scaleAdd*[T](
  dest: var Field[T]; k: float64; x: Field[T]
) {.untyped, inline.} =
  within Accelerator: dest = x + k*dest

proc realInner*[T](a, b: Field[T]): float64 {.untyped, inline.} =
  within Accelerator:
    let dot = innerProduct(a, b)
    when dot is float64: result = dot
    else: result = dot.re

when remixBackend == "hip":
  proc realInner*[N: static[int]](
    a, b: Field[Vector[Complex[D], N]]
  ): float64 {.untyped, inline.} =
    # Keep the reduction real. Round the first real product before adding
    # the imaginary product, independent of the compiler's contraction order.
    let l = a.lattice
    within Accelerator:
      let
        v = a.view(Read)
        w = b.view(Read)
      result.reduce for n in l.sites(Packed):
        let
          x = v[n]
          y = w[n]
        var r = fma(x[0].im, y[0].im, x[0].re*y[0].re)
        for i in 1..<N:
          r = fma(x[i].re, y[i].re, r)
          r = fma(x[i].im, y[i].im, r)
        return r
