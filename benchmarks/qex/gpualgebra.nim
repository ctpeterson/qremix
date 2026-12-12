#[
file: benchmarks/qex/gpualgebra.nim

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

## Arithmetic on whole fields, on one GPU with QEX.

import gpu
import bench

proc axpy(z: auto; a: float; x, y: auto; n: int) =
  onGpu(n):
    for i in gpuRange(n):
      let s = Site(i)
      z[s] := a*x[s] + y[s]

proc product(z, x, y: auto; n: int) =
  onGpu(n):
    for i in gpuRange(n):
      let s = Site(i)
      z[s] := x[s]*y[s]

proc adjointProduct(z, x, y: auto; n: int) =
  onGpu(n):
    for i in gpuRange(n):
      let s = Site(i)
      z[s] := x[s].adj*y[s]

proc shift(z, x: auto; near: Near; mu, n: int) =
  onGpu(n):
    for i in gpuRange(n):
      let
        s = Site(i)
        next = near.ahead(mu, s)
      z[s] := x[next]

# Sums

# QEX would send two numbers at once between threads, which HIP cannot.
template atomic_type*(t: typedesc[array[2, float]]): typedesc = float

proc norm(x, sum: auto; n: int): float =
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let s = Site(i)
      part += x[s].norm2
    sum.reduce part
  sum.value

proc inner(x, y, sum: auto; n: int): float =
  onGpu(n):
    var part: array[2, float]
    for i in gpuRange(n):
      let
        s = Site(i)
        product = dot(x[s], y[s])
      part[0] += product.re
      part[1] += product.im
    sum.reduce part
  sum.value[0]

proc total(x, sum: auto; n: int): float =
  ## The sum of matrices, of which this is one number
  onGpu(n):
    var part: array[18, float]
    for i in gpuRange(n):
      let s = Site(i)
      for a in 0..<3:
        for b in 0..<3:
          part[6*a + 2*b] += x[s][a, b].re
          part[6*a + 2*b + 1] += x[s][a, b].im
    sum.reduce part
  sum.value[0]

proc main() =
  let
    lo = lattice()
    n = lo.nSites
  var
    rng = newRNGField(lo, MRG32k3a, 1)
    real = lo.Real
    vector = lo.ColorVector
    matrix = lo.ColorMatrix
    sum = newGpuSum[float](n)
    sum2 = newGpuSum[array[2, float]](n)
    sum18 = newGpuSum[array[18, float]](n)
    number = 0.0

  threads:
    real.gaussian rng
    vector.gaussian rng
    matrix.gaussian rng
  let
    near = lo.neighbours
    x = real.send
    z = real.send
    p = vector.send
    r = vector.send
    a = matrix.send
    c = matrix.send
  threads:
    real.gaussian rng
    vector.gaussian rng
    matrix.gaussian rng
  let
    y = real.send
    q = vector.send
    b = matrix.send

  bench("real axpy"): axpy(z, 0.75, x, y, n)
  bench("real norm"): number = norm(x, sum, n)
  bench("vector axpy"): axpy(r, 0.75, p, q, n)
  bench("vector norm"): number = norm(p, sum, n)
  bench("vector inner product"): number = inner(p, q, sum2, n)
  bench("matrix product"): product(c, a, b, n)
  bench("matrix vector"): product(r, a, p, n)
  bench("adjoint matrix vector"): adjointProduct(r, a, p, n)
  bench("matrix sum"): number = total(a, sum18, n)
  bench("shift x"): shift(r, p, near, 0, n)
  bench("shift t"): shift(r, p, near, 3, n)

qexInit()
main()
qexFinalize()
