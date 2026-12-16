#[
file: benchmarks/qremix/algebra.nim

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

## Arithmetic on whole fields.

import qremix
import bench

type
  Su3 = Matrix[Complex[D], nc]
  Color = Vector[Complex[D], nc]

proc main() =
  let l = lattice()
  var
    rng = l.newRNGField(Philox4x64, 1'u64)
    x = l.newField(Real[D])
    y = l.newField(Real[D])
    z = l.newField(Real[D])
    p = l.newField(Color)
    q = l.newField(Color)
    r = l.newField(Color)
    a = l.newField(Su3)
    b = l.newField(Su3)
    c = l.newField(Su3)
    number = 0.0
    product = makeComplex[D](0)
    total = default(Su3)

  rng.gaussian(x)
  rng.gaussian(y)
  rng.gaussian(p)
  rng.gaussian(q)
  rng.gaussian(a)
  rng.gaussian(b)

  bench("real axpy"):
    within Accelerator: z = 0.75*x + y
  bench("real norm"): number = norm2(x)
  bench("vector axpy"):
    within Accelerator: r = 0.75*p + q
  bench("vector norm"): number = norm2(p)
  bench("vector inner product"): product = innerProduct(p, q)
  bench("matrix product"):
    within Accelerator: c = a*b
  bench("matrix vector"):
    within Accelerator: r = a*p
  bench("adjoint matrix vector"):
    within Accelerator: r = adj(a)*p
  bench("matrix sum"): total = sum(a)
  bench("time slices"): discard sliceSum(p, 3)
  bench("shift x"): r = Cshift(p, 0, 1)
  bench("shift t"): r = Cshift(p, 3, 1)

remix.init()
main()
remix.finalize()
