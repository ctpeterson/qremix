#[
file: benchmarks/qex/algebra.nim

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

## Arithmetic on whole fields, with QEX.

import qex
import physics/qcdTypes
import bench

import std/volatile

proc norm(x: auto): float =
  var total = 0.0
  threads:
    let t = x.norm2
    threadMaster: total = t
  total

proc main() =
  let lo = lattice()
  var
    rng = newRNGField(lo, MRG32k3a, 1)
    x = lo.Real
    y = lo.Real
    z = lo.Real
    p = lo.ColorVector
    q = lo.ColorVector
    r = lo.ColorVector
    a = lo.ColorMatrix
    b = lo.ColorMatrix
    c = lo.ColorMatrix
    total: typeof(a.sum)
    shiftX = newShifter(p, 0, 1)
    shiftT = newShifter(p, 3, 1)
    number = 0.0

  threads:
    x.gaussian rng
    y.gaussian rng
    p.gaussian rng
    q.gaussian rng
    a.gaussian rng
    b.gaussian rng

  bench("real axpy"):
    threads: z := 0.75*x + y
  bench("real norm"): number = norm(x)
  bench("vector axpy"):
    threads: r := 0.75*p + q
  bench("vector norm"): number = norm(p)
  bench("vector inner product"):
    threads:
      let t = p.dot(q)
      threadMaster: number = t.re
  bench("matrix product"):
    threads: c := a*b
  bench("matrix vector"):
    threads: r := a*p
  bench("adjoint matrix vector"):
    threads: r := a.adj*p
  bench("matrix sum"):
    threads:
      let t = a.sum
      threadMaster: total := t
  bench("shift x"):
    threads: discard shiftX ^* p
  bench("shift t"):
    threads: discard shiftT ^* p

  # so that the compiler keeps the results
  var kept = total.norm2 + number
  volatileStore(addr kept, kept)

qexInit()
main()
qexFinalize()
