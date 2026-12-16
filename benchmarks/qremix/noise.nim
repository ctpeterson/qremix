#[
file: benchmarks/qremix/noise.nim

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

## Random numbers.

import qremix
import bench
import gauge

proc main() =
  let l = lattice()
  var
    rng = l.newRNGField(Philox4x64, 1'u64)
    x = l.newField(Real[D])
    v = l.newField(Vector[Complex[D], nc])
    p = l.newGauge()

  bench("real noise"): rng.gaussian(x)
  bench("vector noise"): rng.gaussian(v)
  bench("momenta"):
    rng.gaussian(p)
    within Accelerator:
      var y = p.view(Write)

      parallel for n in l.sites(Packed):
        for mu in 0..<4: y[n][mu] = algebra(value(y[n][mu]))

remix.init()
main()
remix.finalize()
