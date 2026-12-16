#[
file: tests/grid/algebra.nim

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

## Grid's matrix adjoint, trace, matrix-vector product, and Gram matrix
## slice sums.

import qremix

type
  M = Matrix[Complex[D], 2]
  V = Vector[Complex[D], 2]

proc run() =
  let grid = newLattice([16, 8], mpi = [worldSize(), 1], simd = [2, 2])
  var
    a = grid.newField(M)
    v = grid.newField(V)
    h = grid.newField(M)
    gram = grid.newField(M)
    product = grid.newField(V)
    traces = grid.newField(Complex[D])
    samples = newSeq[float64](14*grid.globalSites)

  within Accelerator:
    var
      ma = a.view(WriteDiscard)
      ve = v.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      let x = grid.globalCoords(n, UnsetParity)
      var
        m = default(M)
        w = default(V)

      for r in 0..<2:
        w[r] = makeComplex[D](
          float64((2*x[0] + x[1] + r) mod 7 - 2),
          float64((x[0] + x[1] + 3*r) mod 9 - 4)
        )
        for c in 0..<2:
          m[r, c] = makeComplex[D](
            float64((x[0] + 2*x[1] + 5*r + c) mod 13 - 6),
            float64((3*x[0] + x[1] + r + 2*c) mod 11 - 5)
          )

      ma[n] = m
      ve[n] = w

  within Accelerator:
    let
      ma = a.view(Read)
      ve = v.view(Read)
    var
      ha = h.view(WriteDiscard)
      gr = gram.view(WriteDiscard)
      pr = product.view(WriteDiscard)
      tr = traces.view(WriteDiscard)

    parallel for n in grid.sites(Packed):
      let
        m = ma[n]
        herm = adj(m)

      ha[n] = herm
      gr[n] = herm*m
      pr[n] = herm*ve[n]
      tr[n] = trace(m)

  within Host:
    let
      ha = h.view(Read)
      pr = product.view(Read)
      tr = traces.view(Read)

    for n in grid.sites(Dense):
      let base = 14*grid.globalLinear(n, UnsetParity)

      for r in 0..<2:
        for c in 0..<2:
          let e = ha[n][r, c]
          samples[base + 4*r + 2*c] = e.re
          samples[base + 4*r + 2*c + 1] = e.im
        samples[base + 8 + 2*r] = pr[n][r].re
        samples[base + 9 + 2*r] = pr[n][r].im

      samples[base + 12] = tr[n].re
      samples[base + 13] = tr[n].im

  globalSumInPlace(samples)
  for axis in 0..1:
    let planes = sliceSum(gram, axis)

    for plane in planes:
      for r in 0..<2:
        for c in 0..<2:
          samples.add(plane[r, c].re)
          samples.add(plane[r, c].im)

  for i in 0..<samples.len: print "sample ", i, " ", samples[i]

remix.init()
run()
remix.finalize()
