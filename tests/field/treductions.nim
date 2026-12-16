#[
file: tests/field/treductions.nim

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

## Check lattice reductions for scalar and tensor fields.

import qremix

import std/assertions

proc main() =
  let
    grid = newLattice(
      [16, 8*worldSize()],
      mpi = [1, worldSize()],
      simd = [2, 2]
    )
    cb = grid.newCheckerboardLattice()
  var
    f = grid.newField(Complex[S])
    e = cb.newField(Complex[S], layout = Lexicographic)
    b = grid.newField(Complex[S])

  b.fill(makeComplex[S](0.0))
  within Accelerator:
    var v = f.view(WriteDiscard)

    parallel for i in grid.sites(Dense):
      let k = float64(grid.globalLinear(i, UnsetParity) mod 4)

      v[i] = makeComplex[S](k, 1.0)
  within Accelerator:
    pickCheckerboard(Even, e, f)
    setCheckerboard(b, e)
    pickCheckerboard(Odd, e, f)
    setCheckerboard(b, e)
    let
      g = convertLayout(b, Lexicographic)
      count = float64(grid.globalSites)
      z = sum(g)

    assert z.re == 1.5*count and z.im == count

    let dot = innerProduct(f, g)
    assert dot.re == 4.5*count and dot.im == 0.0
    assert norm2(g) == 4.5*count
  within Host:
    let x = b.view(Read)

    for i in grid.sites(Dense):
      assert x[i] == makeComplex[S](
        float64(grid.globalLinear(i, UnsetParity) mod 4),
        1.0
      )

remix.init()
main()
remix.finalize()
