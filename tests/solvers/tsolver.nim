#[
file: tests/solvers/tsolver.nim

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

## Check the shifted Laplacian and conjugate-gradient solution.

## Solve a linear system with stencils, whole-field expressions and reductions.

import qremix
import fixtures/conjugategradient

import std/assertions

type Diagonal = object
  coefficient: Real[D]

proc apply(op: Diagonal; dst: var Field[Real[D]]; src: Field[Real[D]]) =
  let c = op.coefficient
  within Accelerator: dst = c*src

proc main() =
  let
    grid = newLattice([16, 8], simd = [2, 2])
    op = grid.newLaplacian(2.0)
  var
    exact = grid.newField(Real[D])
    source = grid.newField(Real[D])
    result = grid.newField(Real[D])

  within Host:
    var v = exact.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      let x = grid.globalCoords(n, UnsetParity)

      v[n] = makeReal[D]((3*x[0] + x[1]*x[0] + 2*x[1]) mod 19 - 9)

  # Check the operator against an independently indexed scalar stencil.
  op.apply(source, exact)
  within Host:
    let b = source.view(Read)

    for n in grid.sites(Dense):
      let x = grid.globalCoords(n, UnsetParity)
      var y = 0.0

      for d in -1..3:
        let factor = if d < 0: 6.0 else: -1.0
        var
          a = x[0]
          c = x[1]

        if d == 0: a = (a + 1) mod 16
        if d == 1: a = (a + 15) mod 16
        if d == 2: c = (c + 1) mod 8
        if d == 3: c = (c + 7) mod 8
        y += factor*float64((3*a + c*a + 2*c) mod 19 - 9)
      assert b[n] == makeReal[D](y)

  let solution = op.solve(result, source)
  assert solution.converged and solution.iterations > 0
  within Accelerator:
    let delta = result - exact

    assert norm2(delta) < 1.0e-16*norm2(exact)

  # An operator with one eigenvalue takes one iteration.
  let diagonal = Diagonal(coefficient: makeReal[D](2))
  var x = exact.newLike()

  let solved = diagonal.solve(x, exact)
  assert solved.converged and solved.iterations == 1 and solved.residual == 0.0

  let capped = op.solve(x, source, maxIterations = 1)
  assert not capped.converged and capped.iterations == 1

  var zero = source.newLike()

  zero.fill(makeReal[D](0))
  let trivial = op.solve(result, zero)
  assert trivial.converged and trivial.iterations == 0 and norm2(result) == 0.0

remix.init()
main()
remix.finalize()
