#[
file: tests/solvers/fixtures/conjugategradient.nim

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

## A conjugate gradient solver for the tests, and the operator mass² - Δ.
## Solvers are not part of QrEmiX yet.

import qremix

import std/math

type
  Laplacian* = object
    ## The operator mass² - Δ, with Δ the lattice Laplacian.
    stencil: StencilGeometry
    diagonal: float64

  Solution* = object
    ## What a solve did, and how close it came.
    iterations*: int
    converged*: bool
    residual*: float64 ## Relative to the source

func axis(mu, distance, rank: int): seq[int] =
  result = newSeq[int](rank)
  result[mu] = distance

proc newLaplacian*(l: Lattice[RemixLanes]; massSquared: float64): Laplacian =
  ## The operator massSquared - Δ on l, with periodic boundaries. Its stencil
  ## holds the 2·rank nearest neighbours.
  let
    rank = l.geometry.rank
    stencil = l.newStencil()

  for mu in 0..<rank:
    discard stencil.add(axis(mu, 1, rank))
    discard stencil.add(axis(mu, -1, rank))
  Laplacian(stencil: stencil, diagonal: massSquared + 2.0*float64(rank))

proc apply*[T](op: Laplacian; dst: var Field[T]; src: Field[T]) {.untyped.} =
  ## dst = (mass² - Δ) src, that is (mass² + 2·rank) src less the sum of src
  ## at the nearest neighbours. It exchanges the halo of src, so every rank
  ## calls it together.
  let
    grid = src.lattice
    diagonal = op.diagonal
    stencil = op.stencil
    count = stencil.points

  sequester Halo(stencil):
    src.exchange()

    within Accelerator:
      let
        x = src.view(Read)
        s = stencil.view(Read)
      var y = dst.view(WriteDiscard)

      parallel for n in grid.sites(Packed):
        var total = diagonal*x[n]
        for k in 0..<count: total = total - x[n -> s[k]]
        y[n] = total

proc iterate[F: LinearField; Op: FieldOperator[F]](
  x, r, p, ap: var F; b: F; op: Op; tolerance: float64; maxIterations: int
): Solution =
  scaled(x, 0.0, b)
  let size = norm2(b)
  var rho = size
  result = Solution()
  while rho > tolerance*tolerance*size and result.iterations < maxIterations:
    op.apply(ap, p)
    let alpha = rho/realInner(p, ap)
    addScaled(x, alpha, p)
    subtractScaled(r, alpha, ap)
    let next = norm2(r)
    scaleAdd(p, next/rho, r)
    rho = next
    inc result.iterations

  # Recompute the true residual after the iteration.
  op.apply(ap, x)
  copyField(r, b)
  subtractScaled(r, 1.0, ap)
  rho = norm2(r)
  result.residual = if size > 0.0: sqrt(rho/size) else: 0.0
  result.converged = result.residual <= 2.0*tolerance

proc solve*[Op, T](
  op: Op;
  x: var Field[T];
  b: Field[T];
  tolerance: float64 = 1.0e-10;
  maxIterations: int = 1000
): Solution {.untyped.} =
  ## Solve op x = b, starting from zero, for a Hermitian positive definite op
  ## with apply(op, dst, src). The iterations stop when |r|² <= tolerance²|b|²
  ## or after maxIterations. The residual reported is the true one,
  ## |b - op x|/|b|, and converged means it is at most 2·tolerance.
  var r {.copy.} = b
  var p {.copy.} = b
  var ap = b.newLike()
  iterate(x, r, p, ap, b, op, tolerance, maxIterations)
