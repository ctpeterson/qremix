#[
file: src/qremix/solvers/conjugateGradient.nim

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

## A periodic shifted Laplacian and conjugate gradient for Hermitian positive
## definite operators. Applications may supply an ordinary
## apply(op, y, x, target).

import qremix/field/expressions
import qremix/field/reductions
import qremix/field/transfers

type
  ShiftedLaplacian* = object
    stencil: StencilGeometry
    identity: int
    diagonal: float64

  CgResult* = object
    iterations*: int
    converged*: bool
    residualNorm2*, rhsNorm2*: float64

proc newShiftedLaplacian*(
  l: Lattice[RemixLanes];
  massSquared: float64
): ShiftedLaplacian =
  let g = l.geometry

  require(g.checker < 0, "full-lattice Laplacian requires a full lattice")
  require(
    massSquared > 0.0,
    "the shifted Laplacian requires a positive mass squared"
  )

  let stencil = l.newStencil()
  for d in 0..<g.rank:
    var offset = newSeq[int](g.rank)
    offset[d] = 1
    discard stencil.add(offset)
    offset[d] = -1
    discard stencil.add(offset)
  finishStencil(stencil)

  ShiftedLaplacian(
    stencil: stencil,
    identity: g.identity,
    diagonal: massSquared + 2.0*float64(g.rank)
  )

proc applyDistinct[T](
  op: ShiftedLaplacian;
  dst: var Field[T];
  src: Field[T];
  target: Location
) {.untyped.} =
  let
    grid = src.lattice
    diagonal = when T is float32: float32(op.diagonal) else: op.diagonal
    stencil = op.stencil
    count = stencil.points
    packed = src.fieldLayout == AoSoA and dst.fieldLayout == AoSoA

  sequester Halo(stencil):
    exchange(src)
    atLocation(target):
      let p = src.view(Read)
      let s = stencil.view(Read)
      var d = dst.view(WriteDiscard)
      remixPointLoop(true, packed, grid, n):
        var sum = diagonal*p[n]
        for k in 0..<count:
          sum = sum - p[n -> s[k]]
        d[n] = sum

proc apply*[T](
  op: ShiftedLaplacian;
  dst: var Field[T];
  src: Field[T];
  target: Location = Accelerator
) {.untyped.} =
  let grid = src.lattice

  require(
    grid.geometry.identity == op.identity and
      dst.lattice.geometry.identity == op.identity,
    "Laplacian fields must belong to the operator lattice"
  )

  if sameStorage(dst, src):
    # Each neighbor reads the input as it was before this application.
    var temp = src.newLike()
    op.applyDistinct(temp, src, target)
    atLocation(target): copyField(dst, temp)
  else:
    op.applyDistinct(dst, src, target)

proc applyAdjoint*[T](
  op: ShiftedLaplacian;
  dst: var Field[T];
  src: Field[T];
  target: Location = Accelerator
) {.untyped.} =
  apply(op, dst, src, target)

func realPart(x: float64): float64 = x

func realPart(x: Complex[D]): float64 = x.re

proc conjugateGradient*[Op, T](
  op: Op;
  x: var Field[T];
  b: Field[T];
  tolerance: float64 = 1.0e-10;
  maxIterations: int = 1000;
  target: Location = Accelerator
): CgResult {.untyped.} =
  ## The stopping test uses ||b-Ax||² <= tolerance² ||b||². An initialized
  ## solution supplies the initial guess. A fresh field starts from zero.
  require(
    tolerance > 0.0 and tolerance < 1.0 and maxIterations >= 0,
    "CG requires relative tolerance in (0,1) and a nonnegative iteration limit"
  )
  require(
    x.lattice.geometry.identity == b.lattice.geometry.identity and
      not sameStorage(x, b),
    "CG needs distinct solution and source on the same lattice"
  )
  if x.parity == UnsetParity: x.setParity(b.parity)
  require(
    x.parity == b.parity,
    "CG source and solution must have the same parity"
  )

  result = default(CgResult)
  atLocation(target): result.rhsNorm2 = norm2(b)
  if result.rhsNorm2 == 0.0:
    atLocation(target): x.fill(default(T))
    result.converged = true
    return

  if not storageReady(x):
    atLocation(target): x.fill(default(T))

  var
    r = b.newLike()
    p = b.newLike()
    ap = b.newLike()

  apply(op, ap, x, target)
  var rho = 0.0

  atLocation(target):
    r = b - ap
    copyField(p, r)
    rho = norm2(r)

  let threshold = tolerance*tolerance*result.rhsNorm2
  result.residualNorm2 = rho

  while result.iterations < maxIterations and rho > threshold:
    apply(op, ap, p, target)
    var curvature = 0.0
    atLocation(target): curvature = realPart(innerProduct(p, ap))
    require(
      curvature > 0.0 and curvature <= high(float64),
      "CG breakdown: nonpositive or nonfinite curvature"
    )

    let alpha = rho/curvature
    var rhoNext = 0.0

    atLocation(target):
      x = x + alpha*p
      r = r - alpha*ap
      rhoNext = norm2(r)

    inc result.iterations
    if rhoNext <= threshold or result.iterations == maxIterations:
      apply(op, ap, x, target)
      atLocation(target):
        r = b - ap
        rhoNext = norm2(r)
        copyField(p, r)
    else:
      let beta = rhoNext/rho
      atLocation(target): p = r + beta*p
    rho = rhoNext
    result.residualNorm2 = rho

  result.converged = result.residualNorm2 <= threshold
