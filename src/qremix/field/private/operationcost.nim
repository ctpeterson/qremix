#[
file: src/qremix/field/private/operationcost.nim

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

## Analytical FLOP model for pointwise assignments. Included in execution.nim.
## The compiler builds these expressions on the host. Count one real
## operation for an add or multiply, two for a complex add and six for a
## complex multiply, as in linalg/scalars.nim. Unsupported terms propagate.

type SiteCost = object
  flops, rows, cols: int
  complex: bool

func unknownCost(): SiteCost = SiteCost(flops: -1)

func scalarCost(): SiteCost = SiteCost(rows: 1, cols: 1)

func operandCost[T](x: T): SiteCost {.untyped.} =
  when T is SomeFloat: scalarCost()
  else: unknownCost()

func operandCost[P: static[int]](x: Real[P]): SiteCost = scalarCost()

func operandCost[P: static[int]](x: Complex[P]): SiteCost =
  SiteCost(rows: 1, cols: 1, complex: true)

func operandCost[T; N: static[int]](x: Vector[T, N]): SiteCost {.untyped.} =
  result = operandCost(default(T))
  if result.rows != 1 or result.cols != 1: return unknownCost()
  result.rows = N

func operandCost[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): SiteCost {.untyped.} =
  result = operandCost(default(T))
  if result.rows != 1 or result.cols != 1: return unknownCost()
  result.rows = N
  result.cols = N

func operandCost[T, M](v: FieldView[T, M]): SiteCost {.untyped.} =
  operandCost(default(T))

# The outliner passes a direct capture, never a call in the site expression.
template modeledOperand(x: untyped): SiteCost {.untyped.} =
  operandCost(x)

func sumCost(a, b: SiteCost): SiteCost =
  if a.flops < 0 or b.flops < 0 or a.rows != b.rows or
      a.cols != b.cols or a.complex != b.complex: return unknownCost()
  result = a
  result.flops += b.flops + a.rows*a.cols*(if a.complex: 2 else: 1)

func productCost(a, b: SiteCost): SiteCost =
  if a.flops < 0 or b.flops < 0: return unknownCost()
  let
    complex = a.complex or b.complex
    mul = if a.complex and b.complex: 6 elif complex: 2 else: 1
    add = if complex: 2 else: 1
  if a.rows == 1 and a.cols == 1: result = b
  elif b.rows == 1 and b.cols == 1: result = a
  elif a.cols == b.rows:
    result = SiteCost(rows: a.rows, cols: b.cols)
    result.flops = a.flops + b.flops +
      a.rows*b.cols*(a.cols*mul + (a.cols - 1)*add)
    result.complex = complex
    return
  else: return unknownCost()
  result.complex = complex
  result.flops = a.flops + b.flops + result.rows*result.cols*mul

template accountSiteLoop(d, model: untyped) {.untyped.} =
  ## Packet loops use a separate domain with no field sites.
  when compiles(d.lattice):
    if observingCost(): recordKernelCost(d.lattice.localSites, model.flops)
