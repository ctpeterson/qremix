#[
file: tests/backend/fixtures/choicecontracts.nim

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

## Compiler rejection fixtures for ifs and cases whose conditions are fields
## or masks, whose branches are computed at every site.

import qremix

let grid = newLattice([16])
var
  f = grid.newField(Real[D])
  g = grid.newField(Real[D])
  u = grid.newField(Vector[Real[D], 2])
  v = grid.newField(Vector[Real[D], 2])

# Kernels on the host compute words of sites, whose conditions are masks, on
# every target.

when defined(badSiteBranch):
  func signOf(x: Real[D]): Real[D] {.acceleratorInline.} =
    if x < 0.0: -x
    else: x

  discard signOf(default(packedType(Real[D], RemixLanes)))
elif defined(badLinearField):
  type Incomplete = object

  # All but subtractScaled.
  proc scaled(x: var Incomplete; k: float64; y: Incomplete) = discard
  proc copyField(x: var Incomplete; y: Incomplete) = discard
  proc norm2(x: Incomplete): float64 = 0.0
  proc realInner(x, y: Incomplete): float64 = 0.0
  proc addScaled(x: var Incomplete; k: float64; y: Incomplete) = discard
  proc scaleAdd(x: var Incomplete; k: float64; y: Incomplete) = discard

  proc needsField[F: LinearField](f: F): float64 = norm2(f)

  discard needsField(Incomplete())
elif defined(badMaskCall):
  within Host:
    if f < 0.0: g = -f
    else: discard g.view(Read)
elif defined(badMaskPart):
  within Host:
    let a = f.view(Read)
    var
      b = u.view(Write)
      c = v.view(Write)

    parallel for n in grid.sites(Packed):
      if a[n] < 0.0:
        b[n][0] = a[n]
        c[n] = b[n]
elif defined(badMaskType):
  within Host: g = if f < 0.0: -f else: 0.0
elif defined(badMaskLanes):
  within Host:
    let a = f.view(Read)
    var b = g.view(WriteDiscard)

    parallel for n in grid.sites(Packed):
      b[n] = if a[n] < 0.0: -a[n] else: 0.0
elif defined(badMaskElse):
  # Last, as an if without an else would take an elif after it.
  within Host: g = if f < 0.0: -f elif f > 1.0: f
