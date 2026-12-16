#[
file: tests/backend/fixtures/kernelcontracts.nim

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

## Compiler rejection fixtures for unsupported kernel captures and operations.

import qremix/field/private/nativeaccess
import qremix/field/transfers
import qremix/backend/execution
import unsafemath

proc readAt(
  v: FieldView[Real[D], Read];
  n: LaneIndex[RemixLanes]
): Real[D] = v[n]

let grid = newLattice([16])
var f = grid.newField(Real[D])

when defined(badProjectionResult) or defined(badProjectionIndex):
  type First = object
  func projectionKey(p: typedesc[First]; e: StencilEntry): int = 0
  func project(p: typedesc[First]; x: Real[D]; key: int): Real[D] = x

  let st = grid.newStencil(forwardStencil(1))
  sequester Halo(st):
    when defined(badProjectionResult):
      f.exchange(First)
    else:
      let first = f.exchange(First)
      within Host:
        let v = first.view(Read)
        for n in grid.sites(Dense): discard v[n]
elif defined(badRead):
  within Host:
    let r = f.view(Read)

    parallel for n in grid.sites(Dense): r[n] = makeReal[D](2.0)
elif defined(badMutation):
  let fixed = grid.newField(Real[D])

  within Host:
    let w = fixed.view(WriteDiscard)

    discard viewBuffer(w)
elif defined(badHelper):
  within Accelerator:
    let r = f.view(Read)
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = readAt(r, n)
elif defined(badGlobal):
  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = makeReal[D](countCall(1.0))
elif defined(badHostGlobal):
  within Host:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = makeReal[D](countCall(1.0))
elif defined(badCapture):
  block:
    var counter = 0

    within Accelerator:
      var w = f.view(WriteDiscard)

      parallel for n in grid.sites(Dense):
        inc counter
        w[n] = makeReal[D](counter)
elif defined(badExternal):
  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = makeReal[D](hostProcess())
elif defined(badRecursion):
  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      w[n] = makeReal[D](recursiveSum(n.slot))
elif defined(badWriteHelper):
  proc touch(v: FieldView[Real[D], WriteDiscard]; n: LaneIndex[RemixLanes]) =
    v[n] = makeReal[D](3.0)

  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): touch(w, n)
elif defined(badFixedSite):
  let fixed = siteAt(domain(grid, ScalarSite), 0)

  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[fixed] = makeReal[D](n.slot)
elif defined(badPointer):
  block:
    var number = makeReal[D](11)
    let p = addr number

    within Accelerator:
      var w = f.view(WriteDiscard)

      parallel for n in grid.sites(Dense): w[n] = p[]
elif defined(badIndirect):
  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      w[n] = makeReal[D](invoke(successor, n.slot))
elif defined(badIterator):
  let values = [1, 2]

  within Host:
    parallel for x in values: discard x
elif defined(badStencilLabel):
  let invalid = grid.newStencil:
    east: [1]
    east: [2]
elif defined(badStencilKey):
  let invalid = grid.newStencil:
    for axis in [0, 1, 0]:
      jump[axis]: [axis]
elif defined(badPattern):
  const pattern = stencilPattern:
    for axis in [0, 1, 0]:
      jump[axis]: [axis]
  let invalid = grid.newStencil(pattern)
elif defined(badStencilArity):
  let st = grid.newStencil:
    for k in [-1, 1]:
      jump[k]: [k]

  within Host:
    let s = st.view(Read)
    discard s.jump[0, 1]
elif defined(badCopyWrite):
  let kept {.copy.} = f

  within Host:
    let w = kept.view(WriteDiscard)

    discard viewBuffer(w)
elif defined(badCopy):
  var g = grid.newField(Real[D])

  within Host: g := 2.0*f
elif defined(badCopyValue):
  let g {.copy.} = 1
elif defined(badDeclaration):
  var g {.copy.}: Field[Real[D]]
elif defined(badMappedWrite):
  let five = grid.extend(2)

  within Host:
    var w = f.view(Write)

    parallel for n in five.sites(Dense): w[n -> grid] = makeReal[D](1.0)
elif defined(badTwoLattices):
  let five = grid.extend(2)
  var
    g = five.newField(Real[D])
    h = five.newField(Real[D])

  within Host:
    let r = g.view(Read)
    var w = h.view(WriteDiscard)

    parallel for n in five.sites(Dense): w[n] = r[n] + r[n -> grid]
elif defined(badMappedMode):
  let five = grid.extend(2)
  var g = five.newField(Real[D])

  within Host:
    var
      r = f.view(Write)
      w = g.view(WriteDiscard)

    parallel for n in five.sites(Dense): w[n] = r[n -> grid]
elif defined(badBlockLattice):
  within Host:
    let r = f.view(Read)
    var sums = grid.newField(Real[D])
    sums.reduce(2) for n in grid.sites(Dense):
      return r[n]
elif defined(badBlockTuple):
  let coarse = grid.coarsen([2])

  within Host:
    let r = f.view(Read)
    var sums = coarse.newField(Real[D])
    sums.reduce(coarse) for n in grid.sites(Dense):
      return (r[n], r[n])
elif defined(badBlockSites):
  within Host:
    var w = f.view(WriteDiscard)

    parallel for x in grid.coarsen([2]).sites(Dense):
      for n in grid.coarsen([2]).sites(x): w[n] = makeReal[D](1.0)
elif defined(badUnmarked):
  # Nimony inlines a body this small by itself, unless asked not to.
  proc twice(x: int): int {.noinline.} = 2*x

  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = makeReal[D](twice(n.slot))
