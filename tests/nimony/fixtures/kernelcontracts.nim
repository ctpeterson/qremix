#[
file: tests/nimony/fixtures/kernelcontracts.nim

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
import qremix/backend/execution
import unsafemath

proc readAt(v: FieldView[float64, Read]; n: LaneIndex[RemixLanes]): float64 = v[n]
let grid = newLattice([16])
var f = grid.newField(float64)

when defined(badRead):
  within Host:
    let r = f.view(Read)

    parallel for n in grid.sites(Dense): r[n] = 2.0
elif defined(badMutation):
  let fixed = grid.newField(float64)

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

    parallel for n in grid.sites(Dense): w[n] = countCall(1.0)
elif defined(badHostGlobal):
  within Host:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = countCall(1.0)
elif defined(badCapture):
  var counter = 0

  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      inc counter
      w[n] = float64(counter)
elif defined(badExternal):
  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = float64(hostProcess())
elif defined(badRecursion):
  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = float64(recursiveSum(n.slot))
elif defined(badWriteHelper):
  proc touch(v: FieldView[float64, WriteDiscard]; n: LaneIndex[RemixLanes]) =
    v[n] = 3.0
  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): touch(w, n)
elif defined(badFixedSite):
  let fixed = siteAt(domain(grid, ScalarSite), 0)

  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[fixed] = float64(n.slot)
elif defined(badPointer):
  var number = 11.0
  let p = addr number

  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = p[]
elif defined(badIndirect):
  within Accelerator:
    var w = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      w[n] = float64(invoke(successor, n.slot))
elif defined(badIterator):
  let values = [1, 2]

  within Host:
    parallel for x in values: discard x
