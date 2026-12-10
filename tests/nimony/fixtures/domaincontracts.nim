#[
file: tests/nimony/fixtures/domaincontracts.nim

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

## Exercise validation at construction, field assignment and prepared read.

import qremix

import std/cmdline

proc run(which: string) =
  let
    full = newLattice([16, 8])
    half = full.newCheckerboardLattice()

  case which
  of "period":
    discard newLattice([0, 8])
  of "mpisize":
    discard newLattice([8, 8], mpi = [2, 1])
  of "lanes":
    discard newLattice([16, 8], simd = [1, 1])
  of "mask":
    discard full.newCheckerboardLattice(mask = [0, 1], checkerDim = 0)
  of "oddaxis":
    discard newLattice([16, 5]).newCheckerboardLattice()
  of "mismatch", "parity", "source", "point", "held":
    let another = newLattice([16, 8])
    var src = full.newField(float64)

    src.fill(2.0)
    var wrong = another.newField(float64)
    let
      plan = newNeighbourPlan(full, [[1, 0]])
      k = plan.point(0)

    if which == "mismatch":
      within Accelerator: wrong = src
    elif which == "parity":
      var
        evenField = half.newField(float64)
        oddField = half.newField(float64)

      pickCheckerboard(Even, evenField, src)
      pickCheckerboard(Odd, oddField, src)
      within Host: evenField = oddField
    elif which == "source":
      wrong.fill(1.0)
      within Accelerator: discard plan.prepare(wrong, k)
    elif which == "point":
      let other = newNeighbourPlan(full, [[0, 1]])

      within Accelerator: discard other.prepare(src, k)
    else:
      within Host:
        let next = plan.prepare(src, k)

        discard src.view(Write)
        for n in full.sites(Dense): discard next[n]
  else: panic("unknown test")

remixInit()
run(paramStr(1))
remixFinalize()
