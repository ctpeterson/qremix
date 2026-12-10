#[
file: tests/nimony/texecution_imports.nim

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

## Check kernel capture and name resolution with a selective public import.

from qremix import newLattice, newField, within, Host, Accelerator, view,
  WriteDiscard, Read, sites, Dense, parallel, require, remixInit,
  remixFinalize, `[]`,
  `[]=`

# Outlining must bind its own helpers and preserve user fields, constructor keys
# and lexical scalar captures even when their names also occur in generated
# code.
type Pair = object
  outputView: float64
  exValue0: int

iterator sites(value: int; kind: int): int = yield value + kind

proc check() =
  let l = newLattice([8])
  var f = l.newField(float64)
  let
    exDomain = 11
    exSite = 13
    exValue0 = 17
    first = 23
    other = Pair(outputView: 5.0, exValue0: 19)

  within Accelerator:
    var outputView = f.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let entry = Pair(outputView: other.outputView, exValue0: exValue0)

      outputView[n] =
        entry.outputView + float64(entry.exValue0 + exDomain + exSite + first) +
          float64(n.slot)
  within Host:
    let x = f.view(Read)

    for n in l.sites(Dense):
      require(
        x[n] == float64(5 + 17 + 11 + 13 + 23 + n.slot),
        "incorrect capture remap"
      )

remixInit()
check()
remixFinalize()
