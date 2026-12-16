#[
file: tests/backend/texecution.nim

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

## Exercise lexical contexts and scalar and packed access to fields.

import qremix/backend/execution

proc main() =
  let l = newLattice([8, 4], simd = [2, 2])
  var
    a = l.newField(Real[D])
    b = l.newField(Real[D])

  within Host:
    var v = a.view(WriteDiscard)

    for n in l.sites(Dense): v[n] = makeReal[D](n.slot)
  within Accelerator:
    let v = a.view(Read)
    var w = b.view(WriteDiscard)

    parallel for n in l.sites(Packed): w[n] = v[n] + v[n]
  within Host:
    let v = b.view(Read)

    for n in l.sites(Dense):
      require(
        v[n] == 2.0*makeReal[D](n.slot), "packed accelerator result mismatch"
      )

remix.init()
main()
remix.finalize()
