#[
file: tests/backend/texecution_tensor.nim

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

## Exercise component access to tensor-valued fields in execution contexts.

import qremix/backend/accelerator
import qremix/backend/execution
import qremix/comms/communicator

type
  ColourMatrix = Matrix[Complex[D], nc]
  Links = Vector[ColourMatrix, 2]
  Blocks = Matrix[Matrix[Real[D], 2], 2]

# An imported public numerical procedure can call non-exported helpers along
# the device closure. No launch annotation belongs on the mathematics.
func entries(k: int): Links {.acceleratorInline.} =
  result = default(Links)
  for d in 0..<2:
    for i in 0..<nc:
      for j in 0..<nc:
        result.data[d].data[i][j] = makeComplex[D](
          float64(k + d + i*nc + j),
          float64(k - j)
        )

proc main() =
  let grid = newLattice([8, 4], simd = [2, 2])
  var
    links = grid.newField(Links)
    blocks = grid.newField(Blocks)
    alternate = grid.newField(Links, layout = Lexicographic)

  within Accelerator:
    var v = links.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      v[n] = entries(n.slot)
      v[n][1][0, 2] = makeComplex[D](n.slot + 113, -7.0)
  within Accelerator:
    var
      w = links.view(Write)
      b = blocks.view(WriteDiscard)

    parallel for n in grid.sites(Packed):
      w[n][0][2, 1] = makeComplex[D](29.0, 11.0)
      w[n] = w[n]
      b[n] = default(Blocks)
      b[n][1, 0][0, 1] = makeReal[D](13.0)
  within Accelerator:
    let src = links.view(Read)
    var dst = alternate.view(WriteDiscard)

    parallel for n in grid.sites(Dense): dst[n] = src[n]
  within Host:
    var v = alternate.view(Write)

    for n in grid.sites(Dense):
      let x: Links = v[n]

      require(
        x[1][0, 2] == makeComplex[D](n.slot + 113, -7.0),
        "nested device write"
      )
      require(
        x[0][2, 1] == makeComplex[D](29.0, 11.0), "nested packed broadcast"
      )
      require(
        x[0][1, 2] == entries(n.slot)[0][1, 2],
        "packed to lexicographic copy"
      )
      v[n][1][2, 2] = makeComplex[D](100.0, float64(n.slot))
  within Host:
    let
      v = alternate.view(Read)
      b = blocks.view(Read)

    for n in grid.sites(Dense):
      require(
        b[n][1, 0][0, 1] == makeReal[D](13.0), "nested matrix packed write"
      )
      require(
        v[n][1][2, 2] == makeComplex[D](100.0, float64(n.slot)),
        "checked host nested write"
      )

remix.init()
main()
remix.finalize()
