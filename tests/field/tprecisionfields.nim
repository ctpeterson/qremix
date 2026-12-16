#[
file: tests/field/tprecisionfields.nim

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

## Check mixed-precision words and spin/color fields against scalar components.

import qremix/field
import qremix/backend/execution
import qremix/comms/communicator

import std/assertions

proc testWords[L: static[int]]() {.untyped.} =
  var d = default(Word[float64, L])
  for i in 0..<L: d[i] = float64(i + 1)/7.0

  let
    s = convertPrecision(Word[float32, L], d)
    roundTrip = convertPrecision(Word[float64, L], s)

  for i in 0..<L: assert roundTrip[i] == float64(float32(d[i]))

proc testSpin() =
  let grid = newLattice([8*worldSize(), 4])
  var
    a = grid.HalfFermion()
    b = grid.newField(SpinorSite[S, 2], layout = Lexicographic)
    c = grid.HalfFermion()
    matrices = grid.ColorMatrix()

  within Accelerator:
    var w = a.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      var x = default(SpinorSite[D, 2])

      for s in 0..<2:
        for k in 0..<nc:
          x[s][k] = makeComplex[D](
            float64(s + k + n.slot)/7.0, float64(s - k)/3.0
          )
      w[n] = x

  convertField(b, a)
  convertField(c, b)

  within Accelerator:
    let v = c.view(Read)
    var w = matrices.view(WriteDiscard)

    parallel for n in grid.sites(Packed):
      let spin = v[n]
      var m = outerProduct(spin[0], spin[1])
      let col = column(m, 0)

      setRow(m, col, 0)
      setColumn(m, row(m, 0), 1)
      w[n] = m

  within Host:
    let
      v = a.view(Read)
      h = c.view(Read)
      m = matrices.view(Read)

    for n in grid.sites(Dense):
      let
        orig = v[n]
        spin = h[n]
        got = m[n]
        length = norm2(spin)
      var expectedLength = 0.0

      for i in 0..<nc:
        for s in 0..<2:
          let z = orig[s][i]
          expectedLength += spin[s][i].re*spin[s][i].re +
                            spin[s][i].im*spin[s][i].im
          require(spin[s][i] == makeComplex[D](float64(float32(z.re)),
                                            float64(float32(z.im))),
                  "spinor precision conversion")
        for j in 0..<nc:
          let
            r = if j == 1: i elif i == 0: j else: i
            k = if j == 1 or i == 0: 0 else: j

          require(got[i, j] == spin[0][r]*conj(spin[1][k]),
                  "owned matrix rows, columns and outer product")
      require(abs(length.toDouble - expectedLength) < 1e-10,
              "nested spinor norm")

remix.init()
testWords[1]()
testWords[2]()
testWords[4]()
testWords[8]()
testWords[16]()
testSpin()
remix.finalize()
