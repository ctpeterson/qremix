#[
file: tests/rng/tnumericalkernel.nim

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

## Counter subsequences and half arithmetic follow the mathematical coordinates
## through independent process decompositions and memory layouts.

import qremix/comms/communicator
import qremix/backend/execution
import qremix/rng/generators/counterstream
import qremix/rng/sitestreams

import std/assertions

func noise(site: uint64; seed: uint64): Complex[H] =
  var
    phil = siteStream(Philox4x64, seed, site)
    fry = siteStream(Threefry4x64, seed, site)
  let a = makeComplex[H](phil.uniform(), fry.gaussian())

  a*makeComplex[H](1.5, -0.25)

remix.init()
let
  lat = newLattice([32, 16], simd = [2, 2])
  cb = lat.newCheckerboardLattice()
var
  field = cb.newField(Complex[H], layout = Lexicographic)
  residual = cb.newField(Vector[Real[D], 3])
  seed = 157'u64 + uint64(worldRank())
  failures = 0

field.setParity(Odd)
broadcast(seed)
within Accelerator:
  let sharedSeed = seed
  var w = field.view(WriteDiscard)

  parallel for n in cb.sites(Dense):
    w[n] = noise(uint64(cb.globalLinear(n, Odd)), sharedSeed)

residual.setParity(Odd)
within Accelerator:
  var w = residual.view(WriteDiscard)

  parallel for n in cb.sites(Dense):
    let
      sign = if (n.slot and 1) == 0: 1.0 else: -1.0
      h = makeReal[H](sign*1.015625)
      f = float32(sign*1.0001220703125)
      d = sign*1.000000007450580596923828125
    var rs = default(Vector[Real[D], 3])

    rs[0] = widen(fma(h, h, makeReal[H](-1.03125)))
    rs[1] = makeReal[D](float64(fma(f, f, -1.000244140625'f32)))
    rs[2] = makeReal[D](fma(d, d, -1.00000001490116119384765625))
    w[n] = rs

within Host:
  let
    r = field.view(Read)
    rs = residual.view(Read)

  for n in cb.sites(Dense):
    let
      got = r[n]
      expected = noise(uint64(cb.globalLinear(n, Odd)), 157)

    if rs[n][0].toDouble != 0.000244140625 or
        rs[n][1].toDouble != 1.490116119384765625e-8 or
        rs[n][2].toDouble != 5.551115123125782702e-17:
      inc failures
    if got.re.bits != expected.re.bits or got.im.bits != expected.im.bits:
      inc failures
assert globalSum(failures) == 0
print "coordinate RNG and binary16 kernel passed"
remix.finalize()
