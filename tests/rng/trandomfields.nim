#[
file: tests/rng/trandomfields.nim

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

## Compare persistent coordinate streams with scalar draws, including both
## tensor component order and a second fill from the advanced stream.

import qremix/rng
import qremix/backend/execution
import qremix/comms/communicator

import std/assertions

type
  Spin = Vector[Vector[Complex[S], 3], 2]
  Draws = Vector[Real[D], 4]

type FixedDraws = object
  digits: array[2, uint]
  index: int

func next(r: var FixedDraws): uint =
  result = r.digits[r.index]
  inc r.index

func high(r: typedesc[FixedDraws]): uint = 15

proc testEndpoints() =
  let
    closed = uniformRealClosedClosed(-2.0, 3.0)
    normal = normalDistribution(0.0, 1.0, naCDF)
  var r = FixedDraws(digits: [15'u, 11'u], index: 0)

  assert uniformInt(-3, 2).generate(r) == 2 and r.index == 2

  r = FixedDraws(digits: [0'u, 15'u], index: 0)
  assert closed.generate(r) == -2.0 and closed.generate(r) == 3.0
  r.index = 0
  assert abs(normal.generate(r) - 1.8627318674216515) < 1e-12
  assert abs(normal.generate(r) + 1.8627318674216515) < 1e-12

proc checkCollectiveSeed[R](algorithm: typedesc[R]) {.untyped.} =
  let index = uint64(worldRank() + 1)
  var
    expected = siteStream(R, 15, index)
    actual = default(R)

  actual.seed(15'u64 + uint64(worldRank()), index)
  for i in 0..<9:
    require(actual.next() == expected.next(), "rank-zero seed and local index")

proc testFields[R](algorithm: typedesc[R]) {.untyped.} =
  let grid = newLattice([8*worldSize(), 8]).newCheckerboardLattice()
  var
    streams = grid.newRNGField(R, 15'u64 + uint64(worldRank()), Odd)
    spins = grid.newField(Spin)
    second = grid.newField(Complex[H], layout = Lexicographic)

  checkCollectiveSeed(R)
  spins.setParity(Odd)
  second.setParity(Odd)
  streams.gaussian(spins)
  streams.uniform(second)

  within Host:
    let
      a = spins.view(Read)
      b = second.view(Read)

    for n in grid.sites(Dense):
      let spin = a[n]
      var state = siteStream(R, 15, uint64(grid.globalLinear(n, Odd)))

      for s in 0..<2:
        for c in 0..<3:
          let
            u = float64(state.gaussian())
            v = float64(state.gaussian())

          require(abs(float64(spin[s][c].re) - u) < 1e-5, "Gaussian real part")
          require(abs(float64(spin[s][c].im) - v) < 1e-5, "Gaussian imag part")

      let
        u = float64(state.uniform())
        v = float64(state.uniform())

      require(b[n] == makeComplex[H](u, v), "advanced coordinate stream")

proc testDistributions() =
  let
    grid = newLattice([8*worldSize(), 8])
    box = normalDistribution(1.0, 2.0, naBoxMuller)
    polar = normalDistribution(1.0, 2.0, naPolar)
    cdf = normalDistribution(1.0, 2.0, naCDF)
    integerRange = uniformInt(-91, 19)
    full = uniformInt(low(int), high(int))
    halfOpen = uniformRealClosedOpen(1.0, 1.0000000000000002)
    open = uniformRealOpenOpen(1.0, 1.0000000000000004)
    closed = uniformRealClosedClosed(-1.7e308, 1.7e308)
  var values = grid.newField(Draws)

  within Accelerator:
    var v = values.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      var
        r = siteStream(Philox4x64, 19, uint64(n.slot))
        z = default(Draws)

      z[0] = makeReal[D](box.generate(r))
      z[1] = makeReal[D](polar.generate(r))
      z[2] = makeReal[D](cdf.generate(r))
      z[3] = makeReal[D](integerRange.generate(r))
      v[n] = z

  within Host:
    let v = values.view(Read)

    for n in grid.sites(Dense):
      let z = v[n]
      var r = siteStream(Philox4x64, 19, uint64(n.slot))

      require(abs(z[0].toDouble - box.generate(r)) < 1e-10,
              "Box-Muller distribution")
      require(abs(z[1].toDouble - polar.generate(r)) < 1e-10,
              "polar distribution")
      require(abs(z[2].toDouble - cdf.generate(r)) < 1e-10,
              "inverse CDF distribution")
      require(z[3] == makeReal[D](integerRange.generate(r)) and
              z[3].toDouble >= -91.0 and z[3].toDouble <= 19.0,
              "integer interval")

      for i in 0..<16:
        discard full.generate(r)
        require(halfOpen.generate(r) == 1.0, "half-open adjacent interval")
        require(open.generate(r) == 1.0000000000000002, "open narrow interval")
        require(abs(closed.generate(r)) <= 1.7e308, "wide closed interval")

remix.init()
testEndpoints()
testFields(Philox4x64)
testFields(Threefry4x64)
testFields(RngMilcV6)
testFields(RngFuel)
testFields(RngMilcV7)
testFields(Sitmo)
testFields(Mt19937)
testFields(Ranlux48)
testFields(MRG32k3a)
testFields(Milc6Generator)
testFields(Mrg32k3aGenerator)
testFields(ConcatGenerator[Milc6Generator])
testFields(ConcatGenerator[Mrg32k3aGenerator])
testDistributions()
remix.finalize()
