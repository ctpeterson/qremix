#[
file: tests/rng/tlegacyrng.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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

## Compare streams with the MILC recurrence and the baseline MRG subsequence
## vectors, then construct both generators inside a Nimony accelerator kernel.

import qremix/comms/communicator
import qremix/backend/execution
import qremix/rng/generators/milc
import qremix/rng/generators/mrg32k3a
from qremix/rng/sitestreams import seed

func sitePair(site: uint64): uint64 =
  var
    a = default(RngMilcV6)
    b = default(MRG32k3a)

  a.seedIndep(139, site)
  b.seedIndep(91, site)
  (uint64(b.next()) shl 24) or uint64(a.next())

proc checkMilc() =
  var
    m = default(MilcRng)
    fuel = default(RngFuel)

  m.seedIndep(1, 987654321)
  fuel.seedIndep(1, 987654321)
  for word in [
    367246,
    557104,
    2537545,
    1620738,
    8301631,
    8144336,
    5650763,
    14473016
  ]: require(m.integer() == word and fuel.integer() == word, "MILC v6 sequence")

  fuel.seedIndep(14, 3)
  let
    firstGaussian = fuel.gaussian()
    saved = fuel
    secondGaussian = fuel.gaussian()
  var resumed = saved

  require(
    resumed.gaussian() == secondGaussian and firstGaussian != secondGaussian,
    "FUEL Gaussian cached variate"
  )

proc checkMRG32k3a() =
  const
    seed = 9904578032905937'u64
    expected = [
      [0.3268000301845387, 0.1909631348029552, 0.3976696014207036],
      [0.2491408676889959, 0.8109031896264907, 0.4171423534316965]
    ]
  var
    r = default(MRG32k3a)
    jumped = default(MRG32k3a)

  for s in 0..1:
    r.seed(seed + uint64(worldRank()), s)
    for i in 0..<3:
      let e = r.uniform() - expected[s][i]

      require(e < 1.0e-15 and e > -1.0e-15, "MRG32k3a subsequence")

  r.seedIndep(7, 5)
  jumped = r
  for i in 0..<301: discard r.next()
  jumped.skip(301)
  require(jumped.next() == r.next(), "MRG32k3a skip ahead")

proc checkSiteKernel() =
  let l = newLattice([8*worldSize()])
  var outp = l.newField(uint64)

  within Accelerator:
    var v = outp.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = uint64(l.globalLinear(n, UnsetParity))

      v[n] = sitePair(site)
  within Host:
    let v = outp.view(Read)

    for n in l.sites(Dense):
      let site = uint64(l.globalLinear(n, UnsetParity))
      var
        m = default(MilcRng)
        r = default(MRG32k3a)

      m.seedIndep(139, site)
      r.seedIndep(91, site)
      require(
        v[n] == ((uint64(r.next()) shl 24) or uint64(m.next())),
        "accelerator site stream"
      )

remix.init()
checkMilc()
checkMRG32k3a()
checkSiteKernel()
print "MILC, FUEL and MRG32k3a streams passed"
remix.finalize()
