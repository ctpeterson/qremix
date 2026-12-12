#[
file: benchmarks/qremix/configuration.nim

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

## Make the gauge field that all the benchmarks start from, and write it in
## formats that Grid and QEX read.

import qremix
import bench
import gauge

proc main() {.raises.} =
  let l = lattice()
  var
    rng = l.newRNGField(Philox4x64, 20261211'u64)
    u = l.newGauge()
    noise = u.newLike()

  rng.gaussian(noise)
  within Accelerator:
    let x = noise.view(Read)
    var y = u.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: y[n][mu] = exponential(0.35*algebra(x[n][mu]))

  print "plaquette ", plaquette(u, l.newStencil(Forward))
  sequester IO[Write](configuration() & ".lime"): u.write()
  sequester IO[Write](configuration() & ".nersc", NERSC): u.write()

remix.init()
try: main()
except: panic("the gauge field could not be written")
remix.finalize()
