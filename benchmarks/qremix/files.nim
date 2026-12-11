#[
file: benchmarks/qremix/files.nim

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

## Reading and writing a gauge field.

import qremix
import bench
import gauge

proc main() {.raises.} =
  let l = lattice()
  var u = l.newGauge()

  bench("read lime"):
    sequester IO[Read](configuration() & ".lime"): u.read()
  bench("read nersc"):
    sequester IO[Read](configuration() & ".nersc", NERSC): u.read()
  report("read nersc", plaquette(u, l.newStencil(Forward)))
  bench("write lime"):
    sequester IO[Write](path("written.lime")): u.write()
  bench("write nersc"):
    sequester IO[Write](path("written.nersc"), NERSC): u.write()

remix.init()
try: main()
except: panic("the gauge field could not be read or written")
remix.finalize()
