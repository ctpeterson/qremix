#[
file: src/qremix/layout/transfers.nim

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

## Transfer fields between geometries by their physical site coordinates.
## Periodic replication wraps each output coordinate through the input extent.

import qremix/backend/execution
import qremix/comms/communicator
import qremix/comms/gather
import qremix/field/expressions

proc coordinateCopy[T](
  dst: var Field[T];
  src: Field[T];
  target: Location;
  wrap: bool
) {.untyped.} =
  let
    a = src.lattice
    b = dst.lattice
  var entries = newSeq[SiteTransfer](b.localSites)
  require(a.geometry.rank == b.geometry.rank, "coordinate ranks differ")

  # The source coordinates of every destination site
  for n in b.sites(Dense):
    var x = b.globalCoords(n, dst.parity)
    if wrap:
      for d in 0..<a.geometry.rank: x[d] = x[d] mod a.geometry.globalDims[d]
    else:
      require(a.ownerRank(x) == worldRank(),
              "matching source lives on another rank")
    entries[n.slot] = SiteTransfer(local: n, remote: x)

  let plan = newGatherPlan(a, b, entries, src.parity, dst.parity)
  transferAt(plan, dst, src, target)

template replicateFrom*[T](dst: var Field[T]; src: Field[T]) {.untyped.} =
  ## Fill the destination with the source repeated periodically in each axis.
  coordinateCopy(dst, src, operationLocation(), true)

template remapLocalFrom*[T](dst: var Field[T]; src: Field[T]) {.untyped.} =
  ## Copy matching coordinates. Every source must be on the destination rank.
  coordinateCopy(dst, src, operationLocation(), false)
