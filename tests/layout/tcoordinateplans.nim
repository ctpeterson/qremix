#[
file: tests/layout/tcoordinateplans.nim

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

## Exercise dense, sparse and repeated-coordinate transfers in both directions.

import qremix/backend/execution
import qremix/comms/communicator
import qremix/comms/gather
import qremix/layout/transfers

import std/cmdline

proc check() =
  let
    ranks = worldSize()
    width = 8*ranks
    a = newLattice([width, 8], mpi = [ranks, 1], simd = [RemixLanes, 1])
    b = newLattice([width, 8], mpi = [ranks, 1], simd = [1, RemixLanes])
  var
    src = a.newField(Vector[Real[D], 2])
    dst = b.newField(Vector[Real[D], 2], layout = Lexicographic)
    back = a.newField(Vector[Real[D], 2])
    entries = newSeq[SiteTransfer](a.localSites)
    subset: seq[SiteTransfer] = @[]
    expectedXor = 0
    text = if worldRank() == ranks - 1: "a\0b" else: ""
    empty = if worldRank() == 0: "" else: "discard"
    realValue = float64(worldRank())

  # Reductions and broadcasts of the communicator
  require(globalMin(worldRank()) == 0 and globalMax(float64(worldRank())) ==
          float64(ranks - 1), "communicator extrema")
  for rank in 0..<ranks: expectedXor = expectedXor xor rank
  require(globalXor(worldRank()) == expectedXor, "communicator XOR")
  broadcast(text, ranks - 1)
  broadcast(empty)
  broadcast(realValue, ranks - 1)
  require(
    text == "a\0b" and empty.len == 0 and realValue == float64(ranks - 1),
    "communicator broadcast"
  )

  within Host:
    var v = src.view(WriteDiscard)

    for n in a.sites(Dense):
      let x = a.globalCoords(n, UnsetParity)
      var value = default(Vector[Real[D], 2])

      value[0] = makeReal[D](x[0] + width*x[1])
      value[1] = -value[0] - makeReal[D](0.5)
      v[n] = value

  # A gather and the scatter that inverts it
  for n in b.sites(Dense):
    var x = b.globalCoords(n, UnsetParity)

    x[0] = (x[0] + 11) mod width
    x[1] = 7 - x[1]
    entries[n.slot] = SiteTransfer(local: n, remote: x)
  let
    forward = newGatherPlan(a, b, entries)
    inverse = newScatterPlan(b, a, entries)

  within Accelerator:
    forward.apply(dst, src)
    inverse.apply(back, dst)
  within Host:
    let
      v = dst.view(Read)
      w = back.view(Read)
      original = src.view(Read)

    for n in b.sites(Dense):
      let
        x = b.globalCoords(n, UnsetParity)
        expected = makeReal[D]((x[0] + 11) mod width + width*(7 - x[1]))

      require(v[n][0] == expected and v[n][1] == -expected - makeReal[D](0.5),
              "gather")
    for n in a.sites(Dense):
      require(w[n][0] == original[n][0] and w[n][1] == original[n][1],
              "inverse scatter")

  # One rank requests a common source repeatedly. Other ranks have empty
  # lists and must still participate, sending any requested source data.
  if worldRank() == ranks - 1:
    for n in b.sites(Dense):
      if n.slot mod 3 == 0:
        subset.add(SiteTransfer(local: n, remote: default(Coordinates)))
  let sparse = newGatherPlan(a, b, subset)

  within Accelerator: sparse.apply(dst, src)
  within Host:
    let v = dst.view(Read)

    for n in b.sites(Dense):
      let
        x = b.globalCoords(n, UnsetParity)
        expected =
          if worldRank() == ranks - 1 and n.slot mod 3 == 0: 0
          else: (x[0] + 11) mod width + width*(7 - x[1])

      require(v[n][0] == makeReal[D](expected), "sparse map preserved site")

  # Replication onto a lattice twice as wide
  let bigger = newLattice([2*width, 8], mpi = [ranks, 1])
  var replica = bigger.newField(Vector[Real[D], 2])

  within Accelerator: replica.replicateFrom(src)
  within Host:
    let v = replica.view(Read)

    for n in bigger.sites(Dense):
      let x = bigger.globalCoords(n, UnsetParity)

      require(
        v[n][0] == makeReal[D](x[0] mod width + width*x[1]), "replication"
      )

  # An in-place permutation must read the original source on every rank.
  for n in a.sites(Dense):
    var x = a.globalCoords(n, UnsetParity)

    x[0] = (x[0] + 1) mod width
    entries[n.slot] = SiteTransfer(local: n, remote: x)
  let shift = newGatherPlan(a, a, entries)

  within Accelerator: shift.apply(back)
  within Host:
    let v = back.view(Read)

    for n in a.sites(Dense):
      let x = a.globalCoords(n, UnsetParity)

      require(v[n][0] == makeReal[D]((x[0] + 1) mod width + width*x[1]),
              "in-place permutation")

  dst.remapLocalFrom(src)
  within Host:
    let v = dst.view(Read)

    for n in b.sites(Dense):
      require(
        v[n][0] == makeReal[D](b.globalLinear(n, UnsetParity)), "local map"
      )

proc checkHalf() =
  let
    width = 8*worldSize()
    full = newLattice([width, 8], mpi = [worldSize(), 1])
    half = full.newCheckerboardLattice()
  var
    even = half.newField(Real[D])
    odd = half.newField(Real[D], layout = Lexicographic)
    sites = newSeq[SiteTransfer](half.localSites)

  even.setParity(Even)
  odd.setParity(Odd)
  within Host:
    var v = even.view(WriteDiscard)

    for n in half.sites(Dense): v[n] = makeReal[D](half.globalLinear(n, Even))

  for n in half.sites(Dense):
    var x = half.globalCoords(n, Odd)

    x[0] = (x[0] + width - 1) mod width
    sites[n.slot] = SiteTransfer(local: n, remote: x)
  let plan = newGatherPlan(half, half, sites, Even, Odd)

  within Accelerator: plan.apply(odd, even)
  within Host:
    let v = odd.view(Read)

    for n in half.sites(Dense):
      let x = half.globalCoords(n, Odd)

      require(v[n] == makeReal[D]((x[0] + width - 1) mod width + width*x[1]),
              "checkerboard gather")

proc duplicateScatter() =
  let
    l = newLattice([8*worldSize()])
    n = siteAt(domain(l, ScalarSite), 0)
    site = SiteTransfer(local: n, remote: default(Coordinates))
  discard newScatterPlan(l, l, [site, site])

remix.init()
if paramCount() == 1 and paramStr(1) == "duplicate": duplicateScatter()
else:
  check()
  checkHalf()
remix.finalize()
