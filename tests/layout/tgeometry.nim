#[
file: tests/layout/tgeometry.nim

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

## Check lattice decomposition, site ordering, and checkerboard coordinates.

import qremix/layout/geometry
import qremix/comms/communicator

import std/assertions

proc verify(l: Lattice[RemixLanes]; p: int) =
  let g = l.geometry
  var seen = newSeq[bool](l.localSites)

  for i in 0..<l.localSites:
    let s = siteAt(domain(l, ScalarSite), i)

    assert s.outer < g.outer and s.lane < RemixLanes

    let k = s.outer*RemixLanes + s.lane
    assert not seen[k]
    seen[k] = true

    let physical = siteAt(domain(l, PackedLane), k)
    assert physical.slot == s.slot and s.slot == i

    var stored = domain(l, ScalarSite)
    stored.packed = true
    let dense = siteAt(stored, k)

    assert dense.slot == i and dense.outer == s.outer and dense.lane == s.lane
    let x = l.globalCoords(i, p)

    for d in 0..<g.rank:
      assert x[d] >= g.origin[d] and x[d] < g.origin[d] + g.full[d]
    assert ownerRank(l, x) == worldRank()
    assert localSlot(l, x) == i
    if p >= 0: assert siteParity(l, x) == p
    assert l.globalLinear(s, p) ==
      x[0] + g.globalDims[0]*(x[1] + g.globalDims[1]*x[2])

remix.init()
let
  ranks = worldSize()
  l = newLattice([8, 3*ranks, 4], mpi = [1, ranks, 1], simd = [2, 1, 2])

assert l.globalSites == 96*ranks
verify(l, UnsetParity)

let cb = l.newCheckerboardLattice(mask = [1, 0, 1], checkerDim = 0)
assert cb.geometry.parentIdentity == l.geometry.identity
assert cb.geometry.identity != l.geometry.identity
assert cb.localSites*2 == l.localSites
verify(cb, Even)
verify(cb, Odd)
if ranks mod 2 == 0:
  # Odd origins along a masked, distributed axis affect reconstruction on
  # alternating ranks. Local coordinates alone give the wrong parity here.
  let oddOrigin = l.newCheckerboardLattice(mask = [1, 1, 1])

  verify(oddOrigin, Even)
  verify(oddOrigin, Odd)

let autoGrid = newLattice([8, 3*ranks, 4])
verify(autoGrid, UnsetParity)
if ranks == 4:
  let cart = newLattice([16, 16, 4], mpi = [2, 2, 1], simd = [2, 2, 1])

  assert cart.geometry.rankCoord[0] == worldRank() div 2
  assert cart.geometry.rankCoord[1] == worldRank() mod 2
  verify(cart, UnsetParity)
remix.finalize()
