#[
file: src/qremix/io/regions.nim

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

## Rectangular regions of a lattice and the order of their sites in a file.
## A site's storage slot is the sum of one share for each coordinate. Tables
## of the shares serve every storage layout and every order of the axes.

import qremix/layout/geometry

type
  SiteOrder* = enum
    ## The lattice dimension along which neighbouring sites are adjacent.
    FirstAxisFastest, LastAxisFastest

type
  FieldRegion* = object
    ## Which sites of a lattice a record holds, and in which order.
    domain: Lattice[RemixLanes]
    rank, parity, volume, count: int
    extent, local, start: Coordinates ## By file axis, the fastest first.
    dense, packed: seq[int]

func lattice*(r: FieldRegion): Lattice[RemixLanes] = r.domain
func rank*(r: FieldRegion): int = r.rank
func parity*(r: FieldRegion): int = r.parity
func extent*(r: FieldRegion): Coordinates = r.extent
func local*(r: FieldRegion): Coordinates = r.local
func start*(r: FieldRegion): Coordinates = r.start
func dense*(r: FieldRegion): seq[int] = r.dense
func packed*(r: FieldRegion): seq[int] = r.packed

func sites*(r: FieldRegion): int = r.volume

func partial*(r: FieldRegion): bool =
  ## Whether this rank has sites outside the region.
  r.count != r.domain.localSites

func fileDims*(l: Lattice[RemixLanes]): seq[int] =
  ## Extents of the array that holds one value for every site. The halved
  ## dimension of a checkerboard lattice has half its usual extent.
  let g = l.geometry
  result = @[]
  for d in 0..<g.rank: result.add g.rankGrid[d]*g.reduced[d]*g.simd[d]

proc region(
  l: Lattice[RemixLanes];
  origin: openArray[int],
  extent: openArray[int];
  axes: openArray[int];
  parity: int
): FieldRegion =
  let
    g = l.geometry
    dims = l.fileDims
  var denseStride, outerStride, laneStride = default(Coordinates)

  # The strides of the coordinates in dense storage, and in the words and
  # lanes of packed storage
  denseStride[0] = 1
  outerStride[0] = g.lanes
  laneStride[0] = 1
  for d in 1..<g.rank:
    denseStride[d] = denseStride[d-1]*g.reduced[d-1]*g.simd[d-1]
    outerStride[d] = outerStride[d-1]*g.reduced[d-1]
    laneStride[d] = laneStride[d-1]*g.simd[d-1]

  # Each file axis in turn: its extents, and the share of each local
  # coordinate in a storage slot
  result = FieldRegion(
    domain: l, rank: g.rank, parity: parity, volume: 1, count: 1,
    dense: @[], packed: @[]
  )
  for a in 0..<g.rank:
    let
      d = axes[a]
      mine = g.reduced[d]*g.simd[d]
      corner = g.rankCoord[d]*mine
      o = origin[d]
      n = extent[d]
    require(
      n > 0 and n <= dims[d] and o >= 0 and o <= dims[d] - n,
      "region outside lattice"
    )
    let
      first = max(corner, o)
      past = max(first, min(corner + mine, o + n))
      halves = if parity != UnsetParity and a == 0: 2 else: 1
    require(mine mod halves == 0, "one parity needs an even local extent")

    result.extent[a] = n div halves
    result.local[a] = (past - first) div halves
    result.start[a] = if past > first: (first - o) div halves else: 0
    result.volume *= result.extent[a]
    result.count *= result.local[a]
    for x in first-corner..<past-corner:
      result.dense.add x*denseStride[d]
      result.packed.add (x mod g.reduced[d])*outerStride[d] +
                        (x div g.reduced[d])*laneStride[d]

proc newFieldRegion*(
  l: Lattice[RemixLanes];
  origin: openArray[int],
  extent: openArray[int];
  order: SiteOrder = FirstAxisFastest
): FieldRegion =
  ## Select a positive, nonwrapping rectangular region of a lattice. The
  ## coordinates on a checkerboard lattice count one parity's sites.
  let rank = l.geometry.rank
  var axes = newSeq[int](rank)
  require(origin.len == rank and extent.len == rank, "region rank differs")
  for d in 0..<rank:
    axes[d] = if order == FirstAxisFastest: d else: rank - 1 - d
  region(l, origin, extent, axes, UnsetParity)

proc wholeLattice*(
  l: Lattice[RemixLanes];
  order: SiteOrder = FirstAxisFastest
): FieldRegion =
  ## Every site of a lattice.
  newFieldRegion(l, newSeq[int](l.geometry.rank), l.fileDims, order)

proc oneParity*(
  l: Lattice[RemixLanes];
  parity: int;
  axes: openArray[int]
): FieldRegion =
  ## The sites of a full lattice with an even or odd sum of coordinates. The
  ## axes start with the one along which sites are adjacent in the file.
  require(
    l.geometry.checker < 0 and axes.len == l.geometry.rank,
    "one parity needs a full lattice"
  )
  region(l, newSeq[int](axes.len), l.fileDims, axes, parity)

proc timeslice*(l: Lattice[RemixLanes]; t: int): FieldRegion =
  ## One plane of the last dimension.
  let axis = l.geometry.rank - 1
  var
    origin = newSeq[int](axis + 1)
    extent = l.fileDims
  origin[axis] = t
  extent[axis] = 1
  newFieldRegion(l, origin, extent)
