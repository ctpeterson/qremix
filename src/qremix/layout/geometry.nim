#[
file: src/qremix/layout/geometry.nim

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

## Periodic Cartesian domains. MPI Cartesian ranks vary fastest in the last
## dimension. Local sites, outer sites and lanes vary fastest in dimension 0.
##
## The layout comes from Grid (https://github.com/paboyle/Grid). It divides a
## rank's sites among virtual nodes, one for each SIMD lane, so that an outer
## site holds one site of every virtual node. Checkerboarding by a mask and a
## halved dimension is also Grid's. See ATTRIBUTION.md.

import qremix/backend/bounds
import qremix/comms/communicator

import std/atomics

const
  RemixLanes* {.intdefine.} = 4
  MaxDimensions* = 8

const
  Even* = 0
  Odd* = 1
  UnsetParity* = -1

type
  Coordinates* = array[MaxDimensions, int]
  Geometry* = object
    ## Cartesian extents, rank origin, SIMD factors and checkerboard mask.
    identity*, parentIdentity*, rank*, checker*, outer*, lanes*: int
    globalDims*, rankGrid*, rankCoord*, origin*: Coordinates
    full*, reduced*, simd*, mask*: Coordinates

  Lattice*[L: static[int]] = object
    descriptor: Geometry

type
  SiteKind* = enum Packed, Dense
  PackedWord* = object
  PackedLane* = object
  ScalarSite* = object

type
  Domain*[K; L: static[int]] = object
    lattice*: Lattice[L]
    packed*: bool ## Visit scalar sites in packed storage order.

  PackedIndex*[L: static[int]] = object
    outer*: int
    identity*: int

  LaneIndex*[L: static[int]] = object
    outer*, lane*, slot*, identity*: int

var lastIdentity: int

proc require*(ok: bool; message: cstring) =
  if not ok:
    writeErr(message)
    panic("\n")

proc checkAxis(ok: bool; axis: int; message: string) =
  if not ok: panic("lattice dimension " & $axis & ": " & message & "\n")

func geometry*[L: static[int]](l: Lattice[L]): Geometry = l.descriptor

func localSites*[L: static[int]](l: Lattice[L]): int = l.descriptor.outer*L

func globalSites*[L: static[int]](l: Lattice[L]): int =
  result = l.localSites
  for d in 0..<l.descriptor.rank: result *= l.descriptor.rankGrid[d]

proc factorGrid(extents: Coordinates; dimensions, size: int): Coordinates =
  ## Split the longest available axis by each prime factor. Ties favour
  ## higher dimensions, leaving contiguous runs along the fastest axis.
  result = default(Coordinates)
  for d in 0..<dimensions: result[d] = 1

  var
    left = size
    prime = 2

  while left > 1:
    if prime > left div prime: prime = left
    if left mod prime == 0:
      var
        best = -1
        longest = 0

      for d in 0..<dimensions:
        let remaining = extents[d] div result[d]
        if remaining mod prime == 0 and remaining >= longest:
          longest = remaining
          best = d

      require(best >= 0, "extents cannot accommodate process/SIMD grid")
      result[best] *= prime
      left = left div prime
    else: inc prime

proc newLattice*(
  dimensions: openArray[int];
  mpi: openArray[int] = [];
  simd: openArray[int] = []
): Lattice[RemixLanes] =
  ## Construct a periodic lattice from its global extents. An omitted process
  ## or SIMD grid is factored from the communicator size or logical lane count.
  let
    ranks = worldSize()
    nd = dimensions.len

  require(
    nd > 0 and nd <= MaxDimensions, "lattice rank must be between 1 and 8"
  )
  require(mpi.len == 0 or mpi.len == nd, "MPI grid rank differs from lattice")
  require(
    simd.len == 0 or simd.len == nd, "SIMD grid rank differs from lattice"
  )
  require(RemixLanes > 0, "logical SIMD width must be positive")

  var g = default(Geometry)
  g.rank = nd
  g.checker = -1
  g.lanes = RemixLanes

  # Reserve explicitly requested SIMD factors before choosing the process grid.
  var
    available = default(Coordinates)
    volume = 1

  for d in 0..<nd:
    let extent = dimensions[d]
    checkAxis(
      extent > 0 and extent <= high(int) div volume, d,
      "invalid extent or volume overflow"
    )
    volume *= extent
    g.globalDims[d] = extent

    let lanes = if simd.len == nd: simd[d] else: 1
    checkAxis(
      lanes > 0 and extent mod lanes == 0, d,
      "SIMD factor must divide the extent"
    )
    available[d] = extent div lanes
    g.simd[d] = lanes

  if mpi.len == 0: g.rankGrid = factorGrid(available, nd, ranks)
  else:
    for d in 0..<nd: g.rankGrid[d] = mpi[d]

  var
    rank = worldRank()
    remainingRanks = ranks

  for d in 0..<nd:
    let factor = g.rankGrid[d]
    checkAxis(
      factor > 0 and remainingRanks mod factor == 0, d,
      "MPI factor disagrees with communicator"
    )
    checkAxis(
      available[d] mod factor == 0, d,
      "rank extent incompatible with SIMD grid"
    )
    remainingRanks = remainingRanks div factor
    g.full[d] = dimensions[d] div factor
  require(
    remainingRanks == 1, "MPI grid product differs from communicator size"
  )

  # MPI Cartesian ranks vary fastest in the last dimension.
  for i in 0..<nd:
    let d = nd - 1 - i
    g.rankCoord[d] = rank mod g.rankGrid[d]
    rank = rank div g.rankGrid[d]
    g.origin[d] = g.rankCoord[d]*g.full[d]

  if simd.len == 0: g.simd = factorGrid(g.full, nd, RemixLanes)
  var remainingLanes = RemixLanes
  g.outer = 1
  for d in 0..<nd:
    checkAxis(
      remainingLanes mod g.simd[d] == 0, d,
      "SIMD factor disagrees with logical width"
    )
    remainingLanes = remainingLanes div g.simd[d]
    g.reduced[d] = g.full[d] div g.simd[d]
    g.outer *= g.reduced[d]
  require(remainingLanes == 1, "SIMD grid product differs from logical width")

  g.identity = lastIdentity.atomicFetchAdd(1, moRelaxed) + 1
  g.parentIdentity = g.identity
  Lattice[RemixLanes](descriptor: g)

proc newCheckerboardLattice*[L: static[int]](
  l: Lattice[L];
  mask: openArray[int] = [];
  checkerDim: int = 0
): Lattice[L] =
  ## Halve one masked axis. Masked global extents must be even so that
  ## periodic neighbours have consistent parity across all process boundaries.
  var g = l.geometry

  require(g.checker < 0, "checkerboarding requires a full lattice")
  require(
    checkerDim >= 0 and checkerDim < g.rank, "invalid checkerboard dimension"
  )
  require(
    mask.len == 0 or mask.len == g.rank,
    "checkerboard mask rank differs from lattice"
  )

  g.checker = checkerDim
  for d in 0..<g.rank:
    g.mask[d] = if mask.len == 0: 1 else: mask[d]
    checkAxis(
      g.mask[d] == 0 or g.mask[d] == 1, d, "mask entries must be zero or one"
    )
    if g.mask[d] == 1:
      checkAxis(
        g.globalDims[d] mod 2 == 0, d, "odd periodic extent on a masked axis"
      )

    if d == checkerDim:
      checkAxis(g.mask[d] == 1, d, "halved dimension must be masked")
      checkAxis(
        g.reduced[d] mod 2 == 0, d,
        "local checkerboard extent incompatible with SIMD"
      )
      g.reduced[d] = g.reduced[d] div 2
    if g.mask[d] == 1 and g.simd[d] > 1:
      checkAxis(g.reduced[d] mod 2 == 0, d, "folded lanes must share parity")

  g.outer = g.outer div 2
  g.identity = lastIdentity.atomicFetchAdd(1, moRelaxed) + 1
  Lattice[L](descriptor: g)

func domain*[K; L: static[int]](
  l: Lattice[L];
  kind: typedesc[K]
): Domain[K, L] =
  Domain[K, L](lattice: l)

func loopCount*[K; L: static[int]](d: Domain[K, L]): int {.untyped.} =
  when K is PackedWord: d.lattice.geometry.outer
  else: d.lattice.localSites

func physicalCount*[K; L: static[int]](d: Domain[K, L]): int =
  d.lattice.geometry.outer

# Compilers know that these are not negative.
func wordOf*(slot, lanes: int): int {.inline.} =
  ## The word of a packed slot
  int(uint(slot) div uint(lanes))

func laneOf*(slot, lanes: int): int {.inline.} =
  ## The lane of a packed slot
  int(uint(slot) mod uint(lanes))

func siteAt*[L: static[int]](d: Domain[PackedWord, L]; i: int): PackedIndex[L] =
  PackedIndex[L](outer: i, identity: d.lattice.descriptor.identity)

func laneSlot(g: Geometry; outer, lane: int): int =
  var
    o = outer
    k = lane
    stride = 1

  result = 0
  for d in 0..<g.rank:
    result += stride*(o mod g.reduced[d] + g.reduced[d]*(k mod g.simd[d]))
    o = o div g.reduced[d]
    k = k div g.simd[d]
    stride *= g.reduced[d]*g.simd[d]

func laneSite[L: static[int]](l: Lattice[L]; i: int): LaneIndex[L] =
  # Read the descriptor in place. A copy of it for every site is costly.
  LaneIndex[L](
    outer: wordOf(i, L),
    lane: laneOf(i, L),
    slot: laneSlot(l.descriptor, wordOf(i, L), laneOf(i, L)),
    identity: l.descriptor.identity
  )

func siteAt*[L: static[int]](d: Domain[PackedLane, L]; i: int): LaneIndex[L] =
  laneSite(d.lattice, i)

func siteAt*[L: static[int]](d: Domain[ScalarSite, L]; i: int): LaneIndex[L] =
  if d.packed: return laneSite(d.lattice, i)

  let g = d.lattice.geometry
  var
    rest = i
    os = 1
    ls = 1

  result = LaneIndex[L](slot: i, identity: g.identity)
  for dim in 0..<g.rank:
    let
      extent = g.reduced[dim]*g.simd[dim]
      x = rest mod extent

    rest = rest div extent
    result.outer += (x mod g.reduced[dim])*os
    result.lane += (x div g.reduced[dim])*ls
    os *= g.reduced[dim]
    ls *= g.simd[dim]

func globalCoords*[L: static[int]](
  l: Lattice[L];
  slot: int,
  parity: int
): Coordinates =
  ## A checkerboard slot needs its field's parity to recover a physical site.
  let g = l.geometry
  var
    rest = componentIndex(slot, l.localSites - 1)
    p = 0

  result = default(Coordinates)
  for d in 0..<g.rank:
    let
      extent = g.reduced[d]*g.simd[d]
      x = rest mod extent

    rest = rest div extent
    result[d] = g.origin[d] + x
    if d == g.checker: result[d] += x
    p = p xor (g.mask[d] and result[d] and 1)

  if g.checker >= 0: result[g.checker] += componentIndex(parity, 1) xor p

func siteParity*[L: static[int]](l: Lattice[L]; coords: Coordinates): int =
  let allAxes = ord(l.descriptor.checker < 0)
  result = 0
  for d in 0..<l.descriptor.rank:
    let active = allAxes or l.descriptor.mask[d]
    result = result xor (active and coords[d] and 1)

func periodicShift*(x, delta, extent: int): int =
  ## Safe for large positive or negative displacements, including low(int).
  let step = delta mod extent

  if step < 0:
    if x < -step: extent - (-step - x) else: x + step
  elif x >= extent - step: x - (extent - step)
  else: x + step

func ownerRank*[L: static[int]](l: Lattice[L]; coords: Coordinates): int =
  let g = l.geometry

  result = 0
  for d in 0..<g.rank:
    let processor = componentIndex(coords[d], g.globalDims[d] - 1) div g.full[d]
    result = result*g.rankGrid[d] + processor

func localSlot*[L: static[int]](l: Lattice[L]; coords: Coordinates): int =
  ## Dense ordinal on the owning rank. Caller supplies physical coordinates.
  let g = l.geometry

  result = 0
  var stride = 1

  for d in 0..<g.rank:
    var x = componentIndex(coords[d], g.globalDims[d] - 1) mod g.full[d]
    if d == g.checker: x = x div 2
    result += x*stride
    stride *= g.reduced[d]*g.simd[d]

proc shiftedSites*(
  l: Lattice[RemixLanes];
  delta: Coordinates;
  parity: int;
  owners, slots: var seq[int32]
) =
  ## For every site of this rank, find the one that is displaced from it: the
  ## rank that owns it, and its slot there.
  let g = l.geometry

  # Each coordinate contributes to both on its own.
  var
    owner = default(array[MaxDimensions, seq[int32]])
    slot = default(array[MaxDimensions, seq[int32]])
    weight = 1
    stride = 1
  for e in 1..g.rank:
    let d = g.rank - e
    for x in 0..<g.full[d]:
      let y = periodicShift(g.origin[d] + x, delta[d], g.globalDims[d])
      owner[d].add int32(y div g.full[d]*weight)
    weight *= g.rankGrid[d]
  for d in 0..<g.rank:
    for x in 0..<g.full[d]:
      let
        y = periodicShift(g.origin[d] + x, delta[d], g.globalDims[d])
        z = y mod g.full[d]
      slot[d].add int32((if d == g.checker: z div 2 else: z)*stride)
    stride *= g.reduced[d]*g.simd[d]

  let n = l.localSites
  owners = newSeq[int32](n)
  slots = newSeq[int32](n)
  var x = default(Coordinates) # of the slot
  for i in 0..<n:
    var
      rank = 0'i32
      there = 0'i32
      odd = parity
    if g.checker >= 0:
      for d in 0..<g.rank:
        let y = g.origin[d] + (if d == g.checker: 2*x[d] else: x[d])
        odd = odd xor (g.mask[d] and y and 1)
    for d in 0..<g.rank:
      let y = if d == g.checker: 2*x[d] + odd else: x[d]
      rank += owner[d][y]
      there += slot[d][y]
    owners[i] = rank
    slots[i] = there

    var d = 0
    while d < g.rank:
      inc x[d]
      if x[d] < g.reduced[d]*g.simd[d]: break
      x[d] = 0
      inc d

func globalCoords*[L: static[int]](
  l: Lattice[L];
  index: LaneIndex[L];
  parity: int
): Coordinates =
  discard componentIndex(ord(index.identity != l.geometry.identity), 0)
  globalCoords(l, index.slot, parity)

func globalLinear*[L: static[int]](
  l: Lattice[L];
  index: LaneIndex[L];
  parity: int
): int =
  let coords = globalCoords(l, index, parity)
  var stride = 1

  result = 0
  for d in 0..<l.descriptor.rank:
    result += coords[d]*stride
    stride *= l.descriptor.globalDims[d]

func packedSlot*[L: static[int]](l: Lattice[L]; slot: int): int =
  let index = siteAt(domain(l, ScalarSite), slot)
  index.outer*L + index.lane

func coordinate*[L: static[int]](
  l: Lattice[L];
  n: LaneIndex[L];
  axis: int,
  parity: int
): int =
  l.globalCoords(n, parity)[componentIndex(axis, l.geometry.rank - 1)]
