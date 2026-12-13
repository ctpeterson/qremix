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
## A lattice can be made from another: `extend` adds a dimension in front,
## and `coarsen` makes each site a block of sites. Lattices made from one
## another are a family. Their ranks and lanes hold the same part of every
## lattice of the family, so a site and the site of a coarser lattice that it
## lies in are in the same lane, on the same rank. A map takes the sites of a
## lattice to those of a coarser one, and the blocks of a coarser lattice to
## its sites.
##
## The layout comes from Grid (https://github.com/paboyle/Grid). It divides a
## rank's sites among virtual nodes, one for each SIMD lane, so that an outer
## site holds one site of every virtual node. Checkerboarding by a mask and a
## halved dimension is also Grid's, and so are lattices with a fifth dimension
## in front and coarse lattices that keep the layout of the fine one. See
## ATTRIBUTION.md.

import qremix/backend/bounds
import qremix/comms/communicator

import std/atomics

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const
  RemixLanes* {.intdefine.} = 4 ## Sites in a packed word: -d:RemixLanes=N
  MaxDimensions* = 8 ## The most dimensions of a lattice

const
  Even* = 0
  Odd* = 1
  UnsetParity* = -1 ## A full lattice's fields, or a parity not yet set

type
  Coordinates* = array[MaxDimensions, int]
    ## One number for each dimension, up to MaxDimensions
  Geometry* = object
    ## Cartesian extents, rank origin, SIMD factors and checkerboard mask.
    ## `extension` dimensions in front were added by `extend`; `trunk` has
    ## the identity of the lattice that added each, from the first of the
    ## family. How many sites of the lattice that added a
    ## dimension one site has along it, which is `blocks`.
    identity*, parentIdentity*, rank*, checker*, outer*, lanes*: int
    globalDims*, rankGrid*, rankCoord*, origin*: Coordinates
    full*, reduced*, simd*, mask*: Coordinates
    extension*: int
    trunk*, blocks*: Coordinates

  Lattice*[L: static[int]] = object
    ## A periodic lattice divided among the ranks, with L sites in a packed
    ## word
    descriptor: Geometry

type
  SiteKind* = enum
    ## The sites of a loop: Packed gives a word of sites at a time on a CPU,
    ## and Dense one site at a time.
    Packed, Dense

# The indices of domains: words, sites in packed order, or sites in dense order
type
  PackedWord* = object
  PackedLane* = object
  ScalarSite* = object

type
  Domain*[K; L: static[int]] = object
    ## The sites of a lattice for a loop over indices of kind K
    lattice*: Lattice[L]
    packed*: bool ## Visit scalar sites in packed storage order.

  PackedIndex*[L: static[int]] = object
    ## A packed word of sites
    outer*: int
    identity*: int

  LaneIndex*[L: static[int]] = object
    ## A site: its word and lane in packed storage, and its slot in dense
    ## order
    outer*, lane*, slot*, identity*: int

var lastIdentity: int

proc require*(ok: bool; message: cstring) =
  ## Unless ok, print the message and end the program.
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
  var
    g = default(Geometry)
    available = default(Coordinates)
    volume = 1
    rank = worldRank()
    remainingRanks = ranks
    remainingLanes = RemixLanes

  require(
    nd > 0 and nd <= MaxDimensions, "lattice rank must be between 1 and 8"
  )
  require(mpi.len == 0 or mpi.len == nd, "MPI grid rank differs from lattice")
  require(
    simd.len == 0 or simd.len == nd, "SIMD grid rank differs from lattice"
  )
  require(RemixLanes > 0, "logical SIMD width must be positive")

  g.rank = nd
  g.checker = -1
  g.lanes = RemixLanes

  # Reserve explicitly requested SIMD factors before choosing the process grid.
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
  g.trunk[0] = g.identity
  for d in 0..<nd: g.blocks[d] = 1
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

proc extend*[L: static[int]](l: Lattice[L]; extent: int): Lattice[L] =
  ## A lattice with a dimension of `extent` sites in front of those of l, as
  ## the fifth dimension of domain-wall fermions or many right-hand sides. It
  ## is never divided among ranks or lanes, so the sites along it are next to
  ## each other, and a site maps to the site of l with the same coordinates in
  ## the other dimensions. Checkerboard the extended lattice, not l.
  let old = l.geometry
  var g = old

  require(old.checker < 0, "extend a full lattice, then checkerboard it")
  require(
    old.rank < MaxDimensions, "an extended lattice has too many dimensions"
  )
  require(extent > 0, "an extended dimension needs a positive extent")
  g.rank = old.rank + 1
  for d in 0..<old.rank:
    g.globalDims[d+1] = old.globalDims[d]
    g.rankGrid[d+1] = old.rankGrid[d]
    g.rankCoord[d+1] = old.rankCoord[d]
    g.origin[d+1] = old.origin[d]
    g.full[d+1] = old.full[d]
    g.reduced[d+1] = old.reduced[d]
    g.simd[d+1] = old.simd[d]
    g.mask[d+1] = old.mask[d]
    g.blocks[d+1] = old.blocks[d]
  g.globalDims[0] = extent
  g.rankGrid[0] = 1
  g.rankCoord[0] = 0
  g.origin[0] = 0
  g.full[0] = extent
  g.reduced[0] = extent
  g.simd[0] = 1
  g.mask[0] = 0
  g.blocks[0] = 1
  g.outer = old.outer*extent
  g.extension = old.extension + 1
  g.identity = lastIdentity.atomicFetchAdd(1, moRelaxed) + 1
  g.parentIdentity = g.identity
  g.trunk[g.extension] = g.identity
  Lattice[L](descriptor: g)

proc coarsen*[L: static[int]](
  l: Lattice[L];
  size: openArray[int]
): Lattice[L] =
  ## A lattice whose sites are blocks of l, `size[d]` sites along dimension
  ## d. A block has to fit in the sites that a lane of a rank holds, so that
  ## each block is in one lane.
  let old = l.geometry
  var g = old

  require(old.checker < 0, "coarsen a full lattice")
  require(size.len == old.rank, "a block has one size for each dimension")
  g.outer = 1
  for d in 0..<old.rank:
    let b = size[d]
    checkAxis(b > 0, d, "a block needs a positive size")
    checkAxis(
      old.reduced[d] mod b == 0, d,
      "a block has to divide the sites that each SIMD lane of a rank holds"
    )
    g.globalDims[d] = old.globalDims[d] div b
    g.full[d] = old.full[d] div b
    g.reduced[d] = old.reduced[d] div b
    g.origin[d] = old.origin[d] div b
    g.blocks[d] = old.blocks[d]*b
    g.outer *= g.reduced[d]
  g.identity = lastIdentity.atomicFetchAdd(1, moRelaxed) + 1
  g.parentIdentity = g.identity
  Lattice[L](descriptor: g)

func domain*[K; L: static[int]](
  l: Lattice[L];
  kind: typedesc[K]
): Domain[K, L] =
  ## The lattice's sites for a loop over indices of kind K
  Domain[K, L](lattice: l)

func loopCount*[K; L: static[int]](d: Domain[K, L]): int {.untyped.} =
  ## The indices of a loop over the domain: words for PackedWord, sites
  ## otherwise
  when K is PackedWord: d.lattice.geometry.outer
  else: d.lattice.localSites

func physicalCount*[K; L: static[int]](d: Domain[K, L]): int =
  ## The packed words of the lattice on this rank
  d.lattice.geometry.outer

# Compilers know that these are not negative.
func wordOf*(slot, lanes: int): int {.acceleratorInline.} =
  ## The word of a packed slot
  int(uint(slot) div uint(lanes))

func laneOf*(slot, lanes: int): int {.acceleratorInline.} =
  ## The lane of a packed slot
  int(uint(slot) mod uint(lanes))

type
  SlotShape* = object
    ## What the slot of a site needs: the extents of a lane's sites and the
    ## numbers of lanes, by dimension
    identity*: int
    rank*: int32
    reduced*, simd*: array[MaxDimensions, int32]

  KernelDomain*[K; L: static[int]] = object
    ## The sites of a domain as a kernel finds them: the shape of the slots
    ## of its lattice, and whether scalar sites are in packed order. Kernels
    ## capture this rather than the domain, whose lattice a GPU would be sent
    ## at every launch.
    shape*: SlotShape
    packed*: bool

  SiteCoordinates*[L: static[int]] = object
    ## What the global coordinates of the sites of a lattice need: the shape
    ## of its slots, where the sites of this rank start, the global extents,
    ## the halved dimension and the dimensions of the mask of a
    ## checkerboard, and the words of this rank. A kernel that asks a
    ## lattice for coordinates and nothing else captures this rather than
    ## the lattice.
    shape*: SlotShape
    origin*, globalDims*, mask*: array[MaxDimensions, int32]
    checker*, outer*: int32

func shapeOf*(g: Geometry): SlotShape =
  ## The extents of the lattice that slots need
  result = SlotShape(identity: g.identity, rank: int32(g.rank))
  for d in 0..<g.rank:
    result.reduced[d] = int32(g.reduced[d])
    result.simd[d] = int32(g.simd[d])

func kernelDomain*[K; L: static[int]](d: Domain[K, L]): KernelDomain[K, L] =
  ## What a kernel needs of the domain d
  KernelDomain[K, L](shape: shapeOf(d.lattice.descriptor), packed: d.packed)

func siteCoordinates*[L: static[int]](l: Lattice[L]): SiteCoordinates[L] =
  ## What the coordinates of the sites of l need
  result = SiteCoordinates[L](
    shape: shapeOf(l.descriptor),
    checker: int32(l.descriptor.checker),
    outer: int32(l.descriptor.outer)
  )
  for d in 0..<l.descriptor.rank:
    result.origin[d] = int32(l.descriptor.origin[d])
    result.globalDims[d] = int32(l.descriptor.globalDims[d])
    result.mask[d] = int32(l.descriptor.mask[d])

# Sites are found from a lattice's descriptor, read in place since a copy of
# it for every site is costly, or from the slot shape that a kernel has.

func slotOf*[S: Geometry|SlotShape](
  s: S;
  outer, lane: int
): int {.untyped, acceleratorInline.} =
  ## The slot of a site in dense order, from its word and lane
  var
    o = outer
    k = lane
    stride = 1
  result = 0
  for d in 0..<int(s.rank):
    let
      r = int(s.reduced[d])
      v = int(s.simd[d])
    result += stride*(o mod r + r*(k mod v))
    o = o div r
    k = k div v
    stride *= r*v

func placeSite[S: Geometry|SlotShape; L: static[int]](
  s: S;
  i: int;
  packed: bool;
  site: var LaneIndex[L]
) {.untyped, acceleratorInline.} =
  ## The site at index i in packed order, lane i mod L of word i div L, or
  ## else at slot i in dense order
  site.identity = s.identity
  if packed:
    site.outer = wordOf(i, L)
    site.lane = laneOf(i, L)
    site.slot = slotOf(s, site.outer, site.lane)
    return
  var
    rest = i
    os = 1
    ls = 1
  site.outer = 0
  site.lane = 0
  site.slot = i
  for d in 0..<int(s.rank):
    let
      r = int(s.reduced[d])
      v = int(s.simd[d])
      x = rest mod (r*v)
    rest = rest div (r*v)
    site.outer += (x mod r)*os
    site.lane += (x div r)*ls
    os *= r
    ls *= v

func siteAt*[L: static[int]](d: Domain[PackedWord, L]; i: int): PackedIndex[L] =
  ## Word i
  PackedIndex[L](outer: i, identity: d.lattice.descriptor.identity)

func siteAt*[L: static[int]](d: Domain[PackedLane, L]; i: int): LaneIndex[L] =
  ## The site at index i in packed order: lane i mod L of word i div L
  result = default(LaneIndex[L])
  placeSite(d.lattice.descriptor, i, true, result)

func siteAt*[L: static[int]](d: Domain[ScalarSite, L]; i: int): LaneIndex[L] =
  ## The site at slot i in dense order, or at index i in packed order if the
  ## domain is packed
  result = default(LaneIndex[L])
  placeSite(d.lattice.descriptor, i, d.packed, result)

func siteAt*[L: static[int]](
  d: KernelDomain[PackedWord, L];
  i: int
): PackedIndex[L] =
  ## Word i
  PackedIndex[L](outer: i, identity: d.shape.identity)

func siteAt*[L: static[int]](
  d: KernelDomain[PackedLane, L];
  i: int
): LaneIndex[L] {.acceleratorInline.} =
  ## The site at index i in packed order: lane i mod L of word i div L
  result = default(LaneIndex[L])
  placeSite(d.shape, i, true, result)

func siteAt*[L: static[int]](
  d: KernelDomain[ScalarSite, L];
  i: int
): LaneIndex[L] {.acceleratorInline.} =
  ## The site at slot i in dense order, or at index i in packed order if the
  ## domain is packed
  result = default(LaneIndex[L])
  placeSite(d.shape, i, d.packed, result)

type
  LatticeMap*[L: static[int]] = object
    ## From the sites of a lattice, the source, to those of a coarser lattice
    ## of its family, the target, and from the sites of the target to their
    ## blocks. `ratio[d]` sites of the source along dimension d of the target
    ## are in a site of it, and the target does not have the dimensions in
    ## front that make up `leading` words of the source. A block has `sites`
    ## words. A plain map has no ratio but 1.
    source*, target*: SlotShape
    ratio*: array[MaxDimensions, int32]
    leading*, sites*: int
    plain*: bool

proc latticeMap*[L: static[int]](
  source, target: Lattice[L]
): LatticeMap[L] =
  ## The map from the sites of source to those of target, a lattice of its
  ## family with as many dimensions or fewer, whose sites are as large or
  ## larger. A checkerboard maps to a checkerboard whose mask and halved
  ## dimension are the same, without the dimensions in front.
  let
    a = source.geometry
    b = target.geometry
    shift = a.rank - b.rank
  require(
    shift >= 0 and shift == a.extension - b.extension and
      a.trunk[b.extension] == b.trunk[b.extension],
    "a map needs a coarser lattice of the same family"
  )
  require(
    (a.checker < 0) == (b.checker < 0),
    "a checkerboard maps only to a checkerboard"
  )
  if a.checker >= 0:
    require(
      a.checker == b.checker + shift,
      "a checkerboard maps to one halved along the same dimension"
    )
    for d in 0..<shift:
      require(
        a.mask[d] == 0, "a checkerboard map needs unmasked dimensions in front"
      )
    for d in 0..<b.rank:
      require(a.mask[d+shift] == b.mask[d], "checkerboard masks differ")

  result = LatticeMap[L](
    source: shapeOf(a), target: shapeOf(b), leading: 1, plain: true
  )
  for d in 0..<shift: result.leading *= a.reduced[d]
  result.sites = result.leading
  for d in 0..<b.rank:
    let s = d + shift
    require(
      b.blocks[d] mod a.blocks[s] == 0,
      "a lattice maps only to one whose sites are as large or larger"
    )
    let ratio = b.blocks[d] div a.blocks[s]
    require(
      a.reduced[s] == b.reduced[d]*ratio and a.simd[s] == b.simd[d] and
        a.rankGrid[s] == b.rankGrid[d],
      "mapped lattices have different layouts"
    )
    result.ratio[d] = int32(ratio)
    result.sites *= ratio
    if ratio != 1: result.plain = false

func targetOuter*[L: static[int]](
  m: LatticeMap[L];
  outer: int
): int {.acceleratorInline.} =
  ## The word of the target that holds a word of the source
  if m.plain: return outer div m.leading
  var
    o = outer div m.leading
    stride = 1
  let shift = int(m.source.rank - m.target.rank)
  result = 0
  for d in 0..<int(m.target.rank):
    let r = int(m.source.reduced[d + shift])
    result += (o mod r) div int(m.ratio[d])*stride
    o = o div r
    stride *= int(m.target.reduced[d])

func mapSite*[L: static[int]](
  m: LatticeMap[L];
  n: PackedIndex[L]
): PackedIndex[L] {.inline.} =
  ## The word of the target that holds the word n of the source
  PackedIndex[L](outer: targetOuter(m, n.outer), identity: m.target.identity)

func mapSite*[L: static[int]](
  m: LatticeMap[L];
  n: LaneIndex[L]
): LaneIndex[L] {.acceleratorInline.} =
  ## The site of the target that holds the site n of the source
  let outer = targetOuter(m, n.outer)
  LaneIndex[L](
    outer: outer, lane: n.lane, slot: slotOf(m.target, outer, n.lane),
    identity: m.target.identity
  )

func blockWord[L: static[int]](
  m: LatticeMap[L];
  outer, k: int
): int {.acceleratorInline.} =
  ## The kth word of the source in the block of the word `outer` of the
  ## target, in the order of words
  let e = k mod m.leading
  if m.plain: return e + m.leading*outer
  let shift = int(m.source.rank - m.target.rank)
  var
    rest = k div m.leading
    o = outer
    inner = 0
    stride = 1
  for d in 0..<int(m.target.rank):
    let
      r = int(m.ratio[d])
      t = int(m.target.reduced[d])
    inner += ((o mod t)*r + rest mod r)*stride
    o = o div t
    rest = rest div r
    stride *= int(m.source.reduced[d + shift])
  e + m.leading*inner

iterator blockSites*[L: static[int]](
  m: LatticeMap[L];
  x: PackedIndex[L]
): PackedIndex[L] =
  ## The words of the source in the word x of the target, in order
  for k in 0..<m.sites:
    yield PackedIndex[L](
      outer: blockWord(m, x.outer, k), identity: m.source.identity
    )

iterator blockSites*[L: static[int]](
  m: LatticeMap[L];
  x: LaneIndex[L]
): LaneIndex[L] =
  ## The sites of the source in the site x of the target, in order
  for k in 0..<m.sites:
    let outer = blockWord(m, x.outer, k)
    yield LaneIndex[L](
      outer: outer, lane: x.lane, slot: slotOf(m.source, outer, x.lane),
      identity: m.source.identity
    )

iterator unpackSites*[L: static[int]](
  s: SlotShape;
  x: PackedIndex[L]
): LaneIndex[L] =
  ## The sites of the word x, one lane after another
  for lane in 0..<L:
    yield LaneIndex[L](
      outer: x.outer, lane: lane, slot: slotOf(s, x.outer, lane),
      identity: x.identity
    )

iterator unpackSites*[L: static[int]](
  s: SlotShape;
  x: LaneIndex[L]
): LaneIndex[L] =
  ## A site is its only site.
  yield x

# Coordinates are found from a lattice's descriptor, read in place, or from
# the SiteCoordinates that a kernel captures: from the shape of the slots, s,
# and where the sites are, g, which for a descriptor are both the descriptor.

func coordsAt[S: Geometry|SlotShape; G: Geometry|SiteCoordinates](
  s: S;
  g: G;
  slot: int,
  sites: int,
  parity: int
): Coordinates {.untyped, acceleratorInline.} =
  ## The global coordinates of the site at a slot, of the `sites` of this
  ## rank. A checkerboard slot needs its field's parity.
  let checker = int(g.checker)
  var
    rest = componentIndex(slot, sites - 1)
    p = 0

  result = default(Coordinates)
  for d in 0..<int(s.rank):
    let
      extent = int(s.reduced[d])*int(s.simd[d])
      x = rest mod extent

    rest = rest div extent
    result[d] = int(g.origin[d]) + x
    if d == checker: result[d] += x
    p = p xor (int(g.mask[d]) and result[d] and 1)

  if checker >= 0: result[checker] += componentIndex(parity, 1) xor p

func parityAt[S: Geometry|SlotShape; G: Geometry|SiteCoordinates](
  s: S;
  g: G;
  coords: Coordinates
): int {.untyped, inline.} =
  ## The sum of the coordinates mod 2, over the masked axes of a checkerboard
  ## or over every axis of a full lattice
  let allAxes = ord(g.checker < 0)
  result = 0
  for d in 0..<int(s.rank):
    let active = allAxes or int(g.mask[d])
    result = result xor (active and coords[d] and 1)

func linearAt[S: Geometry|SlotShape; G: Geometry|SiteCoordinates](
  s: S;
  g: G;
  coords: Coordinates
): int {.untyped, inline.} =
  ## The global lexicographic index of the coordinates, dimension 0 fastest
  var stride = 1

  result = 0
  for d in 0..<int(s.rank):
    result += coords[d]*stride
    stride *= int(g.globalDims[d])

func globalCoords*[L: static[int]](
  l: Lattice[L];
  slot: int,
  parity: int
): Coordinates =
  ## A checkerboard slot needs its field's parity to recover a physical site.
  coordsAt(l.descriptor, l.descriptor, slot, l.localSites, parity)

func siteParity*[L: static[int]](
  l: Lattice[L];
  coords: Coordinates
): int {.semantics: "remix.siteCoordinates".} =
  ## The parity of the site at these global coordinates: the sum of its
  ## coordinates mod 2, over the masked axes of a checkerboard lattice or over
  ## every axis of a full one
  parityAt(l.descriptor, l.descriptor, coords)

func siteParity*[L: static[int]](
  c: SiteCoordinates[L];
  coords: Coordinates
): int {.acceleratorInline.} =
  ## The parity of the site at these global coordinates, as the lattice of c
  ## gives it
  parityAt(c.shape, c, coords)

func periodicShift*(x, delta, extent: int): int =
  ## x + delta wrapped into 0..<extent, for x in that range. Safe for large
  ## positive or negative displacements, including low(int).
  let step = delta mod extent

  if step < 0:
    if x < -step: extent - (-step - x) else: x + step
  elif x >= extent - step: x - (extent - step)
  else: x + step

func ownerRank*[L: static[int]](l: Lattice[L]; coords: Coordinates): int =
  ## The rank that holds the site at these global coordinates
  let g = l.geometry

  result = 0
  for d in 0..<g.rank:
    let processor = componentIndex(coords[d], g.globalDims[d] - 1) div g.full[d]
    result = result*g.rankGrid[d] + processor

func localSlot*[L: static[int]](l: Lattice[L]; coords: Coordinates): int =
  ## Dense ordinal on the owning rank. Caller supplies physical coordinates.
  let g = l.geometry
  var stride = 1

  result = 0
  for d in 0..<g.rank:
    var x = componentIndex(coords[d], g.globalDims[d] - 1) mod g.full[d]
    if d == g.checker: x = x div 2
    result += x*stride
    stride *= g.reduced[d]*g.simd[d]

proc shiftedSites*(
  l: Lattice[RemixLanes];
  delta: Coordinates;
  parity: int;
  owners: var seq[int32],
  slots: var seq[int32]
) =
  ## For every site of this rank, find the one that is displaced from it: the
  ## rank that owns it, and its slot there.
  let
    g = l.geometry
    n = l.localSites
  var
    owner = default(array[MaxDimensions, seq[int32]])
    slot = default(array[MaxDimensions, seq[int32]])
    weight = 1
    stride = 1

  # Each coordinate contributes to the owner and to the slot on its own.
  for e in 1..g.rank:
    let d = g.rank - e
    for x in 0..<g.full[d]:
      let y = periodicShift(g.origin[d] + x, delta[d], g.globalDims[d])
      owner[d].add int32((y div g.full[d])*weight)
    weight *= g.rankGrid[d]
  for d in 0..<g.rank:
    for x in 0..<g.full[d]:
      let
        y = periodicShift(g.origin[d] + x, delta[d], g.globalDims[d])
        z = y mod g.full[d]
      slot[d].add int32((if d == g.checker: z div 2 else: z)*stride)
    stride *= g.reduced[d]*g.simd[d]

  # Add up the contributions for every slot.
  owners = newSeq[int32](n)
  slots = newSeq[int32](n)
  var x = default(Coordinates) # of the slot; after the loops that name x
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

    # The next slot, dimension 0 fastest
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
): Coordinates {.semantics: "remix.siteCoordinates".} =
  ## The global coordinates of a site of this lattice. A checkerboard site
  ## needs its field's parity.
  discard componentIndex(ord(index.identity != l.descriptor.identity), 0)
  globalCoords(l, index.slot, parity)

func globalCoords*[L: static[int]](
  c: SiteCoordinates[L];
  index: LaneIndex[L];
  parity: int
): Coordinates {.acceleratorInline.} =
  ## The global coordinates of a site of the lattice of c
  discard componentIndex(ord(index.identity != c.shape.identity), 0)
  coordsAt(c.shape, c, index.slot, int(c.outer)*L, parity)

func globalLinear*[L: static[int]](
  l: Lattice[L];
  index: LaneIndex[L];
  parity: int
): int {.semantics: "remix.siteCoordinates".} =
  ## The global lexicographic index of a site, dimension 0 fastest
  linearAt(l.descriptor, l.descriptor, globalCoords(l, index, parity))

func globalLinear*[L: static[int]](
  c: SiteCoordinates[L];
  index: LaneIndex[L];
  parity: int
): int {.acceleratorInline.} =
  ## The global lexicographic index of a site of the lattice of c
  linearAt(c.shape, c, globalCoords(c, index, parity))

func packedSlot*[L: static[int]](l: Lattice[L]; slot: int): int =
  ## The index in packed order of the site at a dense slot
  let index = siteAt(domain(l, ScalarSite), slot)
  index.outer*L + index.lane

func coordinate*[L: static[int]](
  l: Lattice[L];
  n: LaneIndex[L];
  axis: int,
  parity: int
): int {.semantics: "remix.siteCoordinates".} =
  ## The global coordinate of a site along the axis
  l.globalCoords(n, parity)[componentIndex(axis, l.descriptor.rank - 1)]

func coordinate*[L: static[int]](
  c: SiteCoordinates[L];
  n: LaneIndex[L];
  axis: int,
  parity: int
): int {.acceleratorInline.} =
  ## The global coordinate along the axis of a site of the lattice of c
  c.globalCoords(n, parity)[componentIndex(axis, int(c.shape.rank) - 1)]
