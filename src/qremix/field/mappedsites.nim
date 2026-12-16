#[
file: src/qremix/field/mappedsites.nim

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

## Sites of the lattices of a family in one loop. In a loop over a lattice,
## `n -> coarse` is the site of a coarser lattice of the family that holds the
## site n, for reading views of that lattice, and `fine.sites(x)` gives the
## sites of a finer lattice in the site x. `x.unpack()` gives the sites of a
## packed word one at a time, the sites that a Dense loop visits, and `w[y]`
## is the value of the site y in a packed value w. In a site loop the outliner
## replaces these with maps, which it makes when the loop starts.
##
## Coarse lattices whose sites are blocks of fine ones, and lattices with a
## fifth dimension in front of four, come from Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

# What the body is typed with. The outliner replaces these in site loops.

proc remixOnLattice*[L: static[int]](
  n: PackedIndex[L];
  l: Lattice[L]
): PackedIndex[L] =
  panic("a site moves to another lattice only in a parallel site loop")
  n

proc remixOnLattice*[L: static[int]](
  n: LaneIndex[L];
  l: Lattice[L]
): LaneIndex[L] =
  panic("a site moves to another lattice only in a parallel site loop")
  n

iterator sites*[L: static[int]](
  l: Lattice[L];
  x: PackedIndex[L]
): PackedIndex[L] {.sideEffect.} =
  ## The words of l, a finer lattice of the family of the loop's, in the
  ## block that is the word x, in order. Views of l can be read and written at
  ## them: the blocks of different sites do not overlap.
  panic("the sites of a block need a parallel site loop")
  yield x

iterator sites*[L: static[int]](
  l: Lattice[L];
  x: LaneIndex[L]
): LaneIndex[L] {.sideEffect.} =
  ## The sites of l in the block that is the site x, in order
  panic("the sites of a block need a parallel site loop")
  yield x

iterator unpack*[L: static[int]](
  x: PackedIndex[L]
): LaneIndex[L] {.sideEffect.} =
  ## The sites of the word x, one at a time: those that a Dense loop visits.
  ## On a GPU, whose loops give one site of a word at a time, that is x.
  panic("a word is unpacked only in a parallel site loop")
  yield LaneIndex[L](outer: x.outer, identity: x.identity)

iterator unpack*[L: static[int]](
  x: LaneIndex[L]
): LaneIndex[L] {.sideEffect.} =
  ## A site is its only site.
  panic("a word is unpacked only in a parallel site loop")
  yield x

template `->`*[L: static[int]](
  n: PackedIndex[L];
  l: Lattice[L]
): untyped {.untyped.} =
  ## The word of l that holds the word n. l is a coarser lattice of the family
  ## of the loop's, or has fewer dimensions in front. Views of l can be read
  ## at it, and read at its neighbours with `n -> l -> s.entry`.
  remixOnLattice(n, l)

template `->`*[L: static[int]](
  n: LaneIndex[L];
  l: Lattice[L]
): untyped {.untyped.} =
  ## The site of l that holds the site n
  remixOnLattice(n, l)

# What kernels do instead

func remixDomainOf*[K; L: static[int]](
  d: Domain[K, L];
  l: Lattice[L]
): Domain[K, L] {.untyped.} =
  ## The loop's kind of sites, on another lattice
  Domain[K, L](lattice: l, packed: d.packed)

func remixLaneDomain*[L: static[int]](
  d: Domain[PackedWord, L];
  l: Lattice[L]
): Domain[PackedLane, L] {.untyped.} =
  ## The sites of a word, on a lattice
  Domain[PackedLane, L](lattice: l, packed: true)

func remixLaneDomain*[K: PackedLane|ScalarSite; L: static[int]](
  d: Domain[K, L];
  l: Lattice[L]
): Domain[K, L] {.untyped.} =
  Domain[K, L](lattice: l, packed: d.packed)

proc remixMapOf*[L: static[int]](
  source, target: Lattice[L]
): LatticeMap[L] =
  ## The map of a loop from the sites of source to those of target
  latticeMap(source, target)

func remixShapeOn*[L: static[int]](l: Lattice[L]): SlotShape =
  ## What the slots of the sites of l need
  shapeOf(l.geometry)

func remixReading*[T, M](
  v: KernelView[T, M]
): KernelView[T, M] {.untyped, acceleratorInline.} =
  ## A view read at the sites of a coarser lattice, many of whose sites share
  ## each
  when M isnot Read:
    {.error: "a view read at `n -> lattice` has to be a Read view".}
  v

func remixSourceShape*[L: static[int]](m: LatticeMap[L]): SlotShape =
  ## What the slots of the source's sites need
  m.source

func remixMapSite*[L: static[int]](
  m: LatticeMap[L];
  n: PackedIndex[L]
): PackedIndex[L] {.inline.} =
  mapSite(m, n)

func remixMapSite*[L: static[int]](
  m: LatticeMap[L];
  n: LaneIndex[L]
): LaneIndex[L] {.acceleratorInline.} =
  mapSite(m, n)

iterator remixBlockOf*[L: static[int]](
  m: LatticeMap[L];
  x: PackedIndex[L]
): PackedIndex[L] =
  for n in blockSites(m, x): yield n

iterator remixBlockOf*[L: static[int]](
  m: LatticeMap[L];
  x: LaneIndex[L]
): LaneIndex[L] =
  for n in blockSites(m, x): yield n

iterator remixUnpackOf*[L: static[int]](
  s: SlotShape;
  x: PackedIndex[L]
): LaneIndex[L] =
  for n in unpackSites(s, x): yield n

iterator remixUnpackOf*[L: static[int]](
  s: SlotShape;
  x: LaneIndex[L]
): LaneIndex[L] =
  yield x

# The value of a site in a packed value. A value of one site is its own.

template packedValue[T; L: static[int]](x: Word[T, L]): bool {.untyped.} = true

template packedValue[P, L: static[int]](
  x: PackedComplex[P, L]
): bool {.untyped.} = true

template packedValue[T; N: static[int]](x: Vector[T, N]): bool {.untyped.} =
  packedValue(x.data[0])

template packedValue[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): bool {.untyped.} =
  packedValue(x.data[0][0])

template packedValue[T](x: T): bool {.untyped.} = false

func `[]`*[T; L: static[int]](x: Word[T, L]; y: LaneIndex[L]): T {.untyped.} =
  ## The value of the site y in a packed value, as in `staple[y]` for a site
  ## of `n.unpack()`
  laneValue(x, y.lane)

func `[]`*[P, L: static[int]](
  x: PackedComplex[P, L];
  y: LaneIndex[L]
): Complex[P] {.untyped.} =
  laneValue(x, y.lane)

func `[]`*[T; N, L: static[int]](
  x: Vector[T, N];
  y: LaneIndex[L]
): Vector[laneType(T), N] {.untyped.} =
  when packedValue(x): laneValue(x, y.lane)
  else: x

func `[]`*[T; N, L: static[int]; G](
  x: TaggedMatrix[T, N, G];
  y: LaneIndex[L]
): TaggedMatrix[laneType(T), N, G] {.untyped.} =
  when packedValue(x): laneValue(x, y.lane)
  else: x

func `[]`*[P, L: static[int]](x: Real[P]; y: LaneIndex[L]): Real[P] = x

func `[]`*[P, L: static[int]](x: Complex[P]; y: LaneIndex[L]): Complex[P] = x

func `[]`*[T: SomeNumber|bool; L: static[int]](x: T; y: LaneIndex[L]): T = x

func `[]=`*[T; L: static[int]](
  x: var Word[T, L];
  y: LaneIndex[L];
  v: T
) {.untyped.} =
  ## Set the value of the site y in a packed value.
  putLane(x, y.lane, v)

func `[]=`*[P, L: static[int]](
  x: var PackedComplex[P, L];
  y: LaneIndex[L];
  v: Complex[P]
) {.untyped.} =
  putLane(x, y.lane, v)

func `[]=`*[T, U; N, L: static[int]](
  x: var Vector[T, N];
  y: LaneIndex[L];
  v: Vector[U, N]
) {.untyped.} =
  when packedValue(x): putLane(x, y.lane, v)
  else: x = v

func `[]=`*[T, U; N, L: static[int]; G](
  x: var TaggedMatrix[T, N, G];
  y: LaneIndex[L];
  v: TaggedMatrix[U, N, G]
) {.untyped.} =
  when packedValue(x): putLane(x, y.lane, v)
  else: x = v

func `[]=`*[P, L: static[int]](x: var Real[P]; y: LaneIndex[L]; v: Real[P]) =
  x = v

func `[]=`*[P, L: static[int]](
  x: var Complex[P];
  y: LaneIndex[L];
  v: Complex[P]
) =
  x = v

func `[]=`*[T: SomeNumber|bool; L: static[int]](
  x: var T;
  y: LaneIndex[L];
  v: T
) =
  x = v
