#[
file: src/qremix/comms/routes.nim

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

## Where the neighbours of a stencil are. A route has one entry for every
## point and word of sites: the word which holds the neighbours of the word's
## sites, in the field or among the sites that other ranks sent.
##
## Local and halo offsets with lane permutations follow Grid's stencils
## (https://github.com/paboyle/Grid). The axial schedule draws on QUDA's
## shared face halo for different hop lengths (https://github.com/lattice/quda)
## and PETSc's star stencil, which exchanges faces without corners
## (https://petsc.org/). See ATTRIBUTION.md.

import qremix/backend/memory
import qremix/comms/job
import qremix/comms/packets
import qremix/layout/geometry

const
  # An entry is four times the packed slot of the neighbour in lane 0, plus one
  # of these. It is complemented if the neighbours are among received sites.
  StraightLanes* = 0  ## The other lanes follow in order.
  ExclusiveLanes* = 1 ## Their numbers are combined by exclusive or.
  RotatedLanes* = 2   ## They are rotated.
  MixedLanes* = 3     ## They are in several words. Instead of a slot, the entry
                      ## has where theirs start in the table of mixed words.
  LaneKinds* = 4

type
  SitePartition* = ref object
    ## Packed sites or words in two parts: `interior` of them whose
    ## neighbours are all local, then the others
    order*: nil Buffer ## Packed indices: local first, then halo-dependent.
    interior*: int

  NeighbourTable* = ref object
    ## Where neighbours are. Most sites have theirs in the same directions, so
    ## they share rows of offsets.
    rows*, entries*: Buffer

  StencilRoute* = ref object
    ## The neighbours of every point of a stencil, and the packets that bring
    ## those of other ranks
    packets*: Packets
    points, sites: int
    partitions: array[2, nil SitePartition]
    denseSlots: seq[int32] ## By packed slot
    words, mixed: seq[int32]
    wordTable*: NeighbourTable
    mixedTable*, parityTable*: Buffer
    slotTables: array[2, nil NeighbourTable]
      ## For lexicographic and packed fields

func wordEntry(slots: array[RemixLanes, int]; mixed: var seq[int32]): int32 =
  const lanes = RemixLanes
  let
    received = slots[0] < 0
    first = if received: not slots[0] else: slots[0]
    word = first div lanes
    shift = first mod lanes
  var
    exclusive = true
    rotated = true
  for i in 1..<lanes:
    let slot = if received: not slots[i] else: slots[i]
    if slot < 0 or slot div lanes != word:
      exclusive = false
      rotated = false
    else:
      exclusive = exclusive and slot mod lanes == (i xor shift)
      rotated = rotated and slot mod lanes == (i + shift) mod lanes
  if exclusive or rotated:
    let kind =
      if shift == 0: StraightLanes
      elif exclusive: ExclusiveLanes
      else: RotatedLanes
    result = int32(first*LaneKinds + kind)
    if received: result = not result
  else:
    result = int32(mixed.len*LaneKinds + MixedLanes)
    for slot in slots: mixed.add int32(slot)

func slotIn(r: StencilRoute; point, slot: int): int =
  ## The packed slot of a neighbour, complemented if it is received
  const lanes = RemixLanes
  let
    entry = int(r.words[(point*r.sites + slot) div lanes])
    lane = slot mod lanes
    code = if entry < 0: not entry else: entry
    first = code div LaneKinds
    shift = first mod lanes
    kind = code mod LaneKinds
  if kind == MixedLanes: return int(r.mixed[first + lane])
  let other =
    if kind == RotatedLanes: (lane + shift) mod lanes
    else: lane xor shift
  result = first - shift + other
  if entry < 0: result = not result

func local(r: StencilRoute; i: int; words: bool): bool =
  ## A packed word is interior only if every lane of every point is local.
  const lanes = RemixLanes
  let word = if words: i else: i div lanes
  for k in 0..<r.points:
    let entry = int(r.words[k*(r.sites div lanes) + word])
    if entry < 0: return false
    if entry mod LaneKinds != MixedLanes: continue
    let first = entry div LaneKinds
    if words:
      for lane in 0..<lanes:
        if r.mixed[first + lane] < 0: return false
    elif r.mixed[first + i mod lanes] < 0: return false
  true

proc partition*(routes: seq[StencilRoute]; words: bool): SitePartition =
  ## Split the packed sites, or words, into those with only local neighbours
  ## for every route, and the others. Each part stays in order. The order is
  ## nil if either part is empty. A single route keeps its partitions.
  let
    first = routes[0]
    count = if words: first.sites div RemixLanes else: first.sites
    cached = first.partitions[ord(words)]
  if routes.len == 1 and cached != nil: return cached
  var
    indices = newSeq[int32](count)
    past = count
  result = SitePartition()
  for i in 0..<count:
    var inside = true
    for k in 0..<routes.len:
      if not local(routes[k], i, words):
        inside = false
        break
    if inside:
      indices[result.interior] = int32(i)
      inc result.interior
    else:
      dec past
      indices[past] = int32(i)
  if past > 0 and past < count:
    var last = count - 1
    while past < last:
      swap(indices[past], indices[last])
      inc past
      dec last
    result.order = newTable(indices)
  if routes.len == 1: first.partitions[ord(words)] = result

proc partition*(
  routes, mapped: seq[StencilRoute];
  images: seq[seq[int32]];
  words: bool;
  count: int
): SitePartition =
  ## As partition, for a loop over `count` sites or words that also reads the
  ## routes of `mapped` on a coarser lattice, whose sites or words `images`
  ## has for each of the loop's.
  var
    indices = newSeq[int32](count)
    past = count
  result = SitePartition()
  for i in 0..<count:
    var inside = true
    for k in 0..<routes.len:
      if not local(routes[k], i, words):
        inside = false
        break
    if inside:
      for k in 0..<mapped.len:
        if not local(mapped[k], int(images[k][i]), words):
          inside = false
          break
    if inside:
      indices[result.interior] = int32(i)
      inc result.interior
    else:
      dec past
      indices[past] = int32(i)
  if past > 0 and past < count:
    var last = count - 1
    while past < last:
      swap(indices[past], indices[last])
      inc past
      dec last
    result.order = newTable(indices)

proc newNeighbourTable(table: seq[int32]; points, step: int): NeighbourTable =
  ## A table of [point, site], where a site's own entry would be `step` times
  ## its number. Rows have entries less that, which many sites share.
  let n = table.len div points
  var
    rows = newSeq[uint32](n)
    entries: seq[int32] = @[]
    row = newSeq[int32](points)
    count = 0
    size = 64
  while size < 2*n: size *= 2
  var places = newSeq[int32](size) # One more than a row, by its hash
  for i in 0..<n:
    var hash = 0'u32
    for k in 0..<points:
      row[k] = table[k*n + i] - int32(i*step)
      hash = (hash xor cast[uint32](row[k]))*16777619'u32
      hash = hash xor (hash shr 15)
    var
      place = int(hash) mod size
      found = -1
    while places[place] != 0:
      let first = int(places[place] - 1)*points
      var same = true
      for k in 0..<points: same = same and entries[first + k] == row[k]
      if same:
        found = first div points
        break
      place = (place + 1) mod size
    if found < 0:
      found = count
      for k in 0..<points: entries.add row[k]
      inc count
      places[place] = int32(count)
    rows[i] = uint32(found)
  NeighbourTable(rows: newTable(rows), entries: newTable(entries))

type
  AxialShift = object
    axis, step, firstRank, lastRank: int
  Faces = object
    ## One peer's requested physical planes, from either end of its box
    axis, prefix, suffix: int
    pitch, gap: int
    among: seq[int32]

proc axialShifts(
  l: Lattice[RemixLanes];
  offsets: seq[Coordinates]
): seq[AxialShift] =
  ## An empty list selects site routing. An origin is axial on any axis.
  let g = l.geometry
  result = @[]
  for k in 0..<offsets.len:
    var axis = -1
    for d in 0..<g.rank:
      if offsets[k][d] mod g.globalDims[d] != 0:
        if axis >= 0: return @[]
        axis = d
    if axis < 0: axis = 0
    var x = g.origin
    x[axis] = periodicShift(x[axis], offsets[k][axis], g.globalDims[axis])
    let
      first = l.ownerRank(x)
      step = x[axis] mod g.full[axis]
    x[axis] = periodicShift(x[axis], g.full[axis] - 1, g.globalDims[axis])
    result.add AxialShift(
      axis: axis, step: step, firstRank: first, lastRank: l.ownerRank(x)
    )

func faceSlot(f: Faces; site, plane: int): int {.inline.} =
  ## Dense slot with the gap between the two faces removed from each run.
  site - (site div f.pitch + ord(plane >= f.prefix))*f.gap

proc requestFaces(
  g: Geometry;
  f: var Faces;
  dense: seq[int32];
  odd: seq[int];
  wanted: var seq[int32]
) =
  ## Emit the union in packed order. On the halved axis, retain any slot
  ## that straddles an edge and test its physical coordinate below.
  let
    d = f.axis
    scale = if d == g.checker: 2 else: 1
    length = g.full[d] div scale
    left = (f.prefix + scale - 1) div scale
    right = (g.full[d] - f.suffix) div scale
  var
    stride = 1
    wordStride = 1
  for a in 0..<d:
    wordStride *= g.reduced[a]
    stride *= g.reduced[a]*g.simd[a]
  f.pitch = length*stride
  f.gap = max(0, right - left)*stride
  f.among = newSeq[int32](dense.len div f.pitch*(f.pitch - f.gap))

  # Skip all words wholly in the gap. A word's lanes along this axis
  # occupy planes q, q + reduced, ..., q + length - reduced.
  let
    reduced = g.reduced[d]
    skip = max(0, right - left - (length - reduced))
    run = reduced*wordStride
  for group in 0..<g.outer div run:
    for q in 0..<reduced - skip:
      let start = group*run + (if q < left: q else: q + skip)*wordStride
      for word in start..<start + wordStride:
        for lane in 0..<RemixLanes:
          let
            site = int(dense[word*RemixLanes + lane])
            x = site div stride mod length
            plane = if d == g.checker: 2*x + odd[word] else: x
          if plane < f.prefix or plane >= g.full[d] - f.suffix:
            f.among[faceSlot(f, site, plane)] = int32(wanted.len)
            wanted.add int32(site)

type ProjectionGroups = object
  ## Entries with the same projection share the same planes or sites.
  ## No keys means a full exchange, with just one group.
  keys, groups: seq[int]

func group(p: ProjectionGroups; point: int): int {.inline.} =
  if p.keys.len == 0: 0 else: p.groups[point]

proc axialPackets(
  l: Lattice[RemixLanes];
  shifts: seq[AxialShift];
  parities: seq[int];
  packed, dense: seq[int32];
  projections: ProjectionGroups;
  words, mixed: var seq[int32]
): Packets =
  let
    g = l.geometry
    j = activeJob()
  var
    faces = newSeq[Faces](j.size*max(1, projections.keys.len))
    wanted = newSeq[seq[int32]](j.size)
    odd: seq[int] = @[]

  # Translating a rank's box by any distance on one axis covers a suffix
  # of one box and possibly a prefix of the next. Only this axis changes
  # rank coordinate, so no other axis can reach the same remote peer.
  # Taking the largest prefix and suffix thus unions all the requests,
  # even for a hop over many ranks, or both signs going to the same peer.
  for k in 0..<shifts.len:
    let
      s = shifts[k]
      d = s.axis
      base = j.size*projections.group(k)
      a = base + s.firstRank
      b = base + s.lastRank
    if s.firstRank != j.rank:
      faces[a].axis = d
      faces[a].suffix = max(faces[a].suffix, g.full[d] - s.step)
    if s.lastRank != j.rank and s.step != 0:
      faces[b].axis = d
      faces[b].prefix = max(faces[b].prefix, s.step)
    if d == g.checker and odd.len == 0:
      # Recover source parity from this point's output parity. All lanes
      # of a word have the same low bit on the halved axis. Its local
      # extent is even, so moving to a peer along it preserves that bit.
      let source = parities[k] xor (s.step and 1)
      odd = newSeq[int](g.outer)
      for w in 0..<g.outer:
        odd[w] = l.globalCoords(int(dense[w*RemixLanes]), source)[d] and 1
  for i in 0..<faces.len:
    if faces[i].prefix + faces[i].suffix > 0:
      let
        r = i mod j.size
        first = wanted[r].len
        base = (i div j.size)*l.localSites
      requestFaces(g, faces[i], dense, odd, wanted[r])
      if base > 0:
        for k in first..<wanted[r].len: wanted[r][k] += int32(base)

  result = newPackets(l, wanted, newSlots(l), projections.keys)
  finish(result)

  # Only the shifted coordinate changes in dense order. Compute each
  # neighbour directly, without owner and slot tables per point and site.
  var lane = default(array[RemixLanes, int])
  for k in 0..<shifts.len:
    let
      s = shifts[k]
      faceBase = j.size*projections.group(k)
      d = s.axis
      scale = if d == g.checker: 2 else: 1
      length = g.full[d] div scale
    var
      stride = 1
      start = default(array[RemixLanes, int])
    for a in 0..<d: stride *= g.reduced[a]*g.simd[a]

    # In dense order a lane's coordinate is its offset in word zero
    # plus the coordinate of lane zero in this word.
    for i in 0..<RemixLanes: start[i] = int(dense[i]) div stride mod length
    for w in 0..<g.outer:
      let
        base = w*RemixLanes
        x = int(dense[base]) div stride mod length
        bit = if d == g.checker: odd[w] else: 0
        # The destination low bit and the shift give the advance in
        # checkerboard slots. The source low bit selects the physical face.
        advance =
          if d == g.checker: (s.step + (bit xor (s.step and 1))) div 2
          else: s.step
      for i in 0..<RemixLanes:
        let
          y = x + start[i] + advance
          cross = y >= length
          peer = if cross: s.lastRank else: s.firstRank
          wrap = if cross: length else: 0
          there = int(dense[base + i]) + (advance - wrap)*stride
        if peer == j.rank: lane[i] = int(packed[there])
        else:
          let plane = scale*(y - wrap) + bit
          let slot = faceSlot(faces[faceBase + peer], there, plane)
          lane[i] = not (receivedFrom(result, peer) +
                         int(faces[faceBase + peer].among[slot]))
      words.add wordEntry(lane, mixed)

proc sitePackets(
  l: Lattice[RemixLanes];
  offsets: seq[Coordinates];
  parities: seq[int];
  packed, dense: seq[int32];
  projections: ProjectionGroups;
  words, mixed: var seq[int32]
): Packets =
  const lanes = RemixLanes
  let
    j = activeJob()
    n = l.localSites
    points = offsets.len
  var
    owners = newSeq[seq[int32]](points)
    places = newSeq[seq[int32]](points)
    among = newSeq[seq[int32]](j.size*max(1, projections.keys.len))
    wanted = newSeq[seq[int32]](j.size)
    lane = default(array[RemixLanes, int])

  # A rank asks for a site once, whichever points lead to it. In the order of
  # their packed slots, whole words stay together.
  for k in 0..<points:
    var
      owner: seq[int32] = @[]
      place: seq[int32] = @[]
    shiftedSites(l, offsets[k], parities[k], owner, place)
    for i in 0..<n:
      let r = int(owner[i])
      if r != j.rank:
        let group = j.size*projections.group(k) + r
        if among[group].len == 0: among[group] = newSeq[int32](n)
        among[group][packed[place[i]]] = 1
    owners[k] = owner
    places[k] = place
  for i in 0..<among.len:
    if among[i].len > 0:
      let
        r = i mod j.size
        base = int32((i div j.size)*n)
      for slot in 0..<n:
        if among[i][slot] != 0:
          among[i][slot] = int32(wanted[r].len)
          wanted[r].add base + dense[slot]

  # The entry of every point and word
  result = newPackets(l, wanted, newSlots(l), projections.keys)
  finish(result)
  for k in 0..<points:
    let base = j.size*projections.group(k)
    for word in 0..<n div lanes:
      for i in 0..<lanes:
        let
          site = dense[word*lanes + i]
          owner = int(owners[k][site])
          slot = packed[places[k][site]]
        lane[i] =
          if owner == j.rank: int(slot)
          else:
            not (receivedFrom(result, owner) + int(among[base + owner][slot]))
      words.add wordEntry(lane, mixed)

proc newStencilRoute*(
  l: Lattice[RemixLanes];
  offsets: seq[Coordinates];
  parities: seq[int];
  signature: uint64;
  keys: seq[int] = @[]
): StencilRoute =
  ## Collectively build a route. Its points start from sites of the parities.
  const lanes = RemixLanes
  let
    j = activeJob()
    n = l.localSites
    points = offsets.len
  var
    packed = newSeq[int32](n)
    dense = newSeq[int32](n)
    words: seq[int32] = @[]
    mixed: seq[int32] = @[]
    several = false
  agree(j, MakingStencil, agreed(n), agreed(points), signature, true)
  # Entries less a site's own stay within 32 bits.
  if n > (1 shl 28) div points: endJob("too many sites for a stencil")

  var projections = ProjectionGroups(keys: @[], groups: @[])
  for key in keys:
    var group = projections.keys.find(key)
    if group < 0:
      group = projections.keys.len
      projections.keys.add key
    projections.groups.add group

  # Packed slots by site, and sites by packed slot
  for i in 0..<n:
    packed[i] = int32(l.packedSlot(i))
    dense[packed[i]] = int32(i)

  let
    shifts = axialShifts(l, offsets)
    packets =
      if shifts.len > 0:
        axialPackets(
          l, shifts, parities, packed, dense, projections, words, mixed
        )
      else:
        sitePackets(
          l, offsets, parities, packed, dense, projections, words, mixed
        )
  for parity in parities: several = several or parity != parities[0]
  StencilRoute(
    packets: packets, points: points, sites: n, denseSlots: dense,
    wordTable: newNeighbourTable(words, points, LaneKinds*lanes),
    mixedTable: newTable(mixed),
    parityTable: newTable(if several: parities else: @[]),
    words: words, mixed: mixed, slotTables: [nil, nil]
  )

proc slotTable*(r: StencilRoute; packed: bool): NeighbourTable =
  ## The slots of all neighbours, for fields of one or the other layout.
  ## Loops over words do not need it.
  let
    made = r.slotTables[ord(packed)]
    n = r.sites
  if made != nil: return made
  var slots = newSeq[int32](n*r.points)
  for k in 0..<r.points:
    for slot in 0..<n:
      let
        place = slotIn(r, k, slot)
        site = int(r.denseSlots[slot])
      if packed: slots[k*n + slot] = int32(place)
      else:
        slots[k*n + site] =
          if place < 0: int32(place) else: r.denseSlots[place]
  result = newNeighbourTable(slots, r.points, 1)
  r.slotTables[ord(packed)] = result
