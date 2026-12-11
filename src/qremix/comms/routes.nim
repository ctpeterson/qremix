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
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/memory
import qremix/comms/job
import qremix/comms/packets
import qremix/layout/geometry

const
  # A complemented entry is a word among the received sites. These bits tell
  # how lanes are permuted, and the entry then has the slot for lane 0.
  ExclusiveLanes* = 1 shl 61 ## Lanes are combined by exclusive or.
  RotatedLanes* = 2 shl 61   ## Lanes are rotated.
  # Less than this, the neighbours are in several words, and the entry counts
  # from low(int) where their slots start in the table of mixed words.
  MixedLanes* = -(3 shl 61)

type
  StencilRoute* = ref object
    packets*: Packets
    points, sites: int
    denseSlots: seq[int32] ## By packed slot
    words, mixed: seq[int]
    wordTable*, mixedTable*, parityTable*: Buffer
    slotTables: array[2, nil Buffer] ## For lexicographic and packed fields

func wordEntry(slots: array[RemixLanes, int]; mixed: var seq[int]): int =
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
    result =
      if shift == 0: word
      elif exclusive: first or ExclusiveLanes
      else: first or RotatedLanes
    if received: result = not result
  else:
    result = low(int) + mixed.len
    for slot in slots: mixed.add slot

func slotIn(r: StencilRoute; point, slot: int): int =
  ## The packed slot of a neighbour, complemented if it is received
  const lanes = RemixLanes
  let
    entry = r.words[(point*r.sites + slot) div lanes]
    lane = slot mod lanes
  if entry < MixedLanes: return r.mixed[entry - low(int) + lane]
  let code = if entry < 0: not entry else: entry
  if code < ExclusiveLanes: result = code*lanes + lane
  else:
    let
      first = code and (ExclusiveLanes - 1)
      shift = first mod lanes
      other =
        if code < RotatedLanes: lane xor shift
        else: (lane + shift) mod lanes
    result = first - shift + other
  if entry < 0: result = not result

proc newStencilRoute*(
  l: Lattice[RemixLanes];
  offsets: seq[Coordinates];
  parities: seq[int];
  signature: uint64
): StencilRoute =
  ## Collectively build a route. Its points start from sites of the parities.
  const lanes = RemixLanes
  let
    j = activeJob()
    n = l.localSites
    points = offsets.len
  agree(j, MakingStencil, agreed(n), agreed(points), signature, true)
  if n > (ExclusiveLanes - 1) div points: endJob("invalid stencil dimensions")

  var
    packed = newSeq[int32](n)
    dense = newSeq[int32](n)
  for i in 0..<n:
    packed[i] = int32(l.packedSlot(i))
    dense[packed[i]] = int32(i)

  # A rank asks for a site once, whichever points lead to it. In the order of
  # their packed slots, whole words stay together.
  var
    owners = newSeq[seq[int32]](points)
    places = newSeq[seq[int32]](points)
    among = newSeq[seq[int32]](j.size) # Where a slot's site is among those
    wanted = newSeq[seq[int32]](j.size)
  for k in 0..<points:
    var
      owner: seq[int32] = @[]
      place: seq[int32] = @[]
    shiftedSites(l, offsets[k], parities[k], owner, place)
    for i in 0..<n:
      let r = int(owner[i])
      if r != j.rank:
        if among[r].len == 0: among[r] = newSeq[int32](n)
        among[r][packed[place[i]]] = 1
    owners[k] = owner
    places[k] = place
  for r in 0..<j.size:
    if among[r].len > 0:
      for slot in 0..<n:
        if among[r][slot] != 0:
          among[r][slot] = int32(wanted[r].len)
          wanted[r].add dense[slot]

  let packets = newPackets(l, wanted, newSlots(l))
  finish(packets)
  var
    words: seq[int] = @[]
    mixed: seq[int] = @[]
    lane = default(array[RemixLanes, int])
  for k in 0..<points:
    for word in 0..<n div lanes:
      for i in 0..<lanes:
        let
          site = dense[word*lanes + i]
          owner = int(owners[k][site])
          slot = packed[places[k][site]]
        lane[i] =
          if owner == j.rank: int(slot)
          else: not (receivedFrom(packets, owner) + int(among[owner][slot]))
      words.add wordEntry(lane, mixed)

  var several = false
  for parity in parities: several = several or parity != parities[0]
  StencilRoute(
    packets: packets, points: points, sites: n, denseSlots: dense,
    wordTable: newTable(words), mixedTable: newTable(mixed),
    parityTable: newTable(if several: parities else: @[]),
    words: words, mixed: mixed, slotTables: [nil, nil]
  )

proc slotTable*(r: StencilRoute; packed: bool): Buffer =
  ## The slots of all neighbours, for fields of one or the other layout.
  ## Loops over words do not need it.
  let made = r.slotTables[ord(packed)]
  if made != nil: return made
  let n = r.sites
  var slots = newSeq[int](n*r.points)
  for k in 0..<r.points:
    for slot in 0..<n:
      let
        place = slotIn(r, k, slot)
        site = int(r.denseSlots[slot])
      if packed: slots[k*n + slot] = place
      else:
        slots[k*n + site] =
          if place < 0: place else: int(r.denseSlots[place])
  result = newTable(slots)
  r.slotTables[ord(packed)] = result
