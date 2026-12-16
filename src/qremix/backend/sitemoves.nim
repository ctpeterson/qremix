#[
file: src/qremix/backend/sitemoves.nim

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

## Copies of sites between the storage of fields and packets. Packed storage
## interleaves the sites of a word at each numeric component.

import qremix/backend/kernels
import qremix/layout/geometry

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  SiteShape* = object
    ## The bytes of a site, and of each of its numeric components
    bytes*, leaf*: int

  SitePlaces* = object
    ## Where some sites are
    data*, slots: Address
    first: int
    packed*: bool

  SiteMove = object
    source, target: SitePlaces
    shape: SiteShape

func places*(data: Address; packed = false): SitePlaces =
  ## Sites in the order of their storage
  SitePlaces(data: data, slots: nil, packed: packed)

func at*(p: SitePlaces; slots: Address): SitePlaces =
  ## The sites in a table of slots, which are 32-bit integers
  result = p
  result.slots = slots

func after*(p: SitePlaces; n: int): SitePlaces =
  ## The sites without the first few
  result = p
  result.first += n

func siteAt(
  p: SitePlaces;
  slot: int;
  shape: SiteShape
): uint {.acceleratorInline.} =
  ## Where the first component of a site is
  let offset =
    if p.packed:
      (slot div RemixLanes)*shape.bytes*RemixLanes +
        (slot mod RemixLanes)*shape.leaf
    else: slot*shape.bytes
  cast[uint](p.data) + uint(offset)

func strideOf(
  p: SitePlaces;
  shape: SiteShape
): uint {.acceleratorInline.} =
  ## The distance between two components of a site
  uint(if p.packed: RemixLanes*shape.leaf else: shape.leaf)

func slotOf*(p: SitePlaces; i: int): int {.acceleratorInline.} =
  if p.slots == nil: p.first + i
  else: int(cast[ptr UncheckedArray[int32]](p.slots)[p.first + i])

proc moveUnits[T](m: ptr SiteMove; i: int) {.untyped, acceleratorInline.} =
  let
    ahead = strideOf(m.source, m.shape)
    onward = strideOf(m.target, m.shape)
  var
    source = siteAt(m.source, slotOf(m.source, i), m.shape)
    target = siteAt(m.target, slotOf(m.target, i), m.shape)
    c = 0
  while c < m.shape.bytes:
    var b = 0
    while b < m.shape.leaf:
      cast[ptr T](target + uint(b))[] = cast[ptr T](source + uint(b))[]
      b += sizeof(T)
    source += ahead
    target += onward
    c += m.shape.leaf

proc moveSite(
  m: ptr SiteMove;
  i: int
) {.exportc: "remix_device_move_site", cdecl.} =
  if m.shape.leaf mod 8 == 0: moveUnits[uint64](m, i)
  elif m.shape.leaf mod 4 == 0: moveUnits[uint32](m, i)
  else: moveUnits[uint8](m, i)

proc copyMemory(
  to: Address,
  source: Address;
  bytes: csize_t
): Address {.importc: "memcpy", header: "<string.h>".}

proc moveWord[T](m: ptr SiteMove; i: int): bool {.untyped, inline.} =
  ## Copy the sites of a whole word at once, if the next ones are.
  let first = slotOf(m.target, i)
  if first mod RemixLanes != 0: return false
  var
    sources {.noinit.}: array[RemixLanes, ptr UncheckedArray[T]]
    same = true
  let start = slotOf(m.source, i)
  for lane in 0..<RemixLanes:
    if slotOf(m.target, i + lane) != first + lane: return false
    let slot = slotOf(m.source, i + lane)
    same = same and slot == start + lane
    sources[lane] =
      cast[ptr UncheckedArray[T]](siteAt(m.source, slot, m.shape))
  let target =
    cast[ptr UncheckedArray[T]](siteAt(m.target, first, m.shape))
  if same and start mod RemixLanes == 0:
    discard copyMemory(
      target, sources[0], csize_t(RemixLanes*m.shape.bytes)
    )
  else:
    var c = 0
    while c < RemixLanes*(m.shape.bytes div sizeof(T)):
      for lane in 0..<RemixLanes: target[c + lane] = sources[lane][c]
      c += RemixLanes
  true

proc moveSiteApart[T](m: ptr SiteMove; i: int) {.untyped, noinline.} =
  ## moveUnits as a call: inlined into the loop below, it slows the copies of
  ## whole words there by a twentieth.
  moveUnits[T](m, i)

proc moveRange[T](m: ptr SiteMove; first, past: int) {.untyped.} =
  let words = m.source.packed and m.target.packed and
    m.shape.leaf == sizeof(T)
  var i = first
  while i < past:
    if words and i + RemixLanes <= past and moveWord[T](m, i): i += RemixLanes
    else:
      moveSiteApart[T](m, i)
      inc i

proc moveHostSites(m: ptr SiteMove; first, past: int) {.cdecl.} =
  if m.shape.leaf mod 8 == 0: moveRange[uint64](m, first, past)
  elif m.shape.leaf mod 4 == 0: moveRange[uint32](m, first, past)
  else: moveRange[uint8](m, first, past)

proc startMove*(
  source: SitePlaces,
  target: SitePlaces;
  count: int;
  shape: SiteShape;
  stream: Stream
) =
  ## Start to copy sites on the device.
  if count == 0: return
  var move = SiteMove(source: source, target: target, shape: shape)
  launchKernel(stream, "remix_device_move_site", addr move, count)

proc moveSites*(
  source: SitePlaces,
  target: SitePlaces;
  count: int;
  shape: SiteShape;
  onDevice: bool
) =
  ## Copy sites, on the device or with the host's threads, and wait until
  ## they are copied.
  if onDevice:
    let stream = mainStream()
    startMove(source, target, count, shape, stream)
    finish(stream)
  else:
    var move = SiteMove(source: source, target: target, shape: shape)
    shareRange(count, addr move, cast[RangeBody](moveHostSites), Grain)
