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

func componentAt(
  p: SitePlaces;
  slot, component: int;
  shape: SiteShape
): uint {.inline.} =
  let offset =
    if p.packed:
      (slot div RemixLanes*shape.bytes + component)*RemixLanes +
        slot mod RemixLanes*shape.leaf
    else: slot*shape.bytes + component
  cast[uint](p.data) + uint(offset)

func slotOf(p: SitePlaces; i: int): int {.inline.} =
  if p.slots == nil: p.first + i
  else: int(cast[ptr UncheckedArray[int32]](p.slots)[p.first + i])

proc moveUnits[T](m: ptr SiteMove; i: int) {.untyped.} =
  let
    s = slotOf(m.source, i)
    t = slotOf(m.target, i)
  var c = 0
  while c < m.shape.bytes:
    let
      source = componentAt(m.source, s, c, m.shape)
      target = componentAt(m.target, t, c, m.shape)
    var b = 0
    while b < m.shape.leaf:
      cast[ptr T](target + uint(b))[] = cast[ptr T](source + uint(b))[]
      b += sizeof(T)
    c += m.shape.leaf

proc moveSite(
  m: ptr SiteMove;
  i: int
) {.exportc: "remix_device_move_site", cdecl.} =
  if m.shape.leaf mod 8 == 0: moveUnits[uint64](m, i)
  elif m.shape.leaf mod 4 == 0: moveUnits[uint32](m, i)
  else: moveUnits[uint8](m, i)

proc startMove*(
  source, target: SitePlaces;
  count: int;
  shape: SiteShape;
  stream: Stream
) =
  ## Start to copy sites on the device.
  if count == 0: return
  var move = SiteMove(source: source, target: target, shape: shape)
  launchKernel(stream, "remix_device_move_site", addr move, count)

proc moveSites*(
  source, target: SitePlaces;
  count: int;
  shape: SiteShape;
  onDevice: bool
) =
  if onDevice:
    let stream = mainStream()
    startMove(source, target, count, shape, stream)
    finish(stream)
  else:
    var move = SiteMove(source: source, target: target, shape: shape)
    shareRange(count, addr move, rangeOf(SiteMove, moveSite), Grain)
