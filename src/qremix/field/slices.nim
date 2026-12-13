#[
file: src/qremix/field/slices.nim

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

## Sum over planes perpendicular to a Cartesian axis. Every rank receives the
## result indexed by the physical global coordinate along that axis.
##
## The operation comes from Grid (https://github.com/paboyle/Grid). See
## ATTRIBUTION.md.

import qremix/backend/memory
import qremix/comms/communicator
import qremix/field/partialsums
import qremix/field/private/nativeaccess
import expressions

# Sets of planes kept: those of the Euclidean time direction, or of every
# direction once.
const KeptPlanes = 4

type
  Planes = ref object
    lattice, axis, parity: int
    packed: bool
    largest: int
    members: Buffer ## See sumSites.

  PlaneCache = ref object
    known: seq[Planes] ## The oldest first

let recent = PlaneCache(known: @[])

proc planesOf(l: Lattice[RemixLanes]; axis, parity: int; packed: bool): Planes =
  let g = l.geometry
  for known in uncheckedBorrow(recent.known):
    if known.lattice == g.identity and known.axis == axis and
        known.parity == parity and known.packed == packed: return known

  # A checkerboard cut along its halved dimension can put different numbers
  # of members in adjacent planes. Count the actual parity's physical sites.
  let
    sites = l.localSites
    planes = g.full[axis]
  var
    plane = newSeq[int32](sites)
    map = newSeq[int32](planes + 1 + sites)
    cursor = newSeq[int32](planes)
    largest = 0

  for slot in 0..<sites:
    plane[slot] = int32(l.globalCoords(slot, parity)[axis] - g.origin[axis])
    inc map[plane[slot] + 1]
  for p in 0..<planes:
    largest = max(largest, int(map[p+1]))
    map[p+1] += map[p]

  # The members of each plane, after where every plane starts
  for p in 0..<planes: cursor[p] = map[p]
  for slot in 0..<sites:
    let p = plane[slot]
    map[planes + 1 + cursor[p]] =
      int32(if packed: l.packedSlot(slot) else: slot)
    inc cursor[p]

  result = Planes(
    lattice: g.identity, axis: axis, parity: parity, packed: packed,
    largest: largest, members: newTable(map)
  )
  if recent.known.len == KeptPlanes: recent.known.delete 0
  recent.known.add result

proc sliceWide[T](
  f: Field[T];
  axis: int;
  target: Location
): seq[T] {.untyped.} =
  let
    lattice = f.lattice
    g = lattice.geometry
    planes = planesOf(lattice, axis, f.parity, f.fieldLayout == AoSoA)

  type Leaf = scalarType(T)
  const
    integral = Leaf is SomeInteger
    components = sizeof(T) div sizeof(float64)

  result = newSeq[T](g.globalDims[axis])
  atLocation(target):
    let
      v = f.view(Read)
      onDevice = isDeviceView(v)
    sumSites(
      sitesOf(f, v), lattice.localSites, components, integral, onDevice,
      addr result[g.origin[axis]], g.full[axis], planes.largest,
      open(planes.members, onDevice, Reading)
    )
    close(planes.members, onDevice, Reading)
  when integral: globalSumBuffer(addr result[0], result.len*components, Leaf)
  else: globalSumBuffer(addr result[0], result.len*components, float64)

proc sliceAt[T](
  f: Field[T];
  axis: int;
  target: Location
): seq[wideType(T)] {.untyped.} =
  type W = wideType(T)
  let l = f.lattice

  require(axis >= 0 and axis < l.geometry.rank, "sliceSum axis out of range")
  when T is W: result = sliceWide(f, axis, target)
  else:
    var wide = l.fieldWithLayout(W, f.fieldLayout)

    wide.setParity(f.parity)
    atLocation(target):
      let x = f.view(Read)
      var y = wide.view(WriteDiscard)

      parallel for n in l.sites(Dense): y[n] = wideValue(x[n])
    result = sliceWide(wide, axis, target)

template sliceSum*[T](f: Field[T]; axis: int): untyped {.untyped.} =
  ## The sums of f over the planes perpendicular to axis, as wideType(T), by
  ## global coordinate along it. Every rank has to call it, and gets them all.
  sliceAt(f, axis, operationLocation())
