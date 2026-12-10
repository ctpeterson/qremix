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

import qremix/field/private/nativeaccess
import expressions
import qremix/comms/communicator

proc sumSlices(
  data: pointer;
  sites: int,
  components: int,
  lanes: int;
  device: bool,
  integral: bool;
  planes: int;
  planeMap: pointer,
  output: pointer
) {.importc: "remix_sum_slices".}

proc sliceWide[T](
  f: Field[T];
  axis: int;
  target: Location
): seq[T] {.untyped.} =
  let
    lattice = f.lattice
    g = lattice.geometry
    sites = lattice.localSites
    planes = g.full[axis]
    origin = g.origin[axis]

  type Leaf = scalarType(T)
  const
    integral = Leaf is SomeInteger
    components = sizeof(T) div sizeof(float64)

  # A checkerboard cut along its halved dimension can put different numbers
  # of members in adjacent planes. Count the actual parity's physical sites.
  require(sites < high(int) - planes, "slice map length overflows int")
  var
    map = newSeq[int64](planes + 1 + sites)
    cursor = newSeq[int](planes)

  for slot in 0..<sites:
    let plane = lattice.globalCoords(slot, f.parity)[axis] - origin
    inc map[plane+1]
  for p in 0..<planes:
    map[p+1] += map[p]
    cursor[p] = int(map[p])
  for slot in 0..<sites:
    let
      plane = lattice.globalCoords(slot, f.parity)[axis] - origin
      order =
        if f.fieldLayout == Lexicographic: slot else: lattice.packedSlot(slot)

    map[planes + 1 + cursor[plane]] = int64(order)
    inc cursor[plane]

  result = newSeq[T](g.globalDims[axis])
  atLocation(target):
    let v = f.view(Read)

    sumSlices(
      viewBuffer(v),
      sites,
      components,
      f.storageLanes,
      isDeviceView(v),
      integral,
      planes,
      addr map[0],
      addr result[origin]
    )
  when integral: globalSumBuffer(addr result[0], result.len*components, Leaf)
  else: globalSumBuffer(addr result[0], result.len*components, float64)

proc sliceAt[T](
  f: Field[T];
  axis: int;
  target: Location
): seq[wideType(T)] {.untyped.} =
  let l = f.lattice

  require(axis >= 0 and axis < l.geometry.rank, "sliceSum axis out of range")
  type W = wideType(T)
  when T is W: result = sliceWide(f, axis, target)
  else:
    var wide = l.fieldWithLayout(W, f.fieldLayout)

    wide.setParity(f.parity)
    atLocation(target):
      let x = f.view(Read)
      var y = wide.view(WriteDiscard)

      parallel for n in l.sites(Dense): y[n] = widen(x[n])
    result = sliceWide(wide, axis, target)

template sliceSum*[T](f: Field[T]; axis: int): untyped {.untyped.} =
  sliceAt(f, axis, operationLocation())
