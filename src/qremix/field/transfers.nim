#[
file: src/qremix/field/transfers.nim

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

## Coordinate-preserving transfers between full and checkerboard fields.
## The layout computes the site ordinals. The same local gather/scatter used by
## the halo exchange transfers complete sites in the selected execution context.
##
## pickCheckerboard and setCheckerboard come from Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/field/private/nativeaccess
import qremix/backend/execution
import expressions

proc bufferAlloc(
  bytes: int;
  device: bool
): pointer {.importc: "qcomm_buffer_alloc".}

proc bufferFree(
  p: pointer;
  bytes: int;
  device: bool
) {.importc: "qcomm_buffer_free".}

proc bufferCopy(
  dst: pointer,
  src: pointer;
  bytes: int;
  gpuDst: bool,
  gpuSrc: bool
) {.importc: "qcomm_copy".}

proc mapSites(
  field: pointer,
  wire: pointer,
  indices: pointer;
  count: int,
  bytes: int,
  leaf: int,
  lanes: int;
  device: bool,
  gather: bool
) {.importc: "qcomm_map".}

proc localCopy(
  src: pointer,
  dst: pointer,
  fromIndices: pointer,
  toIndices: pointer;
  count: int,
  bytes: int,
  leaf: int,
  lanes: int;
  device: bool
) {.importc: "qcomm_local".}

func storageSlot[T](f: Field[T]; slot: int): int =
  if f.fieldLayout == Lexicographic: slot
  else: packedSlot(f.lattice, slot)

proc transfer[T](
  dst: var Field[T];
  src: Field[T];
  target: Location
) {.untyped.} =
  let
    a = src.lattice
    b = dst.lattice
    picking = a.geometry.checker < 0 and b.geometry.checker >= 0
    inserting = a.geometry.checker >= 0 and b.geometry.checker < 0
    shortGrid = if inserting: a else: b
    fromTag = if inserting: src.parity else: dst.parity
    n = shortGrid.localSites
  var
    toMap = newSeq[int](n)
    fromMap = newSeq[int](n)

  for i in 0..<n:
    if picking or inserting:
      let x = shortGrid.globalCoords(i, fromTag)
      fromMap[i] = storageSlot(src, if picking: a.localSlot(x) else: i)
      toMap[i] = storageSlot(dst, if inserting: b.localSlot(x) else: i)
    else:
      fromMap[i] = storageSlot(src, i)
      toMap[i] = storageSlot(dst, i)

  atLocation(target):
    let source = src.view(Read)
    var output = fusionWrite(executionContext, dst, inserting)

    let gpu = isDeviceView(source)
    var
      r = cast[pointer](addr fromMap[0])
      w = cast[pointer](addr toMap[0])

    if gpu:
      r = bufferAlloc(n*sizeof(int), true)
      w = bufferAlloc(n*sizeof(int), true)
      bufferCopy(r, addr fromMap[0], n*sizeof(int), true, false)
      bufferCopy(w, addr toMap[0], n*sizeof(int), true, false)

    let
      input = viewBuffer(source)
      dest = viewBuffer(output)
      leaf = componentBytes(src)

    if src.storageLanes == dst.storageLanes:
      localCopy(input, dest, r, w, n, sizeof(T), leaf, src.storageLanes, gpu)
    else:
      # Translate between scalar and interlaced storage through a site buffer.
      let wire = bufferAlloc(n*sizeof(T), gpu)
      mapSites(input, wire, r, n, sizeof(T), leaf, src.storageLanes, gpu, true)
      mapSites(dest, wire, w, n, sizeof(T), leaf, dst.storageLanes, gpu, false)
      bufferFree(wire, n*sizeof(T), gpu)

    if gpu:
      bufferFree(r, n*sizeof(int), true)
      bufferFree(w, n*sizeof(int), true)

proc pickAt[T](
  p: int;
  half: var Field[T];
  full: Field[T];
  target: Location
) {.untyped.} =
  require(p == Even or p == Odd, "pickCheckerboard requires a field parity")
  require(
    full.lattice.geometry.checker < 0 and
      half.lattice.geometry.checker >= 0 and
      half.lattice.geometry.parentIdentity == full.lattice.geometry.identity,
    "checkerboard must belong to the full lattice"
  )

  half.setParity(p)
  transfer(half, full, target)

template pickCheckerboard*[T](
  p: int;
  half: var Field[T];
  full: Field[T]
) {.untyped.} =
  ## Copy sites of parity p into a checkerboard field of the same lattice.
  pickAt(p, half, full, operationLocation())

proc setAt[T](
  full: var Field[T];
  half: Field[T];
  target: Location
) {.untyped.} =
  require(
    full.lattice.geometry.checker < 0 and
      half.lattice.geometry.checker >= 0 and
      full.lattice.geometry.identity == half.lattice.geometry.parentIdentity,
    "checkerboard must belong to the full lattice"
  )
  require(
    half.parity != UnsetParity,
    "setCheckerboard requires a selected source parity"
  )

  transfer(full, half, target)

template setCheckerboard*[T](full: var Field[T]; half: Field[T]) {.untyped.} =
  ## Update the sites selected by the source parity in a full field.
  setAt(full, half, operationLocation())

template copyField*[T](dst: var Field[T]; src: Field[T]) {.untyped.} =
  assignFieldAt(dst, src, operationLocation())

proc convertAt[T](
  src: Field[T];
  layout: FieldLayout;
  target: Location
): Field[T] {.untyped.} =
  result = src.lattice.fieldWithLayout(T, layout)
  assignFieldAt(result, src, target)

template convertLayout*[T](
  src: Field[T];
  layout: FieldLayout
): untyped {.untyped.} =
  ## Copy the source into a new field with the requested storage order.
  convertAt(src, layout, operationLocation())

proc fillAt[T](f: var Field[T]; x: T; target: Location) {.untyped.} =
  let grid = f.lattice

  atLocation(target):
    var v = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): v[n] = x

template fill*[T](f: var Field[T]; value: T) {.untyped.} =
  fillAt(f, value, operationLocation())

proc convertAt[T, U](
  dst: var Field[T];
  src: Field[U];
  target: Location
) {.untyped.} =
  let grid = dst.lattice
  require(grid.geometry.identity == src.lattice.geometry.identity,
          "precision conversion requires the same lattice")
  require(dst.parity == src.parity,
          "precision conversion requires equal parity")
  if sameStorage(dst, src): return

  atLocation(target):
    let v = src.view(Read)
    var w = dst.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = convertPrecision(T, v[n])

template convertField*[T, U](dst: var Field[T]; src: Field[U]) {.untyped.} =
  ## Round each component into the precision of the destination field.
  convertAt(dst, src, operationLocation())
