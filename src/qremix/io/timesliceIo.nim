#[
file: src/qremix/io/timesliceIo.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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

## Collective rectangular binary records in dimension-zero-fastest order.
## A timeslice record stores one spatial plane followed by its four-byte,
## big-endian IEEE CRC-32. The byte offset allows records to share a file.

import qremix/backend/execution
import qremix/comms/communicator
import qremix/io/crc32

type FieldRegion* = object
  domain: Lattice[RemixLanes]
  origin, extent, local, start: Coordinates
  count, volume: int
  signature: uint64

proc regionIo(
  path: cstring;
  nd: int;
  extent, local, start: ptr int;
  width, offset: int;
  writing, checked: bool;
  signature: uint64;
  buffer: pointer;
  checksum: ptr uint32
): cint {.importc: "qcomm_region".}

proc newFieldRegion*(
  l: Lattice[RemixLanes];
  origin, extent: openArray[int]
): FieldRegion =
  ## Select a positive, nonwrapping rectangular region of a full lattice.
  let g = l.geometry
  require(g.checker < 0, "a region requires a full lattice")
  require(origin.len == g.rank and extent.len == g.rank, "region rank differs")
  result = FieldRegion(
    domain: l, volume: 1, count: 1, signature: 14695981039346656037'u64
  )
  for d in 0..<g.rank:
    let
      n = extent[d]
      o = origin[d]
    require(n > 0 and n <= g.globalDims[d] and o >= 0 and
            o <= g.globalDims[d] - n, "region outside lattice")
    result.origin[d] = o
    result.extent[d] = n
    result.start[d] = min(n, max(0, g.origin[d] - o))
    let stop = min(n, max(0, g.origin[d] + g.full[d] - o))
    result.local[d] = stop - result.start[d]
    result.volume *= n
    result.count *= result.local[d]
    for value in [g.globalDims[d], g.rankGrid[d], o, n]:
      result.signature = (result.signature xor uint64(value))*1099511628211'u64

func globalPosition(r: FieldRegion; slot: int): Coordinates =
  var rest = slot
  result = default(Coordinates)
  for d in 0..<r.domain.geometry.rank:
    result[d] = r.origin[d] + r.start[d] + rest mod r.local[d]
    rest = rest div r.local[d]

proc checksum(r: FieldRegion; data: openArray[uint8]; width: int): uint32 =
  # Each contiguous row advances its own contribution through the suffix of
  # the file record. XOR combines all rows independent of rank ordering.
  var sum = 0'u32
  if worldRank() == 0: sum = zeroPadCrc32(InitCrc32, r.volume*width)
  var i = 0
  while i < r.count:
    let x = r.globalPosition(i)
    var
      ordinal = 0
      stride = 1
      crc = 0'u32
    for d in 0..<r.domain.geometry.rank:
      ordinal += (x[d] - r.origin[d])*stride
      stride *= r.extent[d]
    let run = r.local[0]
    for j in i*width..<(i+run)*width: crc = updateCrc32(crc, data[j])
    sum = sum xor zeroPadCrc32(crc, (r.volume - ordinal - run)*width)
    i += run
  finishCrc32(globalXor(sum))

proc bytesFor(r: FieldRegion; width: int; offset: int; checked: bool): int =
  let footer = if checked: 4 else: 0
  require(offset >= 0 and offset <= high(int) - footer and
          r.volume <= (high(int) - offset - footer) div width,
          "binary region exceeds file offset range")
  r.volume*width + footer

proc access(
  r: FieldRegion;
  path: string;
  width, leaf, offset: int;
  writing, checked, bigEndian: bool;
  data: var seq[uint8];
  crc: var uint32
) {.raises.} =
  var
    name = path
    region = r
  require(path.len > 0, "empty region path")
  for c in path: require(c != '\0', "null byte in region path")
  let signature = (r.signature xor uint64(leaf))*1099511628211'u64 xor
                  uint64(ord(bigEndian))
  let status = regionIo(
    name.toCString, r.domain.geometry.rank, addr region.extent[0],
    addr region.local[0], addr region.start[0], width, offset,
    writing, checked, signature, addr data[0], addr crc
  )
  if status == 1: raise ValueError
  if status != 0: raise IOError

proc swapLeaves[T: SomeNumber|enum|bool](x: var T) {.untyped.} =
  let bytes = cast[ptr UncheckedArray[uint8]](addr x)
  for i in 0..<sizeof(T) div 2:
    let opposite = sizeof(T) - 1 - i
    let tmp = bytes[i]
    bytes[i] = bytes[opposite]
    bytes[opposite] = tmp

proc swapLeaves[N: static[int]; T](x: var array[N, T]) {.untyped.} =
  for i in 0..<N: swapLeaves(x[i])

proc swapLeaves[T: object|tuple](x: var T) {.untyped.} =
  for field in fields(x): swapLeaves(field)

proc writeRegion*[T](
  f: Field[T];
  path: string;
  r: FieldRegion;
  offset: int = 0;
  checked: bool = false;
  bigEndian: bool = false
) {.untyped, raises.} =
  ## Write this region at offset. Bytes before and after the record survive.
  require(f.lattice.geometry.identity == r.domain.geometry.identity,
          "region belongs to another lattice")
  discard bytesFor(r, sizeof(T), offset, checked)
  let leaf = componentBytes(f)
  var
    data = newSeq[uint8](max(1, r.count*sizeof(T)))
    crc = 0'u32
  within Host:
    let view = f.view(Read)
    for i in 0..<r.count:
      let pos = r.domain.localSlot(r.globalPosition(i))
      var value = view[siteAt(domain(r.domain, ScalarSite), pos)]
      if bigEndian != defined(bigEndian): swapLeaves(value)
      let bytes = cast[ptr UncheckedArray[uint8]](addr value)
      for j in 0..<sizeof(T): data[i*sizeof(T)+j] = bytes[j]

  if checked: crc = checksum(r, data, sizeof(T))
  access(r, path, sizeof(T), leaf, offset, true, checked, bigEndian, data, crc)

proc readRegion*[T](
  f: var Field[T];
  path: string;
  r: FieldRegion;
  offset: int = 0;
  checked: bool = false;
  bigEndian: bool = false
) {.untyped, raises.} =
  ## Verify the complete record before modifying the field. Unselected sites
  ## retain their values, or start at zero when reading into a fresh field.
  require(f.lattice.geometry.identity == r.domain.geometry.identity,
          "region belongs to another lattice")
  discard bytesFor(r, sizeof(T), offset, checked)
  let leaf = componentBytes(f)
  var
    data = newSeq[uint8](max(1, r.count*sizeof(T)))
    crc = 0'u32
  access(r, path, sizeof(T), leaf, offset, false, checked, bigEndian, data, crc)
  if checked and checksum(r, data, sizeof(T)) != crc: raise ValueError

  let
    initialized = f.storageReady
    partial = r.count != r.domain.localSites
  within Host:
    var view = fusionWrite(executionContext, f, initialized and partial)
    if not initialized and partial:
      for n in r.domain.sites(Dense): view[n] = default(T)
    for i in 0..<r.count:
      let pos = r.domain.localSlot(r.globalPosition(i))
      var value = default(T)
      let bytes = cast[ptr UncheckedArray[uint8]](addr value)
      for j in 0..<sizeof(T): bytes[j] = data[i*sizeof(T)+j]
      if bigEndian != defined(bigEndian): swapLeaves(value)
      view[siteAt(domain(r.domain, ScalarSite), pos)] = value

proc timeRegion(l: Lattice[RemixLanes]; t: int): FieldRegion =
  let axis = l.geometry.rank - 1
  var
    origin = default(Coordinates)
    extent = l.geometry.globalDims
  origin[axis] = t
  extent[axis] = 1
  newFieldRegion(l, origin.toOpenArray(0, axis),
                 extent.toOpenArray(0, axis))

proc timesliceBytes*[T](f: Field[T]): int {.untyped.} =
  ## Size of one spatial record, including the checksum footer.
  bytesFor(timeRegion(f.lattice, 0), sizeof(T), 0, true)

proc writeTimeslice*[T](
  f: Field[T];
  path: string;
  t: int;
  offset: int = 0;
  bigEndian: bool = false
) {.untyped, raises.} =
  writeRegion(f, path, timeRegion(f.lattice, t), offset, true, bigEndian)

proc readTimeslice*[T](
  f: var Field[T];
  path: string;
  t: int;
  offset: int = 0;
  bigEndian: bool = false
) {.untyped, raises.} =
  readRegion(f, path, timeRegion(f.lattice, t), offset, true, bigEndian)
