#[
file: src/qremix/io/fieldio.nim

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

## Collective dense field interchange. Channels are the leading dimension
## and the last lattice axis varies fastest on disk. Each MPI rank materializes
## only its local rectangular subarray, independent of field storage order.

import arrayio
import qremix/backend/execution

import std/paths

export arrayio

proc openArrayFile(
  path: cstring;
  nd: int;
  shape: ptr int,
  local: ptr int,
  origin: ptr int;
  width: int,
  channels: int,
  writing: int;
  issue: ptr cint
): pointer {.importc: "qcomm_array_open".}

proc transferChannel(
  file: pointer,
  bytes: pointer;
  samples: int
) {.importc: "qcomm_array_channel".}

proc closeArrayFile(file: pointer) {.importc: "qcomm_array_close".}

proc openFile(
  path: string;
  l: Lattice[RemixLanes];
  kind: Dtype;
  channels: int;
  writing: bool
): pointer {.raises.} =
  var g = l.geometry

  require(g.checker < 0, "dense array files require a full lattice")
  require(path.len > 0 and channels > 0, "empty field path or channel set")
  require(l.localSites <= high(int) div kind.width, "array channel too large")

  var
    name = path
    issue = 0'i32

  result = openArrayFile(
    name.toCString, g.rank,
    addr g.globalDims[0], addr g.full[0], addr g.origin[0],
    kind.width, channels, ord(writing), addr issue
  )
  if issue == 1: raise ValueError
  if issue == 2: raise IOError

func localFileSlot(g: Geometry; allSlot: int): int =
  # Convert a dimension-zero-fastest slot into C-order file coordinates.
  var slot = allSlot

  result = 0
  for d in 0..<g.rank:
    result = result*g.full[d] + slot mod g.full[d]
    slot = slot div g.full[d]

func sampleValue[T: SomeFloat](x: T): float64 = float64(x)

func sampleValue[P: static[int]](x: Real[P]): float64 {.untyped.} = x.toDouble

func fieldValue[T: SomeFloat](t: typedesc[T]; x: float64): T = T(x)

func fieldValue[P: static[int]](
  t: typedesc[Real[P]];
  x: float64
): Real[P] {.untyped.} =
  real[P](x)

proc writeChannel[T](file: pointer; f: Field[T]; kind: Dtype) {.untyped.} =
  let
    l = f.lattice
    g = l.geometry
  var payload = newSeq[uint8](l.localSites*kind.width)

  within Host:
    let v = f.view(Read)

    for n in l.sites(Dense):
      let idx = localFileSlot(g, n.slot)
      encodeSample(payload, idx*kind.width, kind, sampleValue(v[n]))

  transferChannel(file, addr payload[0], l.localSites)

proc readChannel[T](file: pointer; f: var Field[T]; kind: Dtype) {.untyped.} =
  let
    l = f.lattice
    g = l.geometry
  var payload = newSeq[uint8](l.localSites*kind.width)

  transferChannel(file, addr payload[0], l.localSites)

  within Host:
    var v = f.view(WriteDiscard)

    for n in l.sites(Dense):
      let
        idx = localFileSlot(g, n.slot)
        x = decodeSample(payload, idx*kind.width, kind)

      v[n] = fieldValue(T, if kind == dtUint8 and x != 0.0: 1.0 else: x)

proc checkFormat(ok: bool; msg: string) {.raises.} =
  if not ok:
    exc = newException(Exception, msg)
    raise ValueError

proc writeField*[T](
  f: Field[T];
  path: string;
  dtype: Dtype
) {.untyped, raises.} =
  ## Write a real field collectively in global C order, at the given precision.
  checkFormat(dtype != dtUint8, "real channels require a floating file dtype")
  checkFormat(f.storageReady, "cannot save uninitialized field")

  let file = openFile(path, f.lattice, dtype, 1, true)
  writeChannel(file, f, dtype)
  closeArrayFile(file)

proc readField*[T](
  f: var Field[T];
  path: string;
  dtype: Dtype
) {.untyped, raises.} =
  ## Load a real field collectively, converting from the file precision.
  checkFormat(dtype != dtUint8, "real channels require a floating file dtype")

  let file = openFile(path, f.lattice, dtype, 1, false)
  readChannel(file, f, dtype)
  closeArrayFile(file)

proc writeField*[T](f: Field[T]; path: string) {.untyped, raises.} =
  writeField(f, path, if sizeof(T) <= 4: dtFloat32 else: dtFloat64)

proc readField*[T](f: var Field[T]; path: string) {.untyped, raises.} =
  readField(f, path, if sizeof(T) <= 4: dtFloat32 else: dtFloat64)

proc checkShape(
  meta: ArrayMeta;
  l: Lattice[RemixLanes];
  channels: int;
  mask: bool
) {.raises.} =
  let
    g = l.geometry
    prefix = if mask: 0 else: 1

  checkFormat(
    meta.shape.len == g.rank + prefix,
    "array rank differs from field rank"
  )
  if not mask:
    checkFormat(
      meta.shape[0] == channels,
      "array channel count differs from field count"
    )
  for d in 0..<g.rank:
    checkFormat(
      meta.shape[d+prefix] == g.globalDims[d],
      "array axis differs from lattice extent"
    )

proc checkFields[T](
  fs: openArray[Field[T]];
  meta: ArrayMeta
) {.untyped, raises.} =
  checkFormat(
    fs.len > 0 and meta.dtype != dtUint8,
    "empty or non-floating field channel set"
  )

  let l = fs[0].lattice
  checkShape(meta, l, fs.len, false)
  for i in 1..<fs.len:
    checkFormat(
      fs[i].lattice.geometry.identity == l.geometry.identity,
      "field channel domains differ"
    )

proc saveFields*[T](
  fs: openArray[Field[T]];
  dir: string;
  spec: JsonNode
) {.untyped, raises.} =
  ## Write one channel per field to a single distributed array file.
  let meta = arrayMeta(spec)

  checkFields(fs, meta)
  for i in 0..<fs.len:
    checkFormat(fs[i].storageReady, "cannot save uninitialized field")

  let file = openFile(
    $(path(dir)/path(meta.file)), fs[0].lattice, meta.dtype, fs.len, true
  )
  for i in 0..<fs.len: writeChannel(file, fs[i], meta.dtype)
  closeArrayFile(file)

proc loadFields*[T](
  fs: var openArray[Field[T]];
  dir: string;
  spec: JsonNode
) {.untyped, raises.} =
  ## Load each channel of the distributed array into its corresponding field.
  let meta = arrayMeta(spec)

  checkFields(fs, meta)

  let file = openFile(
    $(path(dir)/path(meta.file)), fs[0].lattice, meta.dtype, fs.len, false
  )
  for i in 0..<fs.len: readChannel(file, fs[i], meta.dtype)
  closeArrayFile(file)

proc readMask*(
  l: Lattice[RemixLanes];
  dir: string;
  spec: JsonNode
): Field[Real[S]] {.raises.} =
  ## Read a byte mask as a single-precision field of zeros and ones.
  let meta = arrayMeta(spec)

  checkFormat(meta.dtype == dtUint8, "mask array must use uint8")
  checkShape(meta, l, 1, true)

  result = l.newField(Real[S])
  let file = openFile($(path(dir)/path(meta.file)), l, dtUint8, 1, false)
  readChannel(file, result, dtUint8)
  closeArrayFile(file)
