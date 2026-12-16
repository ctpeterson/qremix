#[
file: src/qremix/io/formats/arrays.nim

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

## Raw little-endian C-order arrays for NumPy interchange. Each JSON array
## descriptor supplies its file, dtype, shape, byte_order and order. Arrays
## of fields have one axis for the fields, then the lattice, then the site.

import qremix/backend/execution
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

import std/json
import std/syncio
import std/paths
import std/dirs

export json

type
  Dtype* = enum
    ## The kinds of elements an array file can hold
    dtFloat32, dtFloat64, dtUint8

type
  ArrayMeta* = object
    ## A descriptor that arrayMeta validated. The file is relative to the
    ## manifest's directory. The array has size elements of width bytes
    ## each, bytes in all.
    file*: string
    dtype*: Dtype
    shape*: seq[int]
    size*, bytes*, width*: int

func width*(kind: Dtype): int =
  ## Bytes in one element.
  case kind
  of dtFloat32: 4
  of dtFloat64: 8
  of dtUint8: 1

proc member*(spec: JsonNode; key: string): JsonNode {.raises.} =
  ## The member key of a JSON object. Fails if it has none.
  check(spec.kind == JObject, "array metadata must be an object")
  for name, value in spec.pairs:
    if name == key: return value

  exc = newException(Exception, "missing JSON member " & key)
  raise ValueError

proc arrayShape*(spec: JsonNode): seq[int] {.raises.} =
  ## The extents in a descriptor's shape. Each is a nonnegative integer.
  let dims = member(spec, "shape")

  check(dims.kind == JArray, "array shape must be an array")
  result = @[]
  for d in dims.items:
    check(
      d.kind == JInt and d.getInt >= 0 and d.getInt <= int64(high(int)),
      "invalid array extent"
    )
    result.add(int(d.getInt))

proc elements(shape: openArray[int]): int {.raises.} =
  for d in shape:
    if d == 0: return 0

  result = 1
  for d in shape:
    check(result <= high(int) div d, "array element count exceeds int")
    result *= d

proc arraySize*(spec: JsonNode): int {.raises.} =
  ## The number of elements in a descriptor's shape.
  elements(arrayShape(spec))

proc textMember(spec: JsonNode; key: string): string {.raises.} =
  let val = member(spec, key)

  check(val.kind == JString, "expected a string for " & key)
  val.getStr

proc arrayMeta*(spec: JsonNode): ArrayMeta {.raises.} =
  ## Validate the manifest descriptor and compute its exact payload size.
  var component = ""
  result = default(ArrayMeta)
  result.file = textMember(spec, "file")
  check(
    result.file.len > 0 and not isAbsolute(path(result.file)),
    "array file must be relative"
  )

  for c in result.file:
    check(c != '\0', "null byte in file name")
    if c == '/':
      check(component != "..", "parent component in array file")
      component = ""
    else: component.add(c)
  check(component != "..", "parent component in array file")

  result.shape = arrayShape(spec)
  result.size = elements(result.shape)
  check(
    textMember(spec, "byte_order") == "little",
    "only little-endian array files are supported"
  )
  check(
    textMember(spec, "order") == "C",
    "only C-order array files are supported"
  )

  case textMember(spec, "dtype")
  of "float32": result.dtype = dtFloat32
  of "float64": result.dtype = dtFloat64
  of "uint8": result.dtype = dtUint8
  else: check(false, "unsupported array dtype " & textMember(spec, "dtype"))

  result.width = width(result.dtype)
  check(
    result.size <= high(int) div result.width,
    "array byte size exceeds int"
  )
  result.bytes = result.size*result.width

proc readManifest*(dir: string): JsonNode {.raises.} =
  ## The object in a directory's manifest.json.
  var tree = parseJson(readFile($(path(dir)/path("manifest.json"))))

  check(
    not tree.hasError and tree.root.kind == JObject,
    "invalid array manifest"
  )
  tree.root

proc encodeSample*(
  bytes: var openArray[uint8];
  pos: int;
  kind: Dtype;
  value: float64
) =
  ## Put a value at pos as an element of this kind, little-endian.
  ## Conversion precision and byte order are independent of the host.
  let bits =
    if kind == dtFloat64: cast[uint64](value)
    elif kind == dtFloat32: uint64(cast[uint32](float32(value)))
    else: uint64(uint8(value))

  for b in 0..<kind.width: bytes[pos+b] = uint8((bits shr (8*b)) and 255'u64)

func decodeSample*(bytes: openArray[uint8]; pos: int; kind: Dtype): float64 =
  ## The value of the little-endian element of this kind at pos.
  var bits = 0'u64

  for b in 0..<kind.width: bits = bits or (uint64(bytes[pos+b]) shl (8*b))

  case kind
  of dtFloat64: cast[float64](bits)
  of dtFloat32: float64(cast[float32](uint32(bits)))
  of dtUint8: float64(bits)

proc readArray*[T: SomeFloat|uint8](
  dir: string;
  spec: JsonNode
): seq[T] {.untyped, raises.} =
  ## Read the entire array on this rank, converting floating-point values to T.
  let
    meta = arrayMeta(spec)
    file = $(path(dir)/path(meta.file))

  check((T is uint8) == (meta.dtype == dtUint8), "incompatible array type")

  var data = readFile(file)

  check(data.len == meta.bytes, "array payload length differs from descriptor")
  result = newSeq[T](meta.size)
  if data.len > 0:
    let p = cast[ptr UncheckedArray[uint8]](data.toCString)

    for i in 0..<meta.size:
      result[i] = T(decodeSample(
        toOpenArray(p, 0, data.len - 1), i*meta.width, meta.dtype
      ))

proc writeArray*[T: SomeFloat|uint8](
  dir: string;
  spec: JsonNode;
  data: openArray[T];
  write: bool = true
) {.untyped, raises.} =
  ## Validate the entire array on this rank. The write flag controls file I/O.
  let meta = arrayMeta(spec)

  check((T is uint8) == (meta.dtype == dtUint8), "incompatible array type")
  check(data.len == meta.size, "array length differs from descriptor")

  if write:
    let
      file = path(dir)/path(meta.file)
      parent = file.parentDir
    var payload = newSeq[uint8](meta.bytes)

    for i in 0..<data.len:
      encodeSample(payload, i*meta.width, meta.dtype, float64(data[i]))

    if ($parent).len > 0: createDir(parent)
    writeFile($file, payload)

func numberKind(kind: Dtype): int =
  case kind
  of dtFloat32: ord(Float32)
  of dtFloat64: ord(Float64)
  of dtUint8: ord(UInt8)

proc arrayTransfer(
  l: Lattice[RemixLanes];
  site: SiteType;
  shape: seq[int];
  meta: ArrayMeta
): Transfer {.raises.} =
  var expected = shape
  for n in l.fileDims: expected.add n
  for n in site.shape: expected.add n
  if site.element == ComplexElement: expected.add 2
  check(
    site.onlyFloats and meta.shape == expected,
    "the array's shape differs from the field's"
  )
  Transfer(
    region: wholeLattice(l, LastAxisFastest),
    numbers: site.stored(1, numberKind(meta.dtype))
  )

proc arrayFile(dir: string; meta: ArrayMeta; access: FileAccess): SharedFile =
  sharedFile($(path(dir)/path(meta.file)), access)

proc saveFields*[T](
  fs: openArray[Field[T]];
  dir: string;
  spec: JsonNode
) {.untyped, raises.} =
  ## Write all fields to one array.
  requireFields(fs)
  let
    meta = arrayMeta(spec)
    file = arrayFile(dir, meta, CreateFile)
  var t = arrayTransfer(fs[0].lattice, siteType(fs[0]), @[fs.len], meta)
  check(meta.dtype != dtUint8, "an array of fields needs real numbers")
  sequester file:
    for i in 0..<fs.len:
      discard store(file, t, toOpenArray(fs, i, i))
      t.offset += t.bytes

proc loadFields*[T](
  fs: var openArray[Field[T]];
  dir: string;
  spec: JsonNode
) {.untyped, raises.} =
  ## Read all fields from one array.
  requireFields(fs)
  let
    meta = arrayMeta(spec)
    file = arrayFile(dir, meta, ReadFile)
  var t = arrayTransfer(fs[0].lattice, siteType(fs[0]), @[fs.len], meta)
  sequester file:
    check(file.size == meta.bytes, "array payload length differs from shape")
    for i in 0..<fs.len:
      discard load(file, t, toOpenArray(fs, i, i))
      t.offset += t.bytes

proc readMask*(
  l: Lattice[RemixLanes];
  dir: string;
  spec: JsonNode
): Field[Real[S]] {.raises.} =
  ## Read an array without an axis for fields as zeros and ones.
  let
    meta = arrayMeta(spec)
    file = arrayFile(dir, meta, ReadFile)
  result = l.newField(Real[S])
  let t = arrayTransfer(l, siteType(result), @[], meta)
  sequester file:
    check(file.size == meta.bytes, "array payload length differs from shape")
    var fields = asArray(result)
    discard load(file, t, fields)
  within Accelerator:
    var mask = result.view(Write)

    parallel for n in l.sites(Dense):
      let x = mask[n]
      mask[n] = makeReal[S](ord(x != makeReal[S](0)))
