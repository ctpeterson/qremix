#[
file: src/qremix/io/arrayio.nim

The MIT License (MIT)

Copyright (c) 2017 James C. Osborn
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

## Raw little-endian C-order arrays for NumPy interchange. Each JSON array
## descriptor supplies its file, dtype, shape, byte_order and order.

import std/json
import std/syncio
import std/paths
import std/dirs

export json

type
  Dtype* = enum dtFloat32, dtFloat64, dtUint8
  ArrayMeta* = object
    file*: string
    dtype*: Dtype
    shape*: seq[int]
    size*, bytes*, width*: int

proc check(ok: bool; message: string) {.raises.} =
  if not ok:
    exc = newException(Exception, message)
    raise ValueError

func width*(kind: Dtype): int =
  case kind
  of dtFloat32: 4
  of dtFloat64: 8
  of dtUint8: 1

proc member*(spec: JsonNode; key: string): JsonNode {.raises.} =
  check(spec.kind == JObject, "array metadata must be an object")
  for name, value in spec.pairs:
    if name == key: return value

  exc = newException(Exception, "missing JSON member " & key)
  raise ValueError

proc arrayShape*(spec: JsonNode): seq[int] {.raises.} =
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

proc arraySize*(spec: JsonNode): int {.raises.} = elements(arrayShape(spec))

proc textMember(spec: JsonNode; key: string): string {.raises.} =
  let val = member(spec, key)

  check(val.kind == JString, "expected a string for " & key)
  val.getStr

proc arrayMeta*(spec: JsonNode): ArrayMeta {.raises.} =
  ## Validate the manifest descriptor and compute its exact payload size.
  result = default(ArrayMeta)
  result.file = textMember(spec, "file")
  check(
    result.file.len > 0 and not isAbsolute(path(result.file)),
    "array file must be relative"
  )

  var component = ""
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
  else: raise ValueError

  result.width = width(result.dtype)
  check(
    result.size <= high(int) div result.width,
    "array byte size exceeds int"
  )
  result.bytes = result.size*result.width

proc readManifest*(dir: string): JsonNode {.raises.} =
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
  ## Conversion precision and byte order are independent of the host.
  let bits =
    if kind == dtFloat64: cast[uint64](value)
    elif kind == dtFloat32: uint64(cast[uint32](float32(value)))
    else: uint64(uint8(value))

  for b in 0..<kind.width: bytes[pos+b] = uint8((bits shr (8*b)) and 255'u64)

func decodeSample*(bytes: openArray[uint8]; pos: int; kind: Dtype): float64 =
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
  let meta = arrayMeta(spec)

  check((T is uint8) == (meta.dtype == dtUint8), "incompatible array type")

  let file = $(path(dir)/path(meta.file))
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
    var payload = newSeq[uint8](meta.bytes)

    for i in 0..<data.len:
      encodeSample(payload, i*meta.width, meta.dtype, float64(data[i]))

    let
      file = path(dir)/path(meta.file)
      parent = file.parentDir

    if ($parent).len > 0: createDir(parent)
    writeFile($file, payload)
