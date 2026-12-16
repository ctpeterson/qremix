#[
file: tests/io/tarrayvalidation.nim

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

## Validate the public raw array reader and writer with malformed metadata,
## exact-size payloads, and an independently specified little-endian sample.
## Arrays of fields must agree with arrays read whole.

import qremix/backend/execution
import qremix/comms/communicator
import qremix/field/transfers
import qremix/io/formats/arrays
import qremix/layout/geometry

import std/dirs
import std/paths
import std/syncio

proc getpid(): cint {.importc: "getpid", header: "<unistd.h>".}

proc descriptor(name, dtype, shape: string): JsonNode {.raises.} =
  let text = "{\"file\":\"" & name & "\",\"dtype\":\"" & dtype &
             "\",\"order\":\"C\",\"byte_order\":\"little\",\"shape\":" &
             shape & "}"
  var tree = parseJson(text)
  tree.root

template invalid(body: untyped) {.untyped.} =
  block:
    var rejected = false
    try: body
    except ErrorCode as code: rejected = code == ValueError
    require(rejected, "expected invalid array metadata or payload")

proc checkFields() {.raises.} =
  ## Two fields, one mask, and the arrays that hold them in C order.
  let
    l = newLattice([4, 8, 8])
    spec = descriptor("fields.bin", "float32", "[2,4,8,8]")
    maskSpec = descriptor("mask.bin", "uint8", "[4,8,8]")
    other = descriptor("fields.bin", "float32", "[2,8,4,8]")
  var
    id = uint64(getpid())
    fields = [l.newField(Real[D]), l.newField(Real[D])]
    missing = false

  broadcast(id)
  let dir = "/tmp/remix-field-arrays-" & $id

  if worldRank() == 0: createDir(path(dir))
  barrier()

  for i in 0..1:
    within Host:
      var v = fields[i].view(WriteDiscard)

      for n in l.sites(Dense):
        let x = l.globalCoords(n, UnsetParity)

        v[n] = makeReal[D](x[2] + 8*(x[1] + 8*(x[0] + 4*i)))
  saveFields(fields, dir, spec)
  if worldRank() == 0:
    let data = readArray[float64](dir, spec)
    var mask: seq[uint8] = @[]

    for i in 0..<512: require(data[i] == float64(i), "C order of fields")
    for i in 0..<256: mask.add(if i mod 3 == 0: 2'u8 else: 0'u8)
    writeArray(dir, maskSpec, mask)
  barrier()

  for i in 0..1: fields[i].fill(makeReal[D](-1))
  loadFields(fields, dir, spec)
  let mask = readMask(l, dir, maskSpec)

  within Host:
    let
      a = fields[0].view(Read)
      b = fields[1].view(Read)
      m = mask.view(Read)

    for n in l.sites(Dense):
      let
        x = l.globalCoords(n, UnsetParity)
        i = x[2] + 8*(x[1] + 8*x[0])

      require(
        a[n] == makeReal[D](i) and b[n] == makeReal[D](256 + i), "field values"
      )
      require(m[n] == makeReal[S](ord(i mod 3 == 0)), "mask values")

  invalid: loadFields(fields, dir, other)
  invalid: loadFields(fields, dir, maskSpec)
  invalid: saveFields(fields, dir, descriptor("f.bin", "uint8", "[2,4,8,8]"))
  try: loadFields(fields, dir, descriptor("no.bin", "float32", "[2,4,8,8]"))
  except ErrorCode as code: missing = code == IOError
  require(missing, "expected a missing file")
  barrier()
  if worldRank() == 0: removeDir(path(dir))

proc check() {.raises.} =
  let
    dir = "/tmp/remix-arrays-" & $getpid()
    file = dir & "/sample.bin"
    spec = descriptor("sample.bin", "float32", "[2]")
    zero = descriptor("empty.bin", "float64", "[0]")
    empty: seq[float64] = @[]
  var bad = parseJson("{}")

  createDir(path(dir))
  defer: removeDir(path(dir))

  for shape in ["[-1]", "[2.5]", "\"2\"", "[9223372036854775807,2]"]:
    invalid: discard arrayMeta(descriptor("sample.bin", "float32", shape))
  for name in ["", "../sample.bin", "sub/../sample.bin", "/sample.bin"]:
    invalid: discard arrayMeta(descriptor(name, "float32", "[2]"))
  invalid: discard arrayMeta(descriptor("sample.bin", "float16", "[2]"))
  invalid: discard arrayMeta(bad.root)
  require(arraySize(descriptor("sample.bin", "float32", "[3,0]")) == 0,
          "empty extent")

  writeArray(dir, spec, [1.0, -2.5], write = false)
  writeFile(file, "\x00\x00\x80\x3f\x00\x00\x20\xc0")
  let data = readArray[float64](dir, spec)

  require(data.len == 2 and data[0] == 1.0 and data[1] == -2.5, "wire values")
  invalid: writeArray(dir, spec, [1'f32])
  invalid: writeArray(dir, spec, [1'u8, 2'u8])
  invalid: discard readArray[uint8](dir, spec)
  require(readFile(file).len == 8, "invalid write changed the old file")
  for length in [7, 9]:
    writeFile(file, newString(length))
    invalid: discard readArray[float32](dir, spec)
  writeArray(dir, zero, empty)
  require(readArray[float64](dir, zero).len == 0, "empty array round trip")

remix.init()
try:
  check()
  checkFields()
except: panic("raw array validation failed\n")
remix.finalize()
