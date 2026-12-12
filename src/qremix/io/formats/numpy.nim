#[
file: src/qremix/io/formats/numpy.nim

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

## NumPy's .npy files. An array has an axis for every lattice dimension, then
## the tensor indices: a[x, y, z, t, i, j]. Several fields add an axis at the
## front. Sites that are not tensors become structured values.

import qremix/backend/execution
import qremix/io/records
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

import std/strutils

const
  NumpyMagic* = "\x93NUMPY"
  # NumPy's type codes, in the order of NumberKind
  codes = ["f2", "f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8"]

func tuples(dims: openArray[int]): string =
  ## A tuple as Python prints it.
  result = "("
  for i in 0..<dims.len:
    if i > 0: result.add ", "
    result.add $dims[i]
  if dims.len == 1: result.add ","
  result.add ")"

func typeCode(kind: int): string =
  (if width(kind) == 1: "|" else: "<") & codes[kind]

func typeCode(site: SiteType; kind: int): string =
  ## NumPy's name for the values of one site.
  if site.element == RecordElement:
    result = "["
    for i in 0..<site.numbers.len:
      let run = site.numbers[i]
      if i > 0: result.add ", "
      result.add "('f" & $i & "', '" & typeCode(run.stored) & "'"
      if run.count > 1: result.add ", " & tuples([run.count])
      result.add ")"
    result.add "]"
  elif site.element == ComplexElement and kind != ord(Float16):
    result = "'<c" & $(2*width(kind)) & "'"
  else:
    result = "'" & typeCode(kind) & "'"

func indices(site: SiteType; split: bool): seq[int] =
  ## The extents of a site's axes. Complex numbers may be split in two.
  result = @[]
  if site.element != RecordElement:
    for n in site.shape: result.add n
  if site.element == ComplexElement and split: result.add 2

func arrayShape(
  site: SiteType;
  l: Lattice[RemixLanes];
  fields: int;
  split: bool
): seq[int] =
  result = @[]
  if fields > 0: result.add fields
  for n in l.fileDims: result.add n
  for n in site.indices(split): result.add n

func valueKind(site: SiteType; kind: int): int =
  # Integers keep their type.
  if site.onlyFloats: kind else: site.numbers[0].memory

func numpyHeader(site: SiteType; kind: int; shape: seq[int]): string =
  var text = "{'descr': " & typeCode(site, kind) &
             ", 'fortran_order': False, 'shape': " & tuples(shape) & ", }"
  while (10 + text.len) mod 64 != 63: text.add ' '
  text.add '\n'
  result = NumpyMagic
  if text.len < 65536:
    result.add "\x01\x00"
    result.addNumber(uint64(text.len), 2, false)
  else:
    result.add "\x02\x00"
    result.addNumber(uint64(text.len), 4, false)
  result.add text

proc writeNumpy*[T](
  file: SharedFile;
  fs: openArray[Field[T]];
  fields: int;
  precision: int
) {.untyped, raises.} =
  ## Write an array. It has an axis for the fields unless their number is 0.
  let
    l = fs[0].lattice
    site = siteType(fs[0])
    kind = valueKind(
      site,
      if precision != 0: floatKind(precision) else: site.numbers[0].memory
    )
    split = site.element == ComplexElement and kind == ord(Float16)
    head = numpyHeader(site, kind, arrayShape(site, l, fields, split))
  var t = Transfer(
    offset: head.len,
    region: wholeLattice(l, LastAxisFastest),
    numbers: site.stored(1, kind)
  )
  file.put(0, head)
  for i in 0..<fs.len:
    discard store(file, t, toOpenArray(fs, i, i))
    t.offset += t.bytes

func entry(text, key: string): string =
  ## The text of a value in a Python dictionary.
  let start = find(text, "'" & key & "':")
  var depth = 0
  result = ""
  if start < 0: return
  for i in start + key.len + 3..<text.len:
    let c = text[i]
    if depth == 0 and (c == ',' or c == '}'): break
    if c in {'(', '['}: inc depth
    if c in {')', ']'}: dec depth
    if c notin {' ', '"'}: result.add c

proc numpyRecords*(file: SharedFile): seq[FieldRecord] {.raises.} =
  ## The one record of a .npy file, from its header: the type of the values,
  ## the shape and the order of the axes.
  let
    start = file.get(0, 12)
    wide = ord(start[6]) > 1
    lead = if wide: 12 else: 10
    count = number(start, 8, lead - 8, false)
  check(count <= uint64(file.size), "damaged NumPy header")
  let text = file.get(lead, int(count))
  var
    r = FieldRecord(
      format: NumPy,
      datatype: entry(text, "descr"),
      offset: lead + int(count),
      order:
        if entry(text, "fortran_order") == "True": FirstAxisFastest
        else: LastAxisFastest
    )
    n = 0
    inside = false
  r.bigEndian = r.datatype.startsWith("'>")
  for c in entry(text, "shape"):
    if c in '0'..'9':
      check(n < 1 shl 40, "invalid NumPy shape")
      n = 10*n + (ord(c) - ord('0'))
      inside = true
    elif inside:
      r.dims.add n
      n = 0
      inside = false
  @[r]

proc readNumpy*[T](
  file: SharedFile;
  r: FieldRecord;
  fs: var openArray[Field[T]];
  fields: int
) {.untyped, raises.} =
  ## Read an array. It has an axis for the fields unless their number is 0.
  let
    l = fs[0].lattice
    site = siteType(fs[0])
  var
    kind = site.numbers[0].memory
    split = false
  if site.element == RecordElement:
    let expected = typeCode(site, kind).replace(" ", "")
    check(
      r.datatype == expected,
      "the array holds " & r.datatype & " and the field " & expected
    )
  else:
    var code = ""
    for c in r.datatype:
      if c notin {'\'', '<', '>', '|', '='}: code.add c
    if code == "b1": code = "u1"
    split = site.element == ComplexElement and not code.startsWith("c")
    if site.element == ComplexElement and not split:
      code = if code == "c16": "f8" elif code == "c8": "f4" else: ""
    let stored = find(codes, code)
    check(
      stored >= 0 and (site.onlyFloats or stored == kind),
      "the array holds " & r.datatype & ", which the field cannot"
    )
    kind = stored

  let shape = arrayShape(site, l, fields, split)
  check(
    r.dims == shape,
    "the array has the shape " & tuples(r.dims) & ", and the field " &
      tuples(shape)
  )
  check(
    r.order == LastAxisFastest or
      (site.indices(split).len == 0 and fields <= 1),
    "only an array of scalars can be in Fortran's order"
  )
  var t = Transfer(
    offset: r.offset,
    region: wholeLattice(l, r.order),
    numbers: site.stored(1, kind),
    bigEndian: r.bigEndian
  )
  check(
    file.size - t.offset == fs.len*t.bytes,
    "the array is not as long as its header says"
  )
  for i in 0..<fs.len:
    discard load(file, t, toOpenArray(fs, i, i))
    t.offset += t.bytes
