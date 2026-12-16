#[
file: src/qremix/io/sitetypes.nim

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

## The numbers that make up one site of a field. Every plain value has such a
## description, so every file format can hold tensors of any precision and
## rank, integers, arrays, tuples, objects and generator states.

import qremix/backend/execution

type
  NumberKind* = enum
    ## The kinds of numbers in memory and in files. Runs and tables use their
    ## ordinals.
    Float16, Float32, Float64
    Int8, Int16, Int32, Int64
    UInt8, UInt16, UInt32, UInt64

  NumberRun* = object
    ## Adjacent numbers of a site, in memory and in a file.
    field*, offset*: int
    memory*, stored*: int ## Each the ordinal of a NumberKind.
    count*: int

type
  SiteElement* = enum
    ## What the innermost tensor of a site holds.
    RealElement, ComplexElement, RecordElement

  SiteAxis* = object
    ## One tensor index of a site.
    extent*: int
    square*: bool ## A matrix has two axes of this extent.

  SiteType* = object
    ## One site of a field: its size, its tensor axes and the runs of numbers
    ## in it. Packed storage keeps the site's components of leaf bytes apart,
    ## so a run stays inside one.
    bytes*, leaf*: int
    axes*: seq[SiteAxis] ## Starts with the outermost tensor.
    element*: SiteElement
    numbers*: seq[NumberRun]

func width*(kind: int): int =
  ## Bytes in one number of this kind.
  const widths = [2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8]
  widths[kind]

func isFloat*(kind: int): bool = kind <= ord(Float64)

func kindOf[T](t: typedesc[T]): NumberKind {.untyped.} =
  when T is float32: Float32
  elif T is float64: Float64
  elif T is SomeSignedInt:
    when sizeof(T) == 1: Int8
    elif sizeof(T) == 2: Int16
    elif sizeof(T) == 4: Int32
    else: Int64
  else:
    when sizeof(T) == 1: UInt8
    elif sizeof(T) == 2: UInt16
    elif sizeof(T) == 4: UInt32
    else: UInt64

proc add(s: var SiteType; number, site: pointer; kind: NumberKind) =
  let
    offset = int(cast[uint](number) - cast[uint](site))
    code = ord(kind)
    last = s.numbers.len - 1
  # A run has to stay inside one component of a packed site.
  if last >= 0 and s.numbers[last].memory == code:
    let
      run = s.numbers[last]
      size = width(code)
      adjacent = offset == run.offset + run.count*size
    if adjacent and
        (s.leaf == size or offset div s.leaf == run.offset div s.leaf):
      inc s.numbers[last].count
      return
  s.numbers.add(
    NumberRun(offset: offset, memory: code, stored: code, count: 1)
  )

proc addNumbers[T: SomeNumber|bool|char|enum](
  x: var T;
  site: pointer;
  s: var SiteType
) {.untyped.} =
  s.add(addr x, site, kindOf(T))

proc addNumbers(x: var Half; site: pointer; s: var SiteType) =
  s.add(addr x, site, Float16)

proc addNumbers[N: static[int]; T](
  x: var array[N, T];
  site: pointer;
  s: var SiteType
) {.untyped.} =
  for i in 0..<N: addNumbers(x[i], site, s)

proc addNumbers[T: object|tuple](
  x: var T;
  site: pointer;
  s: var SiteType
) {.untyped.} =
  for member in fields(x): addNumbers(member, site, s)

proc addAxes[T: SomeNumber|bool|char|enum](x: T; s: var SiteType) = discard

proc addAxes[T: object|tuple](x: T; s: var SiteType) = s.element = RecordElement

proc addAxes(x: Half; s: var SiteType) = discard

proc addAxes[P: static[int]](x: Real[P]; s: var SiteType) = discard

proc addAxes[P: static[int]](x: Complex[P]; s: var SiteType) =
  s.element = ComplexElement

proc addAxes[N: static[int]; T](x: array[N, T]; s: var SiteType) {.untyped.} =
  s.axes.add SiteAxis(extent: N)
  addAxes(x[0], s)

proc addAxes[T; N: static[int]](x: Vector[T, N]; s: var SiteType) {.untyped.} =
  s.axes.add SiteAxis(extent: N)
  addAxes(x.data[0], s)

proc addAxes[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G];
  s: var SiteType
) {.untyped.} =
  s.axes.add SiteAxis(extent: N, square: true)
  addAxes(x.data[0][0], s)

proc siteType*[T](f: Field[T]): SiteType {.untyped.} =
  ## Describe one site of this field.
  var x = default(T)
  result = SiteType(bytes: sizeof(T), leaf: componentBytes(f))
  addAxes(x, result)
  addNumbers(x, addr x, result)

func onlyFloats*(s: SiteType): bool =
  ## Whether a site holds only floating-point numbers, whose precision a file
  ## may change.
  result = true
  for run in s.numbers: result = result and isFloat(run.memory)

func bytes*(runs: openArray[NumberRun]): int =
  ## Bytes these numbers take up in a file.
  result = 0
  for run in runs: result += run.count*width(run.stored)

func shape*(s: SiteType): seq[int] =
  ## Extents of the site's tensor indices, the outermost first.
  result = @[]
  for axis in s.axes:
    result.add axis.extent
    if axis.square: result.add axis.extent

func stored*(s: SiteType; fields: int; kind: int): seq[NumberRun] =
  ## The numbers of several fields, one field after another at every site.
  ## Tensors of floating-point numbers are stored with the given kind.
  result = @[]
  for i in 0..<fields:
    for run in s.numbers:
      var copy = run
      copy.field = i
      if s.onlyFloats: copy.stored = kind
      result.add copy

func floatKind*(precision: int): int =
  ## The kind of number with the precision H, S or D.
  case precision
  of H: ord(Float16)
  of S: ord(Float32)
  else: ord(Float64)
