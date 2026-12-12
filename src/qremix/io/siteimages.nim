#[
file: src/qremix/io/siteimages.nim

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

## Translate sites between the storage of fields and their image in a file.
## One pass over each site changes the precision and byte order of its
## numbers, takes it out of its SIMD word and computes its checksums.

import qremix/backend/threads
import qremix/field/tensors/half
import qremix/io/crc32
import qremix/io/regions
import qremix/io/sitetypes
import qremix/layout/geometry

import std/atomics
import std/bitops

type
  Checks* = enum
    ## Checksums to compute over the stored bytes.
    NoChecks, SiteChecks, WordChecks, MilcChecks, StreamChecks

  SiteSums* = object
    ## Checksums of a whole record. Each rank starts with its own sites.
    siteA*, siteB*: uint32 ## SciDAC: the CRC-32 of every site, rotated
    milcA*, milcB*: uint32 ## MILC: every 32-bit word, rotated
    stream*: uint32 ## CRC-32 of the bytes in order, without its constants
    words*: uint32  ## NERSC: the sum of all 32-bit words

type
  SiteStorage* = object
    ## A field's storage on the host. Its sites are packed in words of
    ## `lanes`. A site has `bytes` bytes, in components of `leaf` bytes.
    data*: pointer
    lanes*, bytes*, leaf*: int

  CopyNumbers = proc(
    memory: uint;
    stride: int;
    image: uint;
    count: int;
    swapped: bool
  ) {.nimcall.}

  Run = object
    ## Adjacent numbers of a site
    copy: CopyNumbers
    start: uint ## Where the first one of slot 0 is
    lanes, wordBytes, leaf, stride, count, length: int

  SiteImages* = object
    ## Moves this rank's sites of some region. Those along the first axis of
    ## the file are a row of its image.
    region: FieldRegion
    dense, packed: seq[int]
    runs: seq[Run]
    swapped, writing: bool
    checks: Checks
    rank, parity, siteBytes, width: int
    local, start, weight, first: Coordinates
    rows*, rowBytes*: int ## On this rank

type ImageJob = object
  ## What the threads share while they copy rows
  images: ptr SiteImages
  image: uint
  first: int
  sums: ptr SiteSums

# Numbers as words of bits, with their bytes swapped, and as other kinds

func toWord(x: uint8): uint8 = x
func toWord(x: uint16): uint16 = x
func toWord(x: uint32): uint32 = x
func toWord(x: uint64): uint64 = x
func toWord(x: Half): uint16 = x.bits
func toWord(x: float32): uint32 = cast[uint32](x)
func toWord(x: float64): uint64 = cast[uint64](x)

func fromWord(w: uint8; t: typedesc[uint8]): uint8 = w
func fromWord(w: uint16; t: typedesc[uint16]): uint16 = w
func fromWord(w: uint32; t: typedesc[uint32]): uint32 = w
func fromWord(w: uint64; t: typedesc[uint64]): uint64 = w
func fromWord(w: uint16; t: typedesc[Half]): Half = Half(bits: w)
func fromWord(w: uint32; t: typedesc[float32]): float32 = cast[float32](w)
func fromWord(w: uint64; t: typedesc[float64]): float64 = cast[float64](w)

func swapBytes(w: uint8): uint8 = w
func swapBytes(w: uint16): uint16 = byteSwap(w)
func swapBytes(w: uint32): uint32 = byteSwap(w)
func swapBytes(w: uint64): uint64 = byteSwap(w)

func converted[To, From](x: From; t: typedesc[To]): To {.untyped.} =
  when To is From: x
  elif From is Half: To(toSingle(x))
  elif To is Half:
    when From is uint8: toHalf(float32(x)) else: toHalf(x)
  else: To(x)

# The numbers in a file need not be aligned.

proc copyOut[Memory, Stored](
  memory: uint;
  stride: int;
  image: uint;
  count: int;
  swapped: bool
) {.untyped, nimcall.} =
  var
    source = memory
    target = image
  for i in 0..<count:
    var word = toWord(converted(cast[ptr Memory](source)[], Stored))
    if swapped: word = swapBytes(word)
    copyMem(cast[pointer](target), addr word, sizeof(Stored))
    source += uint(stride)
    target += uint(sizeof(Stored))

proc copyIn[Memory, Stored](
  memory: uint;
  stride: int;
  image: uint;
  count: int;
  swapped: bool
) {.untyped, nimcall.} =
  var
    target = memory
    source = image
  for i in 0..<count:
    var word = toWord(default(Stored))
    copyMem(addr word, cast[pointer](source), sizeof(Stored))
    if swapped: word = swapBytes(word)
    cast[ptr Memory](target)[] = converted(fromWord(word, Stored), Memory)
    target += uint(stride)
    source += uint(sizeof(Stored))

proc copier(memory, stored: int; writing: bool): CopyNumbers =
  template copies(M, S: untyped): untyped {.untyped.} =
    (if writing: copyOut[M, S] else: copyIn[M, S])

  let pair = (memory, stored)
  if memory == stored:
    case width(memory)
    of 1: return copies(uint8, uint8)
    of 2: return copies(uint16, uint16)
    of 4: return copies(uint32, uint32)
    else: return copies(uint64, uint64)

  if pair == (ord(Float16), ord(Float32)): copies(Half, float32)
  elif pair == (ord(Float16), ord(Float64)): copies(Half, float64)
  elif pair == (ord(Float32), ord(Float16)): copies(float32, Half)
  elif pair == (ord(Float32), ord(Float64)): copies(float32, float64)
  elif pair == (ord(Float64), ord(Float16)): copies(float64, Half)
  elif pair == (ord(Float64), ord(Float32)): copies(float64, float32)
  elif pair == (ord(Float16), ord(UInt8)): copies(Half, uint8)
  elif pair == (ord(Float32), ord(UInt8)): copies(float32, uint8)
  elif pair == (ord(Float64), ord(UInt8)): copies(float64, uint8)
  elif pair == (ord(UInt8), ord(UInt32)): copies(uint8, uint32)
  else: panic("a file cannot hold numbers of this kind for the field\n")

proc newSiteImages*(
  region: FieldRegion;
  numbers: seq[NumberRun];
  fields: seq[SiteStorage];
  swapped: bool;
  checks: Checks;
  writing: bool
): SiteImages =
  ## Prepare to move this rank's sites of a region between the storage of
  ## fields and their image, where the numbers are as the file stores them.
  ## Swapped numbers change byte order. Writing goes from fields to image.
  var
    volume = 1
    entries = 0
  result = SiteImages(
    region: region, dense: region.dense, packed: region.packed, runs: @[],
    swapped: swapped, writing: writing, checks: checks, rank: region.rank,
    parity: region.parity, siteBytes: bytes(numbers), width: region.local[0],
    local: region.local, start: region.start, rows: 1
  )
  result.rowBytes = result.width*result.siteBytes
  for d in 0..<result.rank:
    result.weight[d] = volume
    result.first[d] = entries
    volume *= region.extent[d]
    # One parity's sites are every other one of the row in memory.
    entries += region.local[d]*(if d == 0 and result.parity >= 0: 2 else: 1)
    if d > 0 or region.local[0] == 0: result.rows *= region.local[d]

  for n in numbers:
    let
      f = fields[n.field]
      size = width(n.memory)
      component = n.offset div f.leaf
    result.runs.add Run(
      copy: copier(n.memory, n.stored, writing),
      start: cast[uint](f.data) +
        uint(component*f.leaf*f.lanes + n.offset mod f.leaf),
      lanes: f.lanes, wordBytes: f.bytes*f.lanes, leaf: f.leaf,
      stride: if f.leaf == size: f.lanes*size else: size,
      count: n.count, length: n.count*width(n.stored)
    )

proc copySite(s: ptr SiteImages; site: uint; dense, packed: int) =
  var image = site
  for i in 0..<s.runs.len:
    let
      run = addr s.runs[i]
      memory =
        if run.lanes == 1: dense*run.wordBytes
        else: packed div run.lanes*run.wordBytes + packed mod run.lanes*run.leaf
    run.copy(run.start + uint(memory), run.stride, image, run.count, s.swapped)
    image += uint(run.length)

func word(address: uint; swapped: bool): uint32 {.inline.} =
  result = 0
  copyMem(addr result, cast[pointer](address), 4)
  if swapped: result = byteSwap(result)

proc check(s: ptr SiteImages; site: uint; position: int; sums: var SiteSums) =
  let n = s.siteBytes div 4
  case s.checks
  of SiteChecks:
    let crc = finishCrc32(
      updateCrc32(InitCrc32, cast[pointer](site), s.siteBytes)
    )
    sums.siteA = sums.siteA xor rotateLeftBits(crc, position mod 29)
    sums.siteB = sums.siteB xor rotateLeftBits(crc, position mod 31)
  of WordChecks:
    for k in 0..<n: sums.words += word(site + uint(4*k), s.swapped)
  of MilcChecks:
    var
      a = position*n mod 29
      b = position*n mod 31
    for k in 0..<n:
      let w = word(site + uint(4*k), s.swapped)
      sums.milcA = sums.milcA xor rotateLeftBits(w, a)
      sums.milcB = sums.milcB xor rotateLeftBits(w, b)
      a = if a == 28: 0 else: a + 1
      b = if b == 30: 0 else: b + 1
  of NoChecks, StreamChecks: discard

proc copyRow(s: ptr SiteImages; image: uint; row: int; sums: var SiteSums) =
  let
    denseTable = cast[ptr UncheckedArray[int]](addr s.dense[0])
    packedTable = cast[ptr UncheckedArray[int]](addr s.packed[0])
  var
    rest = row
    dense = 0
    packed = 0
    position = s.start[0]
    odd = s.parity
  for d in 1..<s.rank:
    let x = rest mod s.local[d]
    rest = rest div s.local[d]
    dense += denseTable[s.first[d] + x]
    packed += packedTable[s.first[d] + x]
    position += (s.start[d] + x)*s.weight[d]
    odd += s.start[d] + x

  for i in 0..<s.width:
    let
      site = image + uint(i*s.siteBytes)
      x = if s.parity < 0: i else: 2*i + (odd and 1)
      here = dense + denseTable[x]
      there = packed + packedTable[x]
    if s.writing: copySite(s, site, here, there)
    check(s, site, position + i, sums)
    if not s.writing: copySite(s, site, here, there)

  if s.checks == StreamChecks:
    let crc = updateCrc32(0, cast[pointer](image), s.rowBytes)
    sums.stream = sums.stream xor zeroPadCrc32(
      crc, (s.region.sites - position - s.width)*s.siteBytes
    )

proc add(sums: var SiteSums; part: SiteSums) =
  ## Threads can do this together.
  discard atomicFetchXor(sums.siteA, part.siteA)
  discard atomicFetchXor(sums.siteB, part.siteB)
  discard atomicFetchXor(sums.milcA, part.milcA)
  discard atomicFetchXor(sums.milcB, part.milcB)
  discard atomicFetchXor(sums.stream, part.stream)
  discard atomicFetchAdd(sums.words, part.words)

proc copyRows*(
  s: ptr SiteImages;
  image: pointer;
  first: int,
  past: int;
  sums: ptr SiteSums
) =
  ## Copy rows between the fields and their image, and add to its checksums.
  ## Any thread can do this.
  var part = default(SiteSums)
  for row in first..<past:
    copyRow(s, cast[uint](image) + uint((row - first)*s.rowBytes), row, part)
  add(sums[], part)

proc copySome(job: ptr ImageJob; first, past: int) {.cdecl.} =
  copyRows(
    job.images, cast[pointer](job.image + uint(first*job.images.rowBytes)),
    job.first + first, job.first + past, job.sums
  )

proc shareRows*(
  s: var SiteImages;
  image: pointer;
  first: int,
  past: int;
  sums: var SiteSums
) =
  ## Let all threads copy rows.
  var job = ImageJob(
    images: addr s, image: cast[uint](image), first: first, sums: addr sums
  )
  shareRange(past - first, addr job, cast[RangeBody](copySome))
