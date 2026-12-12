#[
file: src/qremix/io/formats/modfile.nim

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

## QDP LazyDiskMap files contain opaque records, a big-endian keyed index
## and its CRC32. A single writer owns the metadata. A reserved payload range
## can be filled independently with collective field I/O before closing it.

import qremix/io/crc32

import std/syncio
import std/tables

const ModFileMagic = "XXXXQDPLazyDiskMapObjFileXXXX"

type
  ModFileHeader* = object
    ## The user's data, and where the index starts
    userdata*: string
    mapstart*: int64
  ModFileMap* = OrderedTable[string, int64]
    ## Where the payload of each record starts, by key

type
  ModFileReader* = object
    ## The header and the index of a file to read
    hdr*: ModFileHeader
    map*: ModFileMap
    path: string
  ModFileWriter* = ref object
    ## A file to write. Its index appears at close.
    hdr: ModFileHeader
    map: ModFileMap
    path: string
    closed: bool

proc check(ok: bool; message: string) {.raises.} =
  if not ok:
    exc = newException(Exception, message)
    raise ValueError

proc openFile(path: string; mode: FileMode): File {.raises.} =
  if not open(result, path, mode): raise IOError

func appendBE(s: var string; value: uint64; width: int) =
  for i in 0..<width: s.add char((value shr (8*(width - 1 - i))) and 255)

func number(s: string; start, width: int): uint64 =
  result = 0
  for i in 0..<width: result = (result shl 8) or uint64(ord(s[start + i]))

proc appendString(s: var string; value: string) {.raises.} =
  check(value.len <= high(int32), "QDP string exceeds 32-bit length")
  s.appendBE(uint64(value.len), 4)
  s.add value

proc header(hdr: ModFileHeader): string {.raises.} =
  result = ""
  result.appendString(ModFileMagic)
  result.appendBE(1, 4)
  result.appendString(hdr.userdata)
  result.appendBE(0, 8)
  result.appendBE(uint64(hdr.mapstart), 8)

proc readBytes(f: File; count: int): string {.raises.} =
  result = ""
  if count > 0:
    let dest = beginStore(result, count)
    if dest == nil: raise OutOfMemError
    let read = f.readBuffer(dest, count)
    endStore(result)
    if read != count: raise IOError

proc readNumber(f: File; width: int): uint64 {.raises.} =
  number(readBytes(f, width), 0, width)

proc readString(f: File; limit: int64): string {.raises.} =
  let count = readNumber(f, 4)
  check(count <= uint64(high(int32)) and
    int64(count) <= limit - f.getFilePos(), "invalid QDP string length")
  readBytes(f, int(count))

proc store(path: string; mode: FileMode; pos: int64; data: string) {.raises.} =
  let f = openFile(path, mode)
  defer: close(f)
  f.setFilePos(pos)
  f.write(data)
  f.flushFile()
  if f.failed: raise IOError

proc packKey*(values: openArray[int]): string {.raises.} =
  ## Serialize signed 32-bit key components in network byte order.
  result = ""
  for x in values:
    check(x >= low(int32) and x <= high(int32), "QDP key exceeds 32 bits")
    result.appendBE(uint64(cast[uint32](int32(x))), 4)

proc unpackKey*(key: string): seq[int] {.raises.} =
  ## The components of a key that packKey made.
  check(key.len mod 4 == 0, "invalid QDP integer key length")
  result = @[]
  for i in 0..<(key.len div 4):
    result.add int(cast[int32](uint32(number(key, i*4, 4))))

proc getPos*(index: ModFileMap; key: string): int64 {.raises.} =
  ## Where the payload of a record starts. Fails on an unknown key.
  check(index.hasKey(key), "unknown QDP record key")
  index[key]

proc getPos*(index: ModFileMap; a, b: int): int64 {.raises.} =
  ## Where the payload of the record with the key packKey([a, b]) starts.
  index.getPos(packKey([a, b]))

proc newModFileWriter*(path: string; ud = ""): ModFileWriter {.raises.} =
  ## Create or replace a file that holds only a header with the user's data.
  ## Records follow it.
  result = ModFileWriter(path: path, hdr: ModFileHeader(userdata: ud))
  let prefix = header(result.hdr)
  store(path, fmWrite, 0, prefix)
  result.hdr.mapstart = prefix.len

proc checkRecordSize(w: ModFileWriter; size: int64) {.raises.} =
  check(not w.closed, "closed QDP writer")
  check(size >= 0 and size <= high(int64) - w.hdr.mapstart,
    "invalid QDP record size")

proc reserveRecord*(
  w: ModFileWriter;
  key: string;
  size: int64
): int64 {.raises.} =
  ## Return the byte offset for writing an external payload of the given size.
  w.checkRecordSize(size)
  result = w.hdr.mapstart
  w.map[key] = result
  w.hdr.mapstart += size

proc writeRecord*(w: ModFileWriter; key, data: string) {.raises.} =
  ## Write the payload of a record after the others.
  w.checkRecordSize(data.len)
  store(w.path, fmReadWriteExisting, w.hdr.mapstart, data)
  discard w.reserveRecord(key, data.len)

proc encode(index: ModFileMap): string {.raises.} =
  result = ""
  check(index.len <= high(int32), "too many QDP records")
  result.appendBE(uint64(index.len), 4)

  for key, offset in index.pairs:
    result.appendString(key)
    result.appendBE(0, 8)
    result.appendBE(uint64(offset), 8)
  let checksum = crc32(result)
  result.appendBE(uint64(checksum), 4)

proc close*(w: ModFileWriter) {.raises.} =
  ## Write the index after the records, then the header that points at it.
  ## Closing again does nothing.
  if w.closed: return
  let index = encode(w.map)
  store(w.path, fmReadWriteExisting, w.hdr.mapstart, index)
  store(w.path, fmReadWriteExisting, 0, header(w.hdr))
  w.closed = true

proc newModFileReader*(path: string): ModFileReader {.raises.} =
  ## Read the header and the index of a file, and check the index's CRC-32.
  ## The payloads stay in the file.
  let f = openFile(path, fmRead)
  defer: close(f)
  f.setFilePos(0, fspEnd)
  let size = f.getFilePos()
  f.setFilePos(0)
  check(readString(f, size) == ModFileMagic, "invalid QDP file signature")
  check(readNumber(f, 4) == 1, "unsupported QDP file version")
  result = default(ModFileReader)
  result.path = path
  result.hdr.userdata = readString(f, size)
  check(readNumber(f, 8) == 0, "unsupported QDP index address")
  let
    start = readNumber(f, 8)
    firstRecord = f.getFilePos()
  check(start <= uint64(high(int64)) and int64(start) >= firstRecord and
    int64(start) <= size - 8, "invalid QDP index offset")
  result.hdr.mapstart = int64(start)

  # The index: the number of records, the key and offset of each, and the
  # CRC-32 of those
  f.setFilePos(int64(start))
  let bodySize = size - int64(start) - 4
  check(bodySize <= int64(high(int)), "QDP index exceeds host address space")
  let
    body = readBytes(f, int(bodySize))
    checksum = readNumber(f, 4)
    count = number(body, 0, 4)
  check(uint64(crc32(body)) == checksum, "invalid QDP index checksum")
  check(count <= uint64((body.len - 4) div 20), "invalid QDP index count")
  var pos = 4

  for i in 0..<int(count):
    check(pos <= body.len - 20, "truncated QDP index entry")
    let n = number(body, pos, 4)
    check(n <= uint64(body.len - pos - 20), "invalid QDP key length")
    pos += 4
    let key = substr(body, pos, pos + int(n) - 1)
    pos += int(n)
    check(number(body, pos, 8) == 0, "unsupported QDP record address")
    let offset = number(body, pos + 8, 8)
    check(offset >= uint64(firstRecord) and offset <= start,
      "invalid QDP record offset")
    check(not result.map.hasKey(key), "duplicate QDP record key")
    result.map[key] = int64(offset)
    pos += 16
  check(pos == body.len, "unexpected bytes in QDP index")

proc readRecord*(
  reader: ModFileReader;
  key: string;
  size: int
): string {.raises.} =
  ## Read the payload of a record. The QDP index stores offsets. The payload
  ## format determines its size.
  let offset = reader.map.getPos(key)
  check(size >= 0 and size <= reader.hdr.mapstart - offset,
    "QDP read exceeds the data section")
  let f = openFile(reader.path, fmRead)
  defer: close(f)
  f.setFilePos(offset)
  readBytes(f, size)
