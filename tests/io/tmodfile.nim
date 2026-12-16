#[
file: tests/io/tmodfile.nim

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

## Read an independently encoded QDP archive and reproduce its exact bytes.
## The fixture uses network-order integers and the standard CRC32 polynomial.

import qremix/io/crc32
import qremix/io/fieldio
import qremix/io/formats/modfile
import qremix/io/records
import qremix/backend/execution
import qremix/field/transfers
import qremix/comms/communicator

import std/assertions
import std/files
import std/paths
import std/syncio

const Fixture =
  "\x00\x00\x00\x1dXXXXQDPLazy" &
  "DiskMapObjFileX" &
  "XXX\x00\x00\x00\x01\x00\x00\x00\x03QCD\x00" &
  "\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00?" &
  "\xff\x00Q\x00\x00\x00\x02\x00\x00\x00\x08\xff\xff\xff\xf7" &
  "\x00\x00\x00\x11\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00" &
  "\x00\x00\x00\x00<\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00" &
  "\x00\x00\x00\x00\x00\x00\x00\x00\x00?\xfb\x22_\xf9"

proc getpid(): cint {.importc: "getpid", header: "<unistd.h>".}

proc verify() {.raises.} =
  let
    filename = "/tmp/remix-modfile-" & $getpid()
    key = packKey([-9, 17])
    payload = "\xff\x00Q"
    components = unpackKey(key)
  var
    damaged = Fixture
    rejected = false

  defer: removeFile(path(filename))
  writeFile(filename, Fixture)
  let reference = newModFileReader(filename)
  assert reference.hdr.userdata == "QCD"
  assert components.len == 2 and components[0] == -9 and components[1] == 17
  assert reference.map.getPos(-9, 17) == reference.hdr.mapstart - 3
  assert reference.readRecord(key, 3) == payload
  assert reference.readRecord("", 0) == ""

  var writer = newModFileWriter(filename, "QCD")
  writer.writeRecord(key, payload)
  discard writer.reserveRecord("", 0)
  writer.close()
  assert readFile(filename) == Fixture

  damaged[damaged.len - 1] = char(ord(damaged[damaged.len - 1]) xor 1)
  writeFile(filename, damaged)
  try: discard newModFileReader(filename)
  except ErrorCode as code: rejected = code == ValueError
  assert rejected, "wrong QDP index checksum"

  var empty = newModFileWriter(filename)
  empty.close()
  let back = newModFileReader(filename)
  assert back.hdr.userdata == ""

proc checkChecksum() =
  let chunk = [55'u8, 56'u8, 57'u8]

  assert crc32("123456789") == 0xcbf43926'u32
  assert finishCrc32(updateCrc32(crc32Raw("123456"), chunk)) ==
    crc32("123456789")
  for n in [0, 1, 2, 3, 37, 100]:
    var zeros = ""

    for i in 0..<n: zeros.add '\0'
    assert zeroPadCrc32(crc32Raw("123456"), n) ==
      crc32Raw(zeros, crc32Raw("123456"))

proc checkTimeslice() {.raises.} =
  let
    lattice = newLattice([8, 2*worldSize()])
    key = packKey([1])
  var
    src = lattice.newField(Real[D])
    dst = lattice.newField(Real[D])
    id = uint64(getpid())

  broadcast(id)
  let filename = "/tmp/remix-indexed-slice-" & $id

  template writeReserved(start: uint64) =
    var offset = start

    broadcast(offset)
    sequester IO[Update](filename):
      src.writeTimeslice(1, offset = int(offset), bigEndian = true)

  within Accelerator:
    var output = src.view(WriteDiscard)

    parallel for n in lattice.sites(Dense):
      output[n] = makeReal[D](lattice.globalLinear(n, UnsetParity))
  dst.fill(makeReal[D](-1))
  if worldRank() == 0:
    let
      writer = newModFileWriter(filename, "indexed timeslice")
      start = writer.reserveRecord(key, src.timesliceBytes())

    writeReserved(uint64(start))
    writer.writeRecord("tail", "end")
    writer.close()
  else: writeReserved(0'u64)
  barrier()

  let archive = newModFileReader(filename)
  assert archive.readRecord("tail", 3) == "end"
  sequester IO[Read](filename, Binary):
    dst.readTimeslice(1, int(archive.map.getPos(key)), bigEndian = true)
  within Host:
    let input = dst.view(Read)

    for n in lattice.sites(Dense):
      let c = lattice.globalCoords(n, UnsetParity)

      if c[1] == 1: assert input[n] == makeReal[D](c[0] + 8)
      else: assert input[n] == makeReal[D](-1)
  barrier()
  if worldRank() == 0: removeFile(path(filename))

try:
  remix.init()
  checkChecksum()
  verify()
  checkTimeslice()
  remix.finalize()
except: panic("QDP record file test failed")
