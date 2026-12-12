#[
file: src/qremix/io/formats/lime.nim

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

## LIME, the container of SciDAC and ILDG files. A record has a 144-byte
## header and a payload padded to a multiple of eight bytes. Consecutive
## records form messages.

import qremix/io/records
import qremix/io/sharedfile

const
  LimeMagic* = 0x456789ab'u64
  HeaderBytes = 144
  FirstFlag = 0x8000'u64
  LastFlag = 0x4000'u64

type LimeRecord* = object
  ## One record of a LIME file, as limeRecords finds it.
  kind*: string
  offset*, bytes*: int ## Where the payload is.

func limePadding*(bytes: int): int =
  ## How many null bytes pad a payload to a multiple of eight.
  (8 - bytes mod 8) mod 8

func limeHeader*(kind: string; bytes: int; first, last: bool): string =
  ## The header of a record: the magic number, version 1, whether the record
  ## begins or ends a message, the payload's length, and the type padded with
  ## null bytes to 128.
  result = ""
  result.addNumber(LimeMagic, 4, true)
  result.addNumber(1, 2, true)
  result.addNumber(
    (if first: FirstFlag else: 0'u64) or (if last: LastFlag else: 0'u64),
    2, true
  )
  result.addNumber(uint64(bytes), 8, true)
  result.add kind
  for i in kind.len..<128: result.add '\0'

func limeText*(kind, text: string; first, last: bool): string =
  ## A whole record. The text ends with a null byte, as QIO's does.
  let bytes = text.len + 1
  result = limeHeader(kind, bytes, first, last)
  result.add text
  for i in 0..limePadding(bytes): result.add '\0'

proc limeRecords*(file: SharedFile): seq[LimeRecord] {.raises.} =
  ## Every record of a file, in order. Fails on a damaged header or a payload
  ## past the end. Bytes too few for a header at the end are ignored.
  var at = 0
  result = @[]
  while at <= file.size - HeaderBytes:
    let header = file.get(at, HeaderBytes)
    check(number(header, 0, 4, true) == LimeMagic, "damaged LIME record")
    let bytes = number(header, 8, 8, true)
    at += HeaderBytes
    check(bytes <= uint64(file.size - at), "a LIME record ends early")
    var kind = ""
    for i in 16..<HeaderBytes:
      if header[i] == '\0': break
      kind.add header[i]
    result.add LimeRecord(kind: kind, offset: at, bytes: int(bytes))
    at += int(bytes) + limePadding(int(bytes))

proc limeText*(file: SharedFile; r: LimeRecord): string {.raises.} =
  ## A payload up to its first null byte.
  let payload = file.get(r.offset, r.bytes)
  result = ""
  for c in payload:
    if c == '\0': break
    result.add c
