#[
file: src/qremix/io/records.nim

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

## What every file format has in common. A format's reader turns its headers
## into FieldRecords. A record knows how a field's values lie in the file.

import qremix/backend/execution
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

import std/strutils
import std/times

type
  FileFormat* = enum
    ## The layout of a file. See the modules in io/formats.
    Automatic ## Writes NumPy to names ending in .npy, otherwise SciDAC.
    SciDAC    ## Any number of records of fields of any type
    ILDG      ## SciDAC with the records that ILDG prescribes for SU(3) fields
    NERSC     ## A gauge field with a text header
    MILC      ## A single-precision gauge field, MILC's version 5
    OpenQCD   ## A double-precision gauge field
    NumPy     ## One array, for numpy.load
    Binary    ## The values alone

type
  FieldRecord* = object
    ## One record of a file.
    format*: FileFormat
    datatype*, metadata*: string
    dims*: seq[int]
    offset*, siteBytes*: int
    order*: SiteOrder
    bigEndian*: bool
    checks*: Checks
    sums*: SiteSums ## The checksums in the file.

func times*(dims: openArray[int]): string =
  ## Extents as in 8x8x8x16.
  result = ""
  for i in 0..<dims.len:
    if i > 0: result.add 'x'
    result.add $dims[i]

func volume*(dims: openArray[int]): int =
  result = 1
  for n in dims: result *= n

proc fit*(site: SiteType; fields, bytes: int): seq[NumberRun] {.raises.} =
  ## The numbers of some fields at the precision that takes up these bytes.
  result = @[]
  for kind in [ord(Float64), ord(Float32), ord(Float16)]:
    result = site.stored(fields, kind)
    if bytes(result) == bytes: return
  fail(
    "the file has " & $bytes & " bytes for each site, but the field needs " &
      $bytes(result) & " or a power of two times that"
  )

proc transfer*(
  r: FieldRecord;
  l: Lattice[RemixLanes];
  numbers: seq[NumberRun]
): Transfer {.raises.} =
  ## How to move a record's numbers between the file and fields on a lattice.
  ## Fails if the file's lattice differs.
  check(
    r.dims == l.fileDims,
    "the file has a " & times(r.dims) & " lattice, but the field has " &
      times(l.fileDims)
  )
  Transfer(
    offset: r.offset,
    region: wholeLattice(l, r.order),
    numbers: numbers,
    bigEndian: r.bigEndian,
    checks: r.checks
  )

proc verify*(r: FieldRecord; sums: SiteSums) {.raises.} =
  ## Compare the checksums of the values read with the record's. Fails if they
  ## differ.
  let same =
    case r.checks
    of NoChecks: true
    of SiteChecks: sums.siteA == r.sums.siteA and sums.siteB == r.sums.siteB
    of WordChecks: sums.words == r.sums.words
    of MilcChecks: sums.milcA == r.sums.milcA and sums.milcB == r.sums.milcB
    of StreamChecks: sums.stream == r.sums.stream
  check(same, "the checksum differs, so the file is damaged")

func addNumber*(s: var string; value: uint64; width: int; bigEndian: bool) =
  ## Append the bytes of a number.
  for i in 0..<width:
    let place = if bigEndian: width - 1 - i else: i
    s.add char((value shr (8*place)) and 255)

func number*(s: string; start, width: int; bigEndian: bool): uint64 =
  ## Read the bytes of a number.
  result = 0
  for i in 0..<width:
    let place = if bigEndian: i else: width - 1 - i
    result = (result shl 8) or uint64(ord(s[start + place]))

proc date*(): string =
  ## Now, in the form Thu Dec 10 23:09:47 2026 UTC.
  const
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
              "Oct", "Nov", "Dec"]
  let t = now()
  template two(n: untyped): string = (if n < 10: "0" else: "") & $n
  days[ord(t.weekday)] & " " & months[ord(t.month) - 1] & " " &
    two(int(t.monthday)) & " " & two(int(t.hour)) & ":" &
    two(int(t.minute)) & ":" & two(int(t.second)) & " " & $t.year & " UTC"

func hex*(x: uint32): string =
  ## Eight lower-case hexadecimal digits, as in the checksums of headers.
  toHex(x).toLowerAscii
