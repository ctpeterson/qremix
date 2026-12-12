#[
file: src/qremix/io/formats/nersc.nim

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

## NERSC's gauge fields: a text header and the links in order, dimension 0
## fastest. Some files leave out the last row of every matrix. The checksum
## is the sum of all 32-bit words.
##
## The names of the precisions follow Grid (https://github.com/paboyle/Grid).
## See ATTRIBUTION.md.

import qremix/backend/execution
import qremix/io/gauge
import qremix/io/records
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

import std/parseutils
import std/strutils

const
  NerscMagic* = "BEGIN_HEADER\n"
  HeaderEnd = "END_HEADER\n"

func value(text, key: string): string =
  ## The text after KEY = on its line.
  result = ""
  for line in splitLines(text):
    let sign = find(line, '=')
    if sign > 0 and line[0..<sign].strip == key:
      return line[sign+1..<line.len].strip

proc integer(text: string): int {.raises.} =
  var n: int64 = 0
  check(
    parseBiggestInt(text, n) == text.len and n > 0,
    "invalid extent in a NERSC header"
  )
  int(n)

proc nerscRecords*(file: SharedFile): seq[FieldRecord] {.raises.} =
  ## The one record of a NERSC file, from its text header. Fails unless it
  ## holds a gauge field of 32- or 64-bit floating-point numbers.
  var
    text = ""
    past = -1
  while past < 0:
    let count = min(4096, file.size - text.len)
    check(count > 0 and text.len < 1 shl 20, "a NERSC header has no end")
    text.add file.get(text.len, count)
    past = find(text, HeaderEnd)
  text = text[0..<past]

  let
    numbers = value(text, "FLOATING_POINT")
    datatype = value(text, "DATATYPE")
    digits = value(text, "CHECKSUM")
  check(
    datatype.startsWith("4D_SU") and find(datatype, "_GAUGE") > 5,
    "the file holds " & datatype & " and not a gauge field"
  )
  check(
    numbers.startsWith("IEEE32") or numbers.startsWith("IEEE64"),
    "unknown NERSC precision " & numbers
  )
  let
    colors = integer(datatype[5..<find(datatype, "_GAUGE")])
    whole = find(datatype, "x") > 0
    rows = if whole: colors else: colors - 1
    bytes = if numbers.startsWith("IEEE64"): 8 else: 4
  var
    r = FieldRecord(
      format: NERSC,
      datatype: datatype,
      offset: past + HeaderEnd.len,
      siteBytes: 4*rows*colors*2*bytes,
      bigEndian: numbers.endsWith("BIG"),
      checks: WordChecks
    )
    sum: uint64 = 0
  for d in 1..4: r.dims.add integer(value(text, "DIMENSION_" & $d))
  check(
    digits.len > 0 and parseHex(digits, sum) == digits.len and
      sum <= 0xffffffff'u64,
    "invalid checksum in a NERSC header"
  )
  r.sums.words = uint32(sum)
  @[r]

proc nerscTransfer*(
  r: FieldRecord;
  l: Lattice[RemixLanes];
  site: SiteType;
  fields: int
): Transfer {.raises.} =
  ## How to read a NERSC record into a gauge field. Where the file leaves out
  ## the last row of every matrix, only the others are read.
  let n = gaugeColors(site, fields, l)
  if find(r.datatype, "x") > 0:
    return r.transfer(l, site.fit(fields, r.siteBytes))

  # The file has all but the last row of every matrix.
  check(n in 2..3, "only SU(2) and SU(3) matrices can do without a row")
  result = r.transfer(l, site.fit(fields, r.siteBytes div (n - 1)*n))
  var rows: seq[NumberRun] = @[]
  for run in result.numbers:
    for i in 0..<run.count div (n*n*2):
      var part = run
      part.count = (n - 1)*n*2
      part.offset += i*n*n*2*width(run.memory)
      rows.add part
  result.numbers = rows

proc readNersc*[T](
  file: SharedFile;
  r: FieldRecord;
  fs: var openArray[Field[T]]
) {.untyped, raises.} =
  ## Read a gauge field, and compare the sum of its words. The last row of
  ## every matrix is worked out if the file leaves it out.
  let t = r.nerscTransfer(fs[0].lattice, siteType(fs[0]), fs.len)

  # Only links can have their last rows worked out.
  when not isGauge(T): check(find(r.datatype, "x") > 0, NotLinks)
  r.verify(load(file, t, fs))
  when isGauge(T):
    if find(r.datatype, "x") < 0: restoreRows(fs)

proc writeNersc*[T](
  file: SharedFile;
  fs: openArray[Field[T]];
  precision: int
) {.untyped, raises.} =
  ## Write a four-dimensional gauge field as a big-endian NERSC file with all
  ## rows. The header has the link trace, the plaquette and the date. The
  ## precision S writes 32-bit numbers and D 64-bit ones. Without a precision,
  ## only a field of 64-bit numbers is written in 64 bits.
  let
    l = fs[0].lattice
    site = siteType(fs[0])
    n = gaugeColors(site, fs.len, l)
    kind =
      if precision == S or (precision == 0 and site.numbers[0].memory !=
          ord(Float64)): ord(Float32)
      else: ord(Float64)
  check(
    l.geometry.rank == 4 and l.geometry.checker < 0,
    "NERSC files hold four-dimensional gauge fields"
  )
  when isGauge(T):
    let
      size = $n & "x" & $n
      checked = "CHECKSUM = "
    var head = NerscMagic & "HDR_VERSION = 1.0\nDATATYPE = 4D_SU" & $n &
               "_GAUGE_" & size & "\nSTORAGE_FORMAT = 1.0\n"
    for d in 1..4:
      head.add "DIMENSION_" & $d & " = " & $l.fileDims[d-1] & "\n"
    head.add "LINK_TRACE = " & $linkTrace(fs) & "\n"
    head.add "PLAQUETTE = " & $plaquette(fs) & "\n"
    for d in 1..4: head.add "BOUNDARY_" & $d & " = PERIODIC\n"
    var tail = "\nENSEMBLE_ID = QrEmiX\nENSEMBLE_LABEL = QrEmiX\n" &
               "SEQUENCE_NUMBER = 1\nCREATOR = QrEmiX\n" &
               "CREATION_DATE = " & date() & "\nFLOATING_POINT = IEEE" &
               $(8*width(kind)) & "BIG\n" & HeaderEnd
    let sums = store(
      file,
      Transfer(
        offset: head.len + checked.len + 8 + tail.len,
        region: wholeLattice(l),
        numbers: site.stored(fs.len, kind),
        bigEndian: true,
        checks: WordChecks
      ),
      fs
    )
    file.put(0, head & checked & hex(sums.words) & tail)
  else: check(false, NotLinks)
