#[
file: src/qremix/io/formats/scidac.nim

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

## SciDAC files as written by QIO, QEX and Grid, and ILDG's variety of them.
## Each record names its type, and holds big-endian values with the sites in
## order and dimension 0 fastest. A pair of checksums protects every record.
##
## The checksum pair and the order of the records follow QIO. Reading files
## that start with other records follows Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/execution
import qremix/base/xml
import qremix/io/formats/lime
import qremix/io/gauge
import qremix/io/records
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

import std/parseutils
import std/strutils

const XmlStart = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"

type SiteName = object
  datatype, precision: string
  colors, spins, count: int

func isMilcState(site: SiteType): bool =
  ## MILC's generator: nine words, and the spare Gaussian with its flag.
  let n = site.numbers
  n.len == 3 and n[0].memory == ord(UInt32) and n[0].count == 9 and
    n[1].memory == ord(UInt8) and n[1].count == 1 and
    n[2].memory == ord(Float64) and n[2].count == 1

func milcState(site: SiteType; words: int): seq[NumberRun] =
  ## The state as the 32-bit words of a QEX or Grid file.
  let
    flag = site.numbers[1].offset
    spare = site.numbers[2].offset
    word = ord(UInt32)
    byte = ord(UInt8)
  result = @[NumberRun(offset: 0, memory: word, stored: word, count: 9)]
  if words == 12:
    result.add NumberRun(offset: flag, memory: byte, stored: word, count: 1)
    result.add NumberRun(offset: spare, memory: word, stored: word, count: 2)

func siteName(site: SiteType; kind: int): SiteName =
  ## QDP's name for a type, or our own for one that is not made of reals.
  const codes = [
    "F16", "F32", "F64", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64"
  ]
  result = SiteName(count: 1)
  if site.isMilcState:
    return SiteName(datatype: "QDP_MilcRngv6", precision: "F", count: 1)
  if not site.onlyFloats:
    result.precision = "I"
    result.datatype = "QREMIX"
    for run in site.numbers:
      result.datatype.add "_" & codes[run.memory] & "x" & $run.count
    return

  # Name the innermost tensors. The others count copies of it.
  let
    axes = site.axes
    last = axes.len - 1
    complex = site.element == ComplexElement
  var
    tensor = if complex: "Complex" else: "Real"
    named = 0
  if complex and last >= 0:
    let inner = axes[last]
    result.colors = inner.extent
    named = 1
    tensor = if inner.square: "ColorMatrix" else: "ColorVector"
    if last >= 1 and axes[last-1].square == inner.square and
        axes[last-1].extent in [2, 4]:
      result.spins = axes[last-1].extent
      named = 2
      tensor =
        if inner.square: "DiracPropagator"
        elif result.spins == 4: "DiracFermion"
        else: "HalfFermion"
  for i in 0..<axes.len - named:
    result.count *= axes[i].extent
    if axes[i].square: result.count *= axes[i].extent
  result.precision = if kind == ord(Float32): "F" else: "D"
  result.datatype = "QDP_" & result.precision
  if result.colors > 0: result.datatype.add $result.colors
  result.datatype.add "_" & tensor

func element(name, text: string): string =
  "<" & name & ">" & text & "</" & name & ">"

proc integers(text: string): seq[int] {.raises.} =
  result = @[]
  for word in splitWhitespace(text):
    var value: int64 = 0
    check(
      parseBiggestInt(word, value) == word.len and value > 0,
      "invalid extent in a file header"
    )
    result.add int(value)

proc checksum(xml: XmlInput; name: string): uint32 {.raises.} =
  let text = xml.xmlParam([name], "")
  var value: uint64 = 0
  check(
    text.len > 0 and parseHex(text, value) == text.len and
      value <= 0xffffffff'u64,
    "invalid checksum in a file header"
  )
  uint32(value)

proc scidacRecords*(
  file: SharedFile;
  metadata: var string
): seq[FieldRecord] {.raises.} =
  ## Every lattice field in the file, and the text about all of them.
  var
    dims: seq[int] = @[]
    next = FieldRecord(format: SciDAC)
    covers = true # Whether a record has a value for every site
  result = @[]
  for part in file.limeRecords:
    case part.kind
    of "scidac-file-xml": metadata = file.limeText(part)
    of "scidac-record-xml": next.metadata = file.limeText(part)
    of "scidac-private-file-xml":
      let xml = parseXmlInput(file.limeText(part))
      dims = integers(xml.xmlParam(["dims"], ""))
      check(xml.xmlParam(["volfmt"], 0) == 0, "the file is in several parts")
    of "scidac-private-record-xml":
      let xml = parseXmlInput(file.limeText(part))
      next = FieldRecord(format: SciDAC)
      next.datatype = xml.xmlParam(["datatype"], "")
      covers = xml.xmlParam(["recordtype"], 0) == 0
    of "ildg-format":
      let xml = parseXmlInput(file.limeText(part))
      next.format = ILDG
      dims = @[]
      for name in ["lx", "ly", "lz", "lt"]: dims.add xml.xmlParam([name], 0)
    of "scidac-binary-data", "ildg-binary-data":
      if not covers: continue
      check(dims.len > 0 and volume(dims) > 0, "the file gives no lattice")
      next.dims = dims
      next.bigEndian = true
      next.offset = part.offset
      next.siteBytes = part.bytes div volume(dims)
      check(
        part.bytes > 0 and part.bytes mod volume(dims) == 0,
        "the record does not fit the lattice"
      )
      result.add next
      next = FieldRecord(format: SciDAC)
    of "scidac-checksum":
      if not covers: continue
      check(result.len > 0, "a checksum comes before its record")
      let xml = parseXmlInput(file.limeText(part))
      result[result.len-1].checks = SiteChecks
      result[result.len-1].sums.siteA = xml.checksum("suma")
      result[result.len-1].sums.siteB = xml.checksum("sumb")
    else: discard

proc scidacTransfer*(
  r: FieldRecord;
  l: Lattice[RemixLanes];
  site: SiteType;
  fields: int
): Transfer {.raises.} =
  ## How to read a SciDAC record into fields. A MILC generator state also
  ## reads the 32-bit words of a QEX or Grid file. A field that holds more
  ## than floating-point numbers needs the type that QrEmiX names in a file.
  if site.isMilcState and fields == 1 and r.siteBytes in [36, 48]:
    return r.transfer(l, site.milcState(r.siteBytes div 4))
  let name = siteName(site, ord(Float64))
  check(
    site.onlyFloats or not r.datatype.startsWith("QREMIX") or
      r.datatype == name.datatype,
    "the file holds " & r.datatype & " and the field " & name.datatype
  )
  r.transfer(l, site.fit(fields, r.siteBytes))

func scidacHeader*(dims: seq[int]; metadata: string): string =
  ## The start of a file: its extents, then the text about the whole file.
  var extents = ""
  for n in dims: extents.add $n & " "
  let info = element("scidacFile",
    element("version", "1.1") & element("spacetime", $dims.len) &
    element("dims", extents) & element("volfmt", "0"))
  limeText("scidac-private-file-xml", XmlStart & info, true, false) &
    limeText("scidac-file-xml", metadata, false, true)

proc writeScidac*[T](
  file: SharedFile;
  offset: int;
  fs: openArray[Field[T]];
  precision: int;
  metadata: string;
  ildg: bool
): int {.untyped, raises.} =
  ## Add a record and return the offset of its end.
  let
    l = fs[0].lattice
    dims = l.fileDims
    site = siteType(fs[0])
    wanted =
      if precision != 0: floatKind(precision) else: site.numbers[0].memory
    kind = max(wanted, ord(Float32)) # The format has no half precision.
    name = siteName(site, kind)
    count = name.count*fs.len
  var t = Transfer(
    region: wholeLattice(l),
    numbers:
      if site.isMilcState and fs.len == 1: site.milcState(12)
      else: site.stored(fs.len, kind),
    bigEndian: true,
    checks: SiteChecks
  )

  # The records before the values: the record's XML, its metadata and ILDG's
  # description of a gauge field
  var info = element("version", "1.1") & element("date", date()) &
             element("recordtype", "0") & element("datatype", name.datatype) &
             element("precision", name.precision)
  if name.colors > 0: info.add element("colors", $name.colors)
  if name.spins > 0: info.add element("spins", $name.spins)
  info.add element("typesize", $(t.siteBytes div count))
  info.add element("datacount", $count)
  var head =
    limeText("scidac-private-record-xml",
             XmlStart & element("scidacRecord", info), true, false) &
    limeText("scidac-record-xml", metadata, false, false)
  if ildg:
    check(
      dims.len == 4 and l.geometry.checker < 0 and site.onlyFloats and
        gaugeColors(site, fs.len, l) == 3,
      "ILDG files hold four-dimensional SU(3) gauge fields"
    )
    var format = element("version", "1.0") & element("field", "su3gauge") &
                 element("precision", $(8*width(kind)))
    for i in 0..3: format.add element(["lx", "ly", "lz", "lt"][i], $dims[i])
    let attributes =
      " xmlns=\"http://www.lqcd.org/ildg\"" &
      " xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\"" &
      " xsi:schemaLocation=\"http://www.lqcd.org/ildg/filefmt.xsd\""
    head.add limeText("ildg-format", XmlStart & "<ildgFormat" & attributes &
                      ">" & format & "</ildgFormat>", false, false)

  # The values, then their checksums
  let bytes = t.bytes
  head.add limeHeader(
    if ildg: "ildg-binary-data" else: "scidac-binary-data",
    bytes, false, false
  )
  file.put(offset, head)
  t.offset = offset + head.len
  let
    sums = store(file, t, fs)
    tail = limeText("scidac-checksum", XmlStart & element("scidacChecksum",
      element("version", "1.0") & element("suma", hex(sums.siteA)) &
      element("sumb", hex(sums.siteB))), false, true)
    past = t.offset + bytes
  file.put(past, newString(limePadding(bytes)) & tail)
  past + limePadding(bytes) + tail.len
