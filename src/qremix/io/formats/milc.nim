#[
file: src/qremix/io/formats/milc.nim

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

## MILC's version 5: a four-dimensional SU(3) gauge field in single precision
## and the byte order of the machine that wrote it, which the magic number
## tells. Either order is read; files are written little-endian. The header is
## 96 bytes.

import qremix/backend/execution
import qremix/io/gauge
import qremix/io/records
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

const
  MilcMagic* = 0x4e87'u64
  HeaderBytes = 96
  SiteBytes = 4*9*2*4

proc checkMilc(site: SiteType; fields: int; l: Lattice[RemixLanes]) {.raises.} =
  check(
    l.geometry.rank == 4 and l.geometry.checker < 0 and
      gaugeColors(site, fields, l) == 3,
    "MILC files hold four-dimensional SU(3) gauge fields"
  )

proc milcRecords*(file: SharedFile): seq[FieldRecord] {.raises.} =
  ## The one record of a MILC file, from its header. Fails unless the sites
  ## are in the usual order.
  let
    head = file.get(0, HeaderBytes)
    big = number(head, 0, 4, true) == MilcMagic
  var r = FieldRecord(
    format: MILC,
    datatype: "QDP_F3_ColorMatrix",
    offset: HeaderBytes,
    siteBytes: SiteBytes,
    bigEndian: big,
    checks: MilcChecks
  )
  for i in 0..3: r.dims.add int(number(head, 4 + 4*i, 4, big))
  check(number(head, 84, 4, big) == 0, "MILC sites are in an unusual order")
  r.sums.milcA = uint32(number(head, 88, 4, big))
  r.sums.milcB = uint32(number(head, 92, 4, big))
  @[r]

proc milcTransfer*(
  r: FieldRecord;
  l: Lattice[RemixLanes];
  site: SiteType;
  fields: int
): Transfer {.raises.} =
  ## How to read a MILC record into fields. Fails unless they hold a
  ## four-dimensional SU(3) gauge field.
  checkMilc(site, fields, l)
  r.transfer(l, site.fit(fields, SiteBytes))

proc writeMilc*[T](
  file: SharedFile;
  fs: openArray[Field[T]]
) {.untyped, raises.} =
  ## Write a four-dimensional SU(3) gauge field as a little-endian MILC file,
  ## in single precision, with the date and both checksums in the header.
  let
    l = fs[0].lattice
    site = siteType(fs[0])
  checkMilc(site, fs.len, l)
  let
    sums = store(
      file,
      Transfer(
        offset: HeaderBytes,
        region: wholeLattice(l),
        numbers: site.stored(fs.len, ord(Float32)),
        checks: MilcChecks
      ),
      fs
    )
    written = date()
  var head = ""
  head.addNumber(MilcMagic, 4, false)
  for n in l.fileDims: head.addNumber(uint64(n), 4, false)
  for i in 0..<64: head.add(if i < written.len: written[i] else: '\0')
  head.addNumber(0, 4, false)
  head.addNumber(uint64(sums.milcA), 4, false)
  head.addNumber(uint64(sums.milcB), 4, false)
  file.put(0, head)
