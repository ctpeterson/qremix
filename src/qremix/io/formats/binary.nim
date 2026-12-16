#[
file: src/qremix/io/formats/binary.nim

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

## Values without a header, at any offset of a file. A region's sites are in
## order, dimension 0 fastest. A timeslice record is one plane of the last
## dimension and its CRC-32, a big-endian number.

import qremix/backend/execution
import qremix/io/crc32
import qremix/io/records
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

proc binaryTransfer*(
  region: FieldRegion;
  site: SiteType;
  fields: int;
  precision: int = 0
): Transfer =
  ## How the values of some fields lie in a region of a file without a header,
  ## in the machine's byte order. The precision H, S or D converts
  ## floating-point values.
  let kind =
    if precision != 0: floatKind(precision) else: site.numbers[0].memory
  Transfer(
    region: region, numbers: site.stored(fields, kind),
    bigEndian: defined(bigEndian)
  )

proc regionTransfer*[T](
  f: Field[T];
  region: FieldRegion;
  offset: int;
  checked: bool,
  bigEndian: bool
): Transfer {.untyped.} =
  ## One field's values in a region, from the offset of a file. A CRC-32
  ## follows a checked record.
  result = binaryTransfer(region, siteType(f), 1)
  result.offset = offset
  result.bigEndian = bigEndian
  if checked: result.checks = StreamChecks

proc checksum(t: Transfer; sums: SiteSums): Crc32 =
  # CRC-32 starts from ones, which reach the end of the record as these do.
  finishCrc32(sums.stream xor zeroPadCrc32(InitCrc32, t.bytes))

proc storeRegion*[T](
  file: SharedFile;
  f: Field[T];
  t: Transfer
) {.untyped, raises.} =
  ## Write a field's values, then the big-endian CRC-32 of a checked record.
  let sums = store(file, t, asArray(f))
  if t.checks == StreamChecks:
    var footer = ""
    footer.addNumber(uint64(checksum(t, sums)), 4, true)
    file.put(t.offset + t.bytes, footer)

proc loadRegion*[T](
  file: SharedFile;
  f: var Field[T];
  t: Transfer
) {.untyped, raises.} =
  ## Read a field's values, and compare the CRC-32 of a checked record. Fails
  ## if the file ends early or the checksum differs.
  let size = t.bytes + (if t.checks == StreamChecks: 4 else: 0)
  check(t.offset <= file.size - size, file.path & " ends early")
  var fields = asArray(f)
  let sums = load(file, t, fields)
  if t.checks == StreamChecks:
    let footer = number(file.get(t.offset + t.bytes, 4), 0, 4, true)
    check(
      footer == uint64(checksum(t, sums)),
      file.path & ": the checksum differs, so the file is damaged"
    )
