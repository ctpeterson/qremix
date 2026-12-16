#[
file: src/qremix/io/fieldio.nim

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

## Read and write fields of any type in any file format. A file is open
## while it is sequestered. `sequester IO[Read](path)` finds out its format
## by itself. With IO[Write], a new file appears, complete, at the end of the
## scope. With IO[Update], parts of a file change in place.

import qremix/backend/execution
import qremix/io/formats/binary
import qremix/io/formats/lime
import qremix/io/formats/milc
import qremix/io/formats/nersc
import qremix/io/formats/numpy
import qremix/io/formats/openqcd
import qremix/io/formats/scidac
import qremix/io/records
import qremix/io/regions
import qremix/io/sharedfile
import qremix/io/sitetypes

import std/strutils

type
  Update* = object
    ## Change parts of a file. See IO.

type
  FieldFile* = ref object
    ## A file to sequester. See IO.
    shared: SharedFile
    format: FileFormat
    text: string
    list: seq[FieldRecord] ## What a file to read holds
    precision, past: int   ## How to write, and the end of what was written

var openFiles {.threadvar.}: seq[FieldFile]

func path*(file: FieldFile): string = file.shared.path

proc IO*[M: Read](
  path: string;
  format: FileFormat = Automatic
): FieldFile {.untyped.} =
  ## Name a file to read. Only Binary files need their format.
  FieldFile(shared: sharedFile(path, ReadFile), format: format, list: @[])

proc IO*[M: Write](
  path: string;
  format: FileFormat = Automatic;
  precision: int = 0;
  metadata: string = ""
): FieldFile {.untyped.} =
  ## Name a file to write. The precision S or D converts floating-point
  ## values. The metadata describes the file, in a format with room for it.
  var chosen = format
  if format == Automatic:
    chosen = if path.endsWith(".npy"): NumPy else: SciDAC
  FieldFile(
    shared: sharedFile(path, CreateFile), format: chosen, text: metadata,
    list: @[], precision: precision
  )

proc IO*[M: Update](path: string): FieldFile {.untyped.} =
  ## Name a file to change in place. It need not exist yet.
  FieldFile(shared: sharedFile(path, UpdateFile), format: Binary, list: @[])

proc recognize(file: SharedFile): FileFormat {.raises.} =
  let start = file.get(0, min(16, file.size))
  if start.len >= 4 and number(start, 0, 4, true) == LimeMagic: SciDAC
  elif start.startsWith("BEGIN_HEADER"): NERSC
  elif start.startsWith(NumpyMagic): NumPy
  elif start.len >= 4 and (number(start, 0, 4, true) == MilcMagic or
      number(start, 0, 4, false) == MilcMagic): MILC
  elif file.openQcdDims.len > 0: OpenQCD
  else:
    fail(file.path & " is in no known format")
    Binary

proc readHeaders(f: FieldFile) {.raises.} =
  let format = if f.format == Automatic: recognize(f.shared) else: f.format
  f.text = ""
  case format
  of SciDAC, ILDG: f.list = scidacRecords(f.shared, f.text)
  of NERSC: f.list = nerscRecords(f.shared)
  of MILC: f.list = milcRecords(f.shared)
  of OpenQCD: f.list = openQcdRecords(f.shared)
  of NumPy: f.list = numpyRecords(f.shared)
  of Binary, Automatic: f.list = @[FieldRecord(format: Binary)]

proc beginSequestration*(file: FieldFile): FieldFile {.raises.} =
  ## Open the file on every rank, and read the headers of a file to read. It
  ## becomes the innermost file that is open.
  discard beginSequestration(file.shared)
  file.past = 0
  if file.shared.access == ReadFile:
    try: readHeaders(file)
    except ErrorCode as code:
      endSequestration(file.shared)
      raise code
  openFiles.add file
  file

proc completeSequestration*(file: FieldFile) {.raises.} =
  ## Close the file at the end of a scope that was not left early. A new file
  ## appears under its name.
  completeSequestration(file.shared)

proc endSequestration*(file: FieldFile) =
  ## Forget the file. One left early is closed, and a new one disappears.
  discard openFiles.pop()
  endSequestration(file.shared)

proc openFile(): FieldFile =
  require(openFiles.len > 0, "reading and writing fields requires sequester IO")
  openFiles[openFiles.len-1]

func len*(file: FieldFile): int =
  ## The number of records in a file to read.
  file.list.len

proc `[]`*(file: FieldFile; i: int): FieldRecord =
  ## What the file says about a record.
  require(i >= 0 and i < file.list.len, "no such record")
  file.list[i]

func metadata*(file: FieldFile): string =
  ## The text about the whole file.
  file.text

proc readRecord[T](
  file: FieldFile;
  fs: var openArray[Field[T]];
  i: int;
  several: bool
) {.untyped, raises.} =
  requireFields(fs)
  require(file.shared.access == ReadFile, "reading requires IO[Read](path)")
  check(i >= 0 and i < file.list.len, file.path & " has no record " & $i)
  let
    record = file.list[i]
    l = fs[0].lattice
    site = siteType(fs[0])
  case record.format
  of SciDAC, ILDG, Automatic:
    let t = scidacTransfer(record, l, site, fs.len)
    record.verify(load(file.shared, t, fs))
  of NERSC: readNersc(file.shared, record, fs)
  of MILC:
    record.verify(load(file.shared, milcTransfer(record, l, site, fs.len), fs))
  of OpenQCD: readOpenQcd(file.shared, record, fs)
  of NumPy: readNumpy(file.shared, record, fs, if several: fs.len else: 0)
  of Binary:
    let t = binaryTransfer(wholeLattice(l), site, fs.len)
    check(
      file.shared.size == t.bytes,
      "the file's length differs from the fields'"
    )
    discard load(file.shared, t, fs)

proc writeRecord[T](
  file: FieldFile;
  fs: openArray[Field[T]];
  metadata: string;
  several: bool
) {.untyped, raises.} =
  requireFields(fs)
  require(file.shared.access == CreateFile, "writing requires IO[Write](path)")
  check(
    file.past == 0 or file.format in {SciDAC, ILDG},
    "only a SciDAC file holds several records"
  )
  let l = fs[0].lattice
  case file.format
  of SciDAC, ILDG, Automatic:
    if file.past == 0:
      let head = scidacHeader(l.fileDims, file.text)
      file.shared.put(0, head)
      file.past = head.len
    file.past = writeScidac(
      file.shared, file.past, fs, file.precision, metadata, file.format == ILDG
    )
  of NERSC: writeNersc(file.shared, fs, file.precision)
  of MILC: writeMilc(file.shared, fs)
  of OpenQCD: writeOpenQcd(file.shared, fs)
  of NumPy:
    writeNumpy(file.shared, fs, if several: fs.len else: 0, file.precision)
  of Binary:
    let t =
      binaryTransfer(wholeLattice(l), siteType(fs[0]), fs.len, file.precision)
    discard store(file.shared, t, fs)
  file.past = max(file.past, 1)

proc read*[T](
  file: FieldFile;
  f: var Field[T];
  record: int = 0
) {.untyped, raises.} =
  ## Read one record. After a wrong checksum the field's values are unusable.
  var fields = asArray(f)
  readRecord(file, fields, record, false)

proc read*[T](
  file: FieldFile;
  fs: var openArray[Field[T]];
  record: int = 0
) {.untyped, raises.} =
  ## Read one record that holds several fields, such as a gauge field's links.
  readRecord(file, fs, record, true)

proc write*[T](
  file: FieldFile;
  f: Field[T];
  metadata: string = ""
) {.untyped, raises.} =
  ## Add a record. The metadata describes it, in a format with room for that.
  writeRecord(file, asArray(f), metadata, false)

proc write*[T](
  file: FieldFile;
  fs: openArray[Field[T]];
  metadata: string = ""
) {.untyped, raises.} =
  ## Add a record that holds several fields, such as a gauge field's links.
  writeRecord(file, fs, metadata, true)

proc read*[T](f: var Field[T]; record: int = 0) {.untyped, raises.} =
  ## Read one record of the innermost file that is open.
  read(openFile(), f, record)

proc read*[T](
  fs: var openArray[Field[T]];
  record: int = 0
) {.untyped, raises.} =
  ## Read one record of several fields from the innermost file that is open.
  read(openFile(), fs, record)

proc write*[T](f: Field[T]; metadata: string = "") {.untyped, raises.} =
  ## Add a record to the innermost file that is open.
  write(openFile(), f, metadata)

proc write*[T](
  fs: openArray[Field[T]];
  metadata: string = ""
) {.untyped, raises.} =
  ## Add a record of several fields to the innermost file that is open.
  write(openFile(), fs, metadata)

proc readRegion*[T](
  f: var Field[T];
  region: FieldRegion;
  offset: int = 0;
  checked: bool = false;
  bigEndian: bool = false
) {.untyped, raises.} =
  ## Read these sites' values from the offset. Others keep theirs, or become
  ## zero in a field that had none.
  let t = regionTransfer(f, region, offset, checked, bigEndian)
  loadRegion(openFile().shared, f, t)

proc writeRegion*[T](
  f: Field[T];
  region: FieldRegion;
  offset: int = 0;
  checked: bool = false;
  bigEndian: bool = false
) {.untyped, raises.} =
  ## Write these sites' values at the offset. A CRC-32 follows a checked
  ## record.
  let t = regionTransfer(f, region, offset, checked, bigEndian)
  storeRegion(openFile().shared, f, t)

proc timesliceBytes*[T](f: Field[T]): int {.untyped.} =
  ## Length of a timeslice record.
  regionTransfer(f, timeslice(f.lattice, 0), 0, true, false).bytes + 4

proc readTimeslice*[T](
  f: var Field[T];
  t: int;
  offset: int = 0;
  bigEndian: bool = false
) {.untyped, raises.} =
  ## Read the plane t of the last dimension, and check its CRC-32.
  readRegion(f, timeslice(f.lattice, t), offset, true, bigEndian)

proc writeTimeslice*[T](
  f: Field[T];
  t: int;
  offset: int = 0;
  bigEndian: bool = false
) {.untyped, raises.} =
  ## Write the plane t of the last dimension, followed by its CRC-32.
  writeRegion(f, timeslice(f.lattice, t), offset, true, bigEndian)
