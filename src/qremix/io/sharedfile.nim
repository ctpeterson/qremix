#[
file: src/qremix/io/sharedfile.nim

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

## Files that all ranks read or write together. `sequester file` holds one
## open. A new file takes its name at the end of the scope, so a reader never
## sees an incomplete one. A Transfer places the values of some fields in a
## file, and load and store carry it out. Headers pass through the first
## rank. An error on any rank is raised on every rank.

import qremix/backend/execution
import qremix/field/private/nativeaccess
import qremix/io/regions
import qremix/io/sitetypes

type
  FileAccess* = enum
    ReadFile   ## Open an existing file.
    CreateFile ## Make a new file, or replace one.
    UpdateFile ## Write parts of a file in place.

  SharedFile* = ref object
    path: string
    access: FileAccess
    handle: pointer
    length: int

  Checks* = enum
    ## Checksums to compute over the stored bytes.
    NoChecks, SiteChecks, WordChecks, MilcChecks, StreamChecks

  Transfer* = object
    ## Where and how the values of some fields lie in a file.
    offset*: int
    region*: FieldRegion
    numbers*: seq[NumberRun]
    bigEndian*: bool
    checks*: Checks

  SiteSums* = object
    ## The checksums of a whole record. See io/siteplan.hpp.
    siteA*, siteB*, milcA*, milcB*, stream*, words*: uint32

  SiteStorage = object
    data: pointer
    lanes, bytes, leaf: int

  SitePlan = object
    fields: ptr SiteStorage
    numbers: ptr NumberRun
    dense, packed: ptr int
    runs, siteBytes, swapped, checks, rank, parity: int
    extent, local, start: Coordinates

proc openHandle(
  path: cstring;
  mode: int
): pointer {.importc: "qcomm_file_open".}

proc closeHandle(
  file: pointer;
  publish: bool
): bool {.importc: "qcomm_file_close".}

proc handleSize(file: pointer): int {.importc: "qcomm_file_size".}

proc handleBytes(
  file: pointer;
  offset: int;
  data: pointer;
  count: int;
  writing: bool
): bool {.importc: "qcomm_file_bytes".}

proc handleSites(
  file: pointer;
  offset: int;
  plan: ptr SitePlan;
  writing: bool;
  sums: ptr SiteSums
): bool {.importc: "qcomm_file_sites".}

proc problem(): cstring {.importc: "qcomm_file_problem".}

proc check*(ok: bool; message: string) {.raises.} =
  ## Raise ValueError unless a file has the expected contents.
  if not ok:
    exc = newException(Exception, message)
    raise ValueError

proc succeed(ok: bool; path: string) {.raises.} =
  if not ok:
    exc = newException(Exception, path & ": " & fromCString(problem()))
    raise IOError

proc fail*(message: string) {.raises.} =
  exc = newException(Exception, message)
  raise ValueError

func sharedFile*(path: string; access: FileAccess): SharedFile =
  ## Name a file to sequester.
  SharedFile(path: path, access: access, handle: cast[pointer](0))

func path*(file: SharedFile): string = file.path

func access*(file: SharedFile): FileAccess = file.access

func size*(file: SharedFile): int =
  ## Bytes in the file when it was opened.
  file.length

proc beginSequestration*(file: SharedFile): SharedFile {.raises.} =
  require(file.handle == nil, "the file is already open")
  for c in file.path: check(c != '\0', "null byte in a file name")
  var name = file.path
  file.handle = openHandle(name.toCString, ord(file.access))
  succeed(file.handle != nil, name)
  file.length = handleSize(file.handle)
  file

proc finish(file: SharedFile; publish: bool): bool =
  let handle = file.handle
  file.handle = cast[pointer](0)
  closeHandle(handle, publish)

proc completeSequestration*(file: SharedFile) {.raises.} =
  succeed(finish(file, true), file.path)

proc endSequestration*(file: SharedFile) =
  # Leaving early abandons a new file.
  if file.handle != nil: discard finish(file, false)

proc get*(file: SharedFile; offset, count: int): string {.raises.} =
  ## Read bytes on every rank.
  require(file.handle != nil, "reading a file needs sequester")
  check(
    offset >= 0 and count >= 0 and count <= file.size - offset,
    "the file ends early"
  )
  result = newString(count)
  if count > 0:
    let data = beginStore(result, count)
    if data == nil: raise OutOfMemError
    let ok = handleBytes(file.handle, offset, data, count, false)
    endStore(result)
    succeed(ok, file.path)

proc put*(file: SharedFile; offset: int; text: string) {.raises.} =
  ## Write the first rank's bytes.
  require(file.handle != nil, "writing a file needs sequester")
  var data = text
  if data.len > 0:
    let ok = handleBytes(file.handle, offset, data.toCString, data.len, true)
    succeed(ok, file.path)

proc siteBytes*(t: Transfer): int = bytes(t.numbers)

proc bytes*(t: Transfer): int =
  ## Length of the record in the file.
  let size = t.siteBytes
  require(
    t.offset >= 0 and t.region.sites <= (high(int) - t.offset) div size,
    "record exceeds the range of a file"
  )
  t.region.sites*size

proc move(
  file: SharedFile;
  t: Transfer;
  storage: seq[SiteStorage];
  writing: bool
): SiteSums {.raises.} =
  var
    storage = storage
    numbers = t.numbers
    dense = t.region.dense
    packed = t.region.packed

  # A rank may hold no sites of the region.
  dense.add 0
  packed.add 0

  var plan = SitePlan(
    fields: addr storage[0],
    numbers: addr numbers[0],
    dense: addr dense[0],
    packed: addr packed[0],
    runs: numbers.len,
    siteBytes: t.siteBytes,
    swapped: ord(t.bigEndian != defined(bigEndian)),
    checks: if t.checks == NoChecks: 0 else: 1 shl (ord(t.checks) - 1),
    rank: t.region.rank,
    parity: t.region.parity,
    extent: t.region.extent,
    local: t.region.local,
    start: t.region.start
  )
  require(file.handle != nil, "a transfer needs sequester")
  discard t.bytes
  result = default(SiteSums)
  let ok = handleSites(file.handle, t.offset, addr plan, writing, addr result)
  succeed(ok, file.path)

proc storage[T](f: Field[T]; data: pointer): SiteStorage {.untyped.} =
  SiteStorage(
    data: data,
    lanes: f.storageLanes,
    bytes: sizeof(T),
    leaf: componentBytes(f)
  )

proc requireFields*[T](fs: openArray[Field[T]]) {.untyped.} =
  ## Fields in one record lie on one lattice.
  require(fs.len > 0, "no fields to read or write")
  for i in 1..<fs.len:
    require(
      fs[i].lattice.geometry.identity == fs[0].lattice.geometry.identity,
      "fields of one record lie on different lattices"
    )

proc store*[T](
  file: SharedFile;
  t: Transfer;
  fs: openArray[Field[T]]
): SiteSums {.untyped, raises.} =
  ## Write fields. The transfer names each by its index.
  requireFields(fs)
  require(
    fs[0].lattice.geometry.identity == t.region.lattice.geometry.identity,
    "region belongs to another lattice"
  )
  for i in 0..<fs.len:
    require(fs[i].storageReady, "cannot write an uninitialized field")
  within Host:
    var
      views: seq[FieldView[T, Read]] = @[]
      sites: seq[SiteStorage] = @[]
    for i in 0..<fs.len:
      views.add fs[i].view(Read)
      sites.add storage(fs[i], viewBuffer(views[i]))
    result = move(file, t, sites, true)

proc load*[T](
  file: SharedFile;
  t: Transfer;
  fs: var openArray[Field[T]]
): SiteSums {.untyped, raises.} =
  ## Read fields. Sites outside the region keep their values, or become zero
  ## in a field that had none.
  requireFields(fs)
  require(
    fs[0].lattice.geometry.identity == t.region.lattice.geometry.identity,
    "region belongs to another lattice"
  )
  let l = fs[0].lattice
  within Host:
    var
      views: seq[FieldView[T, Write]] = @[]
      sites: seq[SiteStorage] = @[]
    for i in 0..<fs.len:
      let ready = fs[i].storageReady
      views.add fusionWrite(executionContext, fs[i], ready and t.region.partial)
      if t.region.partial and not ready:
        for n in l.sites(Dense): views[i][n] = default(T)
      sites.add storage(fs[i], viewBuffer(views[i]))
    result = move(file, t, sites, false)

template asArray*[T](f: Field[T]): untyped {.untyped.} =
  ## One field in place of an array of them.
  toOpenArray(cast[ptr UncheckedArray[Field[T]]](addr f), 0, 0)
