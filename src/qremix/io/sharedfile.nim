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
import qremix/backend/memory
import qremix/backend/threads
import qremix/comms/communicator
import qremix/comms/job
import qremix/field/private/nativeaccess
import qremix/io/descriptors
import qremix/io/regions
import qremix/io/siteimages
import qremix/io/sitetypes

import std/atomics

export Checks, SiteSums

type
  FileAccess* = enum
    ## What ranks do with a shared file
    ReadFile   ## Open an existing file.
    CreateFile ## Make a new file, or replace one.
    UpdateFile ## Write parts of a file in place.

  SharedFile* = ref object
    ## A file that all ranks open, read and write together
    path, temporary: string
    access: FileAccess
    descriptor: int ## Negative while the file is closed
    length: int

type
  Transfer* = object
    ## Where and how the values of some fields lie in a file.
    offset*: int
    region*: FieldRegion
    numbers*: seq[NumberRun]
    bigEndian*: bool
    checks*: Checks

type
  Box = object
    ## One rank's part of a region
    start, local: Coordinates

  StreamJob = object
    ## What the threads share while they move this rank's adjacent sites
    images: ptr SiteImages
    sums: ptr SiteSums
    file, offset, step, problem: int
    writing: bool

proc check*(ok: bool; message: string) {.raises.} =
  ## Raise ValueError unless a file has the expected contents.
  if not ok:
    exc = newException(Exception, message)
    raise ValueError

proc agreed(problem: string): string =
  ## The problem of the first rank that has one
  let
    j = activeJob()
    mine = if problem.len == 0: j.size else: j.rank
    first = reduced(j.everyone, mine, Least)
  result = problem
  if first < j.size: broadcast(result, first)

proc succeed(problem, path: string) {.raises.} =
  ## Raise a problem of any rank on every rank.
  let shared = agreed(problem)
  if shared.len > 0:
    exc = newException(Exception, path & ": " & shared)
    raise IOError

proc fail*(message: string) {.raises.} =
  ## Raise ValueError with this message.
  exc = newException(Exception, message)
  raise ValueError

func sharedFile*(path: string; access: FileAccess): SharedFile =
  ## Name a file to sequester.
  SharedFile(path: path, access: access, descriptor: -1)

func path*(file: SharedFile): string = file.path

func access*(file: SharedFile): FileAccess = file.access

func size*(file: SharedFile): int =
  ## Bytes in the file when it was opened.
  file.length

func mixed(key: uint64; x: uint64): uint64 =
  ## A step of the FNV-1a hash, taking a whole word
  (key xor x)*1099511628211'u64

proc open(file: SharedFile): string =
  ## Collectively open a file, and return this rank's problem. The first rank
  ## creates a new file before the others open it.
  let
    writing = file.access != ReadFile
    first = worldRank() == 0
  var name = file.path
  if first:
    file.descriptor =
      if file.access == CreateFile: createTemporary(file.path, file.temporary)
      else: openFile(file.path, writing, writing)
    if file.descriptor < 0: result = lastProblem()
    else: result = ""
  else: result = ""
  result = agreed(result)
  if result.len > 0: return

  if file.access == CreateFile:
    broadcast(file.temporary, 0)
    name = file.temporary
  if not first: file.descriptor = openFile(name, writing, false)
  result = agreed(if file.descriptor < 0: lastProblem() else: "")

proc beginSequestration*(file: SharedFile): SharedFile {.raises.} =
  ## Open the file on every rank, and learn its size from the first rank. A
  ## new file has a temporary name next to its own. Fails on every rank if
  ## any rank cannot open the file.
  var key = 14695981039346656037'u64
  require(file.descriptor < 0, "the file is already open")
  check(file.path.len > 0, "empty file name")
  for c in file.path:
    check(c != '\0', "null byte in a file name")
    key = mixed(key, uint64(ord(c)))
  agree(
    activeJob(), OpeningFile, uint64(ord(file.access)), key, always = true
  )

  let problem = open(file)
  if problem.len > 0:
    if file.descriptor >= 0: discard closeFile(file.descriptor)
    file.descriptor = -1
    if file.temporary.len > 0 and worldRank() == 0: removeFile(file.temporary)
    file.temporary = ""
  succeed(problem, file.path)

  file.length = if worldRank() == 0: fileSize(file.descriptor) else: 0
  broadcast(file.length, 0)
  file

proc finish(file: SharedFile; publish: bool): string =
  ## Collectively close a file, and return the problem.
  agree(activeJob(), ClosingFile, uint64(ord(publish)))
  let closed = closeFile(file.descriptor)
  result = agreed(if closed: "" else: lastProblem())
  file.descriptor = -1
  if file.temporary.len == 0: return

  # A new file takes its name once it is complete.
  var problem = ""
  if worldRank() == 0:
    let complete = publish and result.len == 0
    if complete and not renameFile(file.temporary, file.path):
      problem = lastProblem()
    if not complete or problem.len > 0: removeFile(file.temporary)
  file.temporary = ""
  problem = agreed(problem)
  if result.len == 0: result = problem

proc completeSequestration*(file: SharedFile) {.raises.} =
  ## Close the file at the end of a scope that was not left early. A new file
  ## takes its name.
  succeed(finish(file, true), file.path)

proc endSequestration*(file: SharedFile) =
  ## Close the file if the scope was left early. That abandons a new file.
  if file.descriptor >= 0: discard finish(file, false)

proc get*(file: SharedFile; offset, count: int): string {.raises.} =
  ## Read bytes on every rank. The first rank reads them and sends them to the
  ## others.
  require(file.descriptor >= 0, "reading a file needs sequester")
  check(
    offset >= 0 and count >= 0 and count <= file.size - offset,
    "the file ends early"
  )
  agree(activeJob(), MovingBytes, agreed(offset), agreed(count))
  result = newString(count)
  if count > 0:
    let data = beginStore(result, count)
    var problem = 0
    if worldRank() == 0:
      problem = moveBytes(file.descriptor, data, count, offset, false)
    broadcast(activeJob().everyone, data, count, 0)
    endStore(result)
    succeed(explain(problem), file.path)

proc put*(file: SharedFile; offset: int; text: string) {.raises.} =
  ## Write the first rank's bytes.
  require(file.descriptor >= 0, "writing a file needs sequester")
  agree(activeJob(), MovingBytes, agreed(offset), agreed(text.len), 1)
  if text.len > 0:
    var
      data = text
      problem = 0
    if worldRank() == 0:
      let p = beginStore(data, data.len)
      problem = moveBytes(file.descriptor, p, data.len, offset, true)
      endStore(data)
    succeed(explain(problem), file.path)

proc siteBytes*(t: Transfer): int = bytes(t.numbers)

proc bytes*(t: Transfer): int =
  ## Length of the record in the file.
  let size = t.siteBytes
  require(
    t.offset >= 0 and t.region.sites <= (high(int) - t.offset) div size,
    "record exceeds the range of a file"
  )
  t.region.sites*size

# One rank's part of a region, in rows along the first axis

func rowsBefore(b: Box; r: FieldRegion; row: int): int =
  ## How many of its rows come before this row of the file
  var
    below = 1
    count = 1
  for d in 1..<r.rank:
    below *= r.extent[d]
    count *= b.local[d]
  if row >= below: return count
  result = 0
  for e in 1..<r.rank:
    let d = r.rank - e
    if count == 0: break
    below = below div r.extent[d]
    count = count div b.local[d]
    let x = row div below mod r.extent[d] - b.start[d]
    result += min(max(x, 0), b.local[d])*count
    if x < 0 or x >= b.local[d]: break

func place(b: Box; r: FieldRegion; row: int): int =
  ## The row of the file that is this one of its rows
  var
    weight = 1
    rest = row
  result = 0
  for d in 1..<r.rank:
    result += (b.start[d] + rest mod b.local[d])*weight
    rest = rest div b.local[d]
    weight *= r.extent[d]

func after(p: Address; bytes: int): pointer =
  cast[pointer](cast[uint](p) + uint(bytes))

proc trade(
  file: int;
  offset: int;
  region: FieldRegion;
  images: var SiteImages;
  siteBytes: int;
  writing: bool;
  sums: var SiteSums
): int =
  ## The ranks' sites are interleaved in the file. Every rank is in charge of
  ## a part of the file, and the others trade sites with it, some rows at a
  ## time.
  let
    j = activeJob()
    mine = Box(start: region.start, local: region.local)
    boxes = gathered(j.everyone, mine)
  var rows = 1
  for d in 1..<region.rank: rows *= region.extent[d]
  let
    rowBytes = region.extent[0]*siteBytes
    part = (rows + j.size - 1) div j.size
    # Pieces of 4 MiB stay in the cache, and file systems still like them.
    step = min(max((1 shl 22) div rowBytes, 1), part)
    stretch = newScratch(step*rowBytes, false)

  var
    ours = newSeq[cint](j.size)
    oursAt = newSeq[cint](j.size)
    theirs = newSeq[cint](j.size)
    theirsAt = newSeq[cint](j.size)
    image = Scratch()
    traded = Scratch()
    imageBytes = 0
    tradedBytes = 0
    done = 0
  result = 0
  while done < part:
    # The rows that a rank in charge of them moves in this turn
    template firstOf(rank: int): int = min(rows, rank*part + done)

    template pastOf(rank: int): int =
      min(rows, rank*part + min(part, done + step))

    # What this rank trades with each rank in this turn, and room for it
    let
      begin = firstOf(j.rank)
      past = max(begin, pastOf(j.rank))
    var
      here = 0
      there = 0
    for r in 0..<j.size:
      oursAt[r] = cint(here)
      theirsAt[r] = cint(there)
      let
        a = rowsBefore(mine, region, pastOf(r)) -
          rowsBefore(mine, region, firstOf(r))
        b = rowsBefore(boxes[r], region, past) -
          rowsBefore(boxes[r], region, begin)
      ours[r] = cint(a*mine.local[0])
      theirs[r] = cint(b*boxes[r].local[0])
      here += int(ours[r])
      there += int(theirs[r])
    if imageBytes < here*siteBytes:
      imageBytes = here*siteBytes
      image = newScratch(imageBytes, false)
    if tradedBytes < there*siteBytes:
      tradedBytes = there*siteBytes
      traded = newScratch(tradedBytes, false)

    template copyImages() =
      for r in 0..<j.size:
        if ours[r] > 0:
          shareRows(
            images, after(image.data, int(oursAt[r])*siteBytes),
            rowsBefore(mine, region, firstOf(r)),
            rowsBefore(mine, region, pastOf(r)), sums
          )

    template arrange() =
      for r in 0..<j.size:
        let
          box = boxes[r]
          width = box.local[0]*siteBytes
          start = rowsBefore(box, region, begin)
        var i = 0
        while i*box.local[0] < int(theirs[r]):
          let
            a = after(traded.data, int(theirsAt[r])*siteBytes + i*width)
            row = place(box, region, start + i) - begin
            b = after(
              stretch.data, row*rowBytes + box.start[0]*siteBytes
            )
          if writing: copyMem(b, a, width)
          else: copyMem(a, b, width)
          inc i

    template moveStretch() =
      if result == 0 and past > begin:
        result = moveBytes(
          file, after(stretch.data, 0), (past - begin)*rowBytes,
          offset + begin*rowBytes, writing
        )

    if writing:
      copyImages()
      tradeBlocks(
        j.everyone, after(image.data, 0), ours, oursAt,
        after(traded.data, 0), theirs, theirsAt, siteBytes
      )
      arrange()
      moveStretch()
    else:
      moveStretch()
      arrange()
      tradeBlocks(
        j.everyone, after(traded.data, 0), theirs, theirsAt,
        after(image.data, 0), ours, oursAt, siteBytes
      )
      copyImages()
    done += step

# This rank's sites are adjacent in the file. Every thread moves its own
# pieces, small enough to stay in its cache.

proc streamPieces(job: ptr StreamJob; first, past: int) {.cdecl.} =
  let
    width = job.images.rowBytes
    image = newScratch(job.step*width, false)
  for piece in first..<past:
    if atomicLoad(job.problem) != 0: return
    let
      a = piece*job.step
      b = min(job.images.rows, a + job.step)
    if job.writing: copyRows(job.images, after(image.data, 0), a, b, job.sums)
    let problem = moveBytes(
      job.file, after(image.data, 0), (b - a)*width, job.offset + a*width,
      job.writing, shared = false
    )
    if problem != 0: atomicStore(job.problem, problem)
    elif not job.writing:
      copyRows(job.images, after(image.data, 0), a, b, job.sums)

proc stream(
  file: int,
  offset: int;
  images: var SiteImages;
  writing: bool;
  sums: var SiteSums
): int =
  var job = StreamJob(
    images: addr images, sums: addr sums, file: file, offset: offset,
    step: max(1, (1 shl 20) div max(1, images.rowBytes)), writing: writing
  )
  shareRange(
    (images.rows + job.step - 1) div job.step, addr job,
    cast[RangeBody](streamPieces)
  )
  job.problem

proc move(
  file: SharedFile;
  t: Transfer;
  storage: seq[SiteStorage];
  writing: bool
): SiteSums {.raises.} =
  ## Collectively move the sites of a region to or from their image.
  require(file.descriptor >= 0, "a transfer needs sequester")
  let
    j = activeJob()
    r = t.region
    siteBytes = t.siteBytes
  discard t.bytes
  var
    key = mixed(mixed(uint64(r.rank), agreed(siteBytes)), agreed(t.offset))
    volume = 1
    count = 1
    position = 0
    contiguous = true
    partial = false
  for d in 0..<r.rank:
    if partial and r.local[d] > 1: contiguous = false
    partial = partial or r.local[d] < r.extent[d]
    position += r.start[d]*volume
    volume *= r.extent[d]
    count *= r.local[d]
    key = mixed(key, agreed(r.extent[d]))
  agree(
    j, MovingSites, key, uint64(ord(writing)), uint64(ord(t.checks)), true
  )

  let interleaved = not contiguous and count > 0
  var
    images = newSiteImages(
      r, t.numbers, storage, t.bigEndian != defined(bigEndian), t.checks,
      writing
    )
    problem = 0
  result = default(SiteSums)
  if reduced(j.everyone, ord(interleaved), Greatest) == 1:
    problem = trade(
      file.descriptor, t.offset, r, images, siteBytes, writing, result
    )
  elif count > 0:
    problem = stream(
      file.descriptor, t.offset + position*siteBytes, images, writing, result
    )
  succeed(explain(problem), file.path)
  reduce(j.everyone, addr result.siteA, 5, Xor)
  reduce(j.everyone, addr result.words, 1, Sum)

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
