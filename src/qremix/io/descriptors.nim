#[
file: src/qremix/io/descriptors.nim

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

## Bytes of files, and the system's explanation of what goes wrong.

import qremix/backend/threads

import std/atomics
import std/dirs
import std/paths
import std/posix/posix

const EndsEarly* = -1
  ## The problem of reading past the end of a file

const Piece = 1 shl 22
  ## Bytes that one call of pread or pwrite moves at most

type MoveJob = object
  ## What the threads share while they move pieces of a file
  file: cint
  data: uint
  count, offset: int
  writing: bool
  problem: int

proc pread(
  file: cint;
  data: pointer;
  count: csize_t;
  offset: Off
): int {.importc: "pread".}

proc pwrite(
  file: cint;
  data: pointer;
  count: csize_t;
  offset: Off
): int {.importc: "pwrite".}

proc mkstemp(name: cstring): cint {.importc: "mkstemp".}
proc fchmod(file: cint; mode: Mode): cint {.importc: "fchmod".}
proc umask(mode: Mode): Mode {.importc: "umask".}

proc explain*(problem: int): string =
  ## Empty without a problem
  if problem == 0: ""
  elif problem == EndsEarly: "the file ends early"
  else: fromCString(strerror(cint(problem)))

proc lastProblem*(): string = explain(int(errno()))

proc openFile*(path: string; writing, creating: bool): int =
  ## A descriptor, or a negative number
  var
    name = path
    flags = if writing: O_RDWR else: O_RDONLY
  if creating: flags = flags or O_CREAT
  int(open(name.toCString, flags, 0o666))

proc closeFile*(file: int): bool = close(cint(file)) == 0

proc fileSize*(file: int): int =
  ## Bytes in a file, or zero when the system cannot tell.
  var info = default(Stat)
  if fstat(cint(file), info) == 0: int(info.st_size) else: 0

proc createTemporary*(path: string; temporary: var string): int =
  ## Create a file next to another one. It gets the permissions of any other
  ## new file.
  let parent = $parentDir(path(path))
  if parent.len > 0:
    try: createDir(path(parent))
    except: discard # The file cannot be created either.
  temporary = path & ".remix-XXXXXX"
  result = int(mkstemp(temporary.toCString))
  if result >= 0:
    let mask = umask(0)
    discard umask(mask)
    discard fchmod(cint(result), 0o666 and not mask)

proc renameFile*(old, new: string): bool =
  var
    a = old
    b = new
  rename(a.toCString, b.toCString) == 0

proc removeFile*(path: string) =
  var name = path
  discard unlink(name.toCString)

proc movePieces(job: ptr MoveJob; first, past: int) {.cdecl.} =
  let stop = min(job.count, past*Piece)
  var at = first*Piece
  while at < stop:
    let
      p = cast[pointer](job.data + uint(at))
      n = csize_t(min(Piece, stop - at))
      offset = Off(job.offset + at)
      moved =
        if job.writing: pwrite(job.file, p, n, offset)
        else: pread(job.file, p, n, offset)
    if moved < 0 and errno() == EINTR: continue
    if moved <= 0:
      let problem = if moved == 0: EndsEarly else: int(errno())
      atomicStore(job.problem, problem)
      return
    at += moved

proc moveBytes*(
  file: int;
  data: pointer;
  count: int,
  offset: int;
  writing: bool;
  shared = true
): int =
  ## Copy bytes between memory and a file, and return the problem. The
  ## threads share the work, unless one of them asks for it.
  let pieces = (count + Piece - 1) div Piece
  var job = MoveJob(
    file: cint(file), data: cast[uint](data), count: count, offset: offset,
    writing: writing, problem: 0
  )
  if shared: shareRange(pieces, addr job, cast[RangeBody](movePieces))
  elif pieces > 0: movePieces(addr job, 0, pieces)
  job.problem
