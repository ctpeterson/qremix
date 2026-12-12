#[
file: src/qremix/backend/memory.nim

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

## Memory of fields, halos and the tables of stencils, on the host and on the
## device. Keeping both copies of a buffer coherent from the modes of its
## views, caching freed allocations by size, and moving the buffers unused for
## longest off a full device follow the memory manager of Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/device
import qremix/comms/job

import std/envvars

export Address

const SmallestSpare = 1 shl 16 ## Smaller blocks are quick to allocate.

type
  DeviceMemory* = object
    ## Counts and bytes of memory on one rank's device. A build for the CPU
    ## reports zeros.
    used*: int ## bytes in use now
    spare*: int ## bytes freed by the program and kept for its next allocation
    peak*: int ## most bytes in use at once
    limit*: int ## bytes to keep on the device, which REMIX_DEVICE_MEMORY sets
    sent*: int ## bytes copied to the device
    fetched*: int ## bytes copied from the device
    requests*: int ## allocations made by the program
    reused*: int ## allocations answered with spare memory
    evictions*: int ## times a field, halo or table left a full device

type
  Started = object
    event: Event
    pending: bool
    marked: bool ## Whether the event stands for what was started last
    copies: bool ## Whether the host's memory is being copied

  Work* = ref Started
    ## What an execution context has started on the device

type
  Mode* = enum
    ## How a view uses its buffer. Reading and Writing need the contents, and
    ## Overwriting replaces them without reading them.
    Reading, Writing, Overwriting

type
  Copy = object
    ## A copy is current if its version is the buffer's. Writing moves the
    ## buffer and the copy written to a new version, which leaves the other
    ## copy behind.
    data: Address
    version, views: int

  Storage = object
    identity, bytes, version: int
    host, device: Copy
    writing: bool
    place: int  ## Among the buffers on the device
    closed: int ## When the last view of the device's copy closed

  Buffer* = ref Storage
    ## Memory that follows its views between the host and the device

type
  Scratch* = object
    ## Memory for the length of a scope
    data*: Address
    bytes: int
    onDevice: bool

type
  Block = object
    data: Address
    bytes: int

  Spares = object
    ## Freed blocks, the oldest first
    blocks: seq[Block]
    bytes: int

  Engine = ref object
    stats: DeviceMemory
    spares: Spares ## On the device
    hostSpares: Spares
    hostUsed, hostPeak: int
    resident: seq[ptr Storage] ## Buffers with a copy on the device
    identities, closings: int

let engine = Engine(stats: DeviceMemory(limit: -1))

proc allocateAligned(
  p: ptr Address;
  alignment: csize_t,
  bytes: csize_t
): cint {.importc: "posix_memalign", header: "<stdlib.h>".}

proc freeAligned(p: Address) {.importc: "free", header: "<stdlib.h>".}

proc newIdentity*(): int =
  ## A number that no earlier call on this rank has returned
  inc engine.identities
  engine.identities

# Memory is slow to allocate and to free, and whole-field operations need
# temporaries of a few sizes over and over. On the host, the system clears
# every page of a new block when it is first used, which can take longer than
# the operation. Freed blocks are handed out again to requests of the same
# size. The driver gets those of the device back when it runs out, or when
# they exceed what the program has used at once. On the host, spare blocks
# never make a program larger than it was before.

proc keep(s: var Spares; p: Address; bytes: int) =
  s.blocks.add Block(data: p, bytes: bytes)
  s.bytes += bytes

proc take(s: var Spares; bytes: int): Address =
  ## A block of this size, or nil
  for i in countdown(s.blocks.len - 1, 0):
    if s.blocks[i].bytes == bytes:
      result = s.blocks[i].data
      s.blocks.delete i
      s.bytes -= bytes
      return
  result = nil

proc takeOldest(s: var Spares): Address =
  result = s.blocks[0].data
  s.bytes -= s.blocks[0].bytes
  s.blocks.delete 0

proc releaseSpare(e: Engine): bool =
  ## Return the oldest spare block to the driver.
  if e.spares.blocks.len == 0: return false
  driverFree(takeOldest(e.spares))
  true

proc freeDevice(p: Address; bytes: int) =
  ## Only work in the main stream may still use the block, as whatever gets
  ## the block next comes after that.
  if p == nil: return
  let e = engine
  e.stats.used -= bytes
  keep(e.spares, p, bytes)
  while e.spares.bytes > e.stats.peak: discard releaseSpare(e)

proc allocateHost(bytes: int): Address =
  let e = engine
  result = nil
  e.hostUsed += bytes
  if bytes >= SmallestSpare:
    result = take(e.hostSpares, bytes)
    while e.hostUsed + e.hostSpares.bytes > e.hostPeak and
        e.hostSpares.blocks.len > 0:
      freeAligned(takeOldest(e.hostSpares))
  e.hostPeak = max(e.hostPeak, e.hostUsed)
  if result != nil: return

  if allocateAligned(addr result, 64, csize_t(bytes)) != 0:
    fail("host allocation failed")

proc freeHost(p: Address; bytes: int) =
  if p == nil: return
  let e = engine
  e.hostUsed -= bytes
  if bytes >= SmallestSpare and
      e.hostUsed + e.hostSpares.bytes + bytes <= e.hostPeak:
    keep(e.hostSpares, p, bytes)
  else: freeAligned(p)

proc fill(
  p: Address;
  value: cint;
  bytes: csize_t
): Address {.importc: "memset", header: "<string.h>".}

proc fillBytes*(p: Address; value, bytes: int) =
  ## Set bytes on the host.
  if bytes > 0: discard fill(p, cint(value), csize_t(bytes))

proc copyBytes*(to, source: Address; bytes: int) =
  ## Copy to, from or within the device, and wait for the copy and for the
  ## work before it in the main stream.
  if bytes == 0: return
  startCopy(to, source, bytes)
  finish(mainStream())

proc `=destroy`(w: Started) = release(w.event)
proc `=wasMoved`(w: var Started) = w.event = Event()

proc started*(w: Work; stream: Stream) =
  ## Remember the device work that was started last.
  record(w.event, stream)
  w.marked = true
  w.pending = true

proc started*(w: Work) =
  ## The same in the main stream. If nothing waits for the work, its event
  ## need not be recorded.
  w.marked = false
  w.pending = true

proc mark(w: Work) =
  if not w.marked: record(w.event, mainStream())
  w.marked = true

proc finished*(w: Work): bool =
  ## Whether the work is done. It does not wait.
  if w.pending:
    mark(w)
    if finished(w.event): w.pending = false
  not w.pending

proc wait*(w: Work) =
  ## Wait until the work is done.
  if w.pending:
    mark(w)
    wait(w.event)
  w.pending = false
  w.copies = false

func copies*(w: Work): bool =
  ## Whether the work may still be copying the host's memory
  w.pending and w.copies

# Bytes to keep on the device. Open views can take more.

proc parseBytes(text: string): int =
  ## A number, maybe in units of K, M or G
  var
    i = 0
    unit = 1
  result = 0
  while i < text.len and text[i] in {'0'..'9'}:
    if result > high(int) div 1024: fail("invalid REMIX_DEVICE_MEMORY")
    result = 10*result + ord(text[i]) - ord('0')
    inc i
  if i > 0 and i == text.len - 1:
    case text[i]
    of 'k', 'K': unit = 1 shl 10
    of 'm', 'M': unit = 1 shl 20
    of 'g', 'G': unit = 1 shl 30
    else: i = 0
    inc i
  if i == 0 or i < text.len or result > high(int) div unit:
    fail("invalid REMIX_DEVICE_MEMORY")
  result *= unit

proc limit(e: Engine): int =
  if e.stats.limit < 0:
    e.stats.limit =
      if not onGpu: 0
      elif existsEnv("REMIX_DEVICE_MEMORY"):
        parseBytes(getEnv("REMIX_DEVICE_MEMORY"))
      else:
        # Leave a tenth of the device to its driver and to MPI.
        (driverMemory() div 10)*9 div activeJob().deviceRanks
  e.stats.limit

proc deviceMemory*(): DeviceMemory =
  ## Report what this rank has on its device.
  discard limit(engine)
  result = engine.stats
  result.spare = engine.spares.bytes

proc overLimit(e: Engine; more = 0): bool =
  e.stats.used + e.spares.bytes + more > limit(e)

# Buffers

func current(b: Storage; onDevice: bool): bool =
  (if onDevice: b.device.version else: b.host.version) == b.version

func empty(b: Storage): bool =
  ## Nothing has been written, or the contents were given up.
  not current(b, false) and not current(b, true)

proc leaveDevice(e: Engine; b: ptr Storage) =
  if b.device.data == nil: return
  let last = e.resident[e.resident.len - 1]
  e.resident[b.place] = last
  last.place = b.place
  e.resident.shrink(e.resident.len - 1)
  freeDevice(b.device.data, b.bytes)
  b.device = Copy(data: nil, version: -1)

proc update(e: Engine; b: ptr Storage; onDevice: bool; work: nil Work) =
  ## Bring one copy up to date with the other.
  if b.bytes > 0:
    if onDevice:
      startCopy(b.device.data, b.host.data, b.bytes)
      e.stats.sent += b.bytes
    else:
      startCopy(b.host.data, b.device.data, b.bytes)
      e.stats.fetched += b.bytes
    # A copy to the device can complete with an execution context.
    if work != nil:
      started(work)
      work.copies = true
    else: finish(mainStream())
  if onDevice: b.device.version = b.version
  else: b.host.version = b.version

proc evict(e: Engine): bool =
  ## Take the device's copy from the buffer that has been without views for
  ## longest. Kernels may still use the copy. Those that use its memory later
  ## follow them in the stream. Moving a buffer leaves its version alone: its
  ## halos stay valid, and ranks need not move the same ones.
  var oldest = -1
  for i in 0..<e.resident.len:
    if e.resident[i].device.views == 0 and
        (oldest < 0 or e.resident[i].closed < e.resident[oldest].closed):
      oldest = i
  if oldest < 0: return false
  let b = e.resident[oldest]
  if current(b[], true) and not current(b[], false):
    if b.host.data == nil: b.host.data = allocateHost(b.bytes)
    update(e, b, false, nil)
  leaveDevice(e, b)
  inc e.stats.evictions
  true

proc reclaim(e: Engine): bool = releaseSpare(e) or evict(e)

proc allocateDevice(bytes: int): Address =
  let e = engine
  inc e.stats.requests
  while true:
    result = take(e.spares, bytes)
    if result != nil:
      inc e.stats.reused
      break
    if overLimit(e, bytes) and reclaim(e): continue
    result = driverAllocate(bytes)
    if result != nil: break
    if not reclaim(e):
      fail("out of device memory: open views and halos use all of it")
  e.stats.used += bytes
  e.stats.peak = max(e.stats.peak, e.stats.used)

proc `=destroy`(b: Storage) =
  leaveDevice(engine, addr b)
  freeHost(b.host.data, b.bytes)

proc `=wasMoved`(b: var Storage) =
  b.host.data = nil
  b.device.data = nil

proc `=copy`(dst: var Storage; src: Storage) {.error.}
proc `=dup`(b: Storage): Storage {.error.}

proc newBuffer*(bytes: int): Buffer =
  ## A buffer of this many bytes. It takes memory when a view first opens it,
  ## and has no contents until a view writes them.
  if bytes < 0: fail("invalid buffer size")
  Buffer(
    identity: newIdentity(), bytes: bytes,
    host: Copy(data: nil, version: -1), device: Copy(data: nil, version: -1)
  )

func identity*(b: Buffer): int = b.identity
func bytes*(b: Buffer): int = b.bytes
func version*(b: Buffer): int = b.version

func ready*(b: Buffer): bool =
  ## Whether the buffer has contents
  not empty(b[])

func onDevice*(b: Buffer): bool =
  ## Whether the device's copy is current
  current(b[], true)

proc clear*(b: Buffer) =
  ## Give up the contents.
  if b.host.views > 0 or b.device.views > 0:
    fail("changing parity with a live field view")
  inc b.version

proc address(b: var Storage): ptr Storage = addr b

proc open*(
  b: Buffer;
  onDevice: bool;
  mode: Mode;
  work: nil Work = nil
): Address =
  ## Where the contents are until the buffer is closed. With `work`, its
  ## owner waits for them to arrive.
  let e = engine
  if b.writing or
      (mode != Reading and (b.host.views > 0 or b.device.views > 0)):
    fail("conflicting field views")
  if mode != Overwriting and empty(b[]):
    fail("reading uninitialized field storage")

  # Memory for the copy where the view is
  if onDevice:
    if b.device.data == nil and b.bytes > 0:
      # Its own eviction must not be what makes room.
      inc b.device.views
      b.device.data = allocateDevice(b.bytes)
      dec b.device.views
      b.place = e.resident.len
      e.resident.add address(b[])
  elif b.host.data == nil and b.bytes > 0: b.host.data = allocateHost(b.bytes)

  # Contents, unless the view replaces them
  if mode != Overwriting and not current(b[], onDevice):
    update(e, address(b[]), onDevice, if onDevice: work else: nil)
  if mode != Reading:
    inc b.version
    b.writing = true
  if onDevice:
    if mode != Reading: b.device.version = b.version
    inc b.device.views
    b.device.data
  else:
    if mode != Reading: b.host.version = b.version
    inc b.host.views
    b.host.data

proc close*(b: Buffer; onDevice: bool; mode: Mode) =
  ## Work in the main stream may still use the device's copy.
  if mode != Reading: b.writing = false
  if onDevice:
    let e = engine
    dec b.device.views
    inc e.closings
    b.closed = e.closings
    if b.device.views == 0:
      while overLimit(e) and reclaim(e): discard
  else: dec b.host.views

proc newTable*[T](numbers: openArray[T]): Buffer =
  ## A buffer with these plain values
  result = newBuffer(numbers.len*sizeof(T))
  let data = cast[ptr UncheckedArray[T]](open(result, false, Overwriting))
  for i in 0..<numbers.len: data[i] = numbers[i]
  close(result, false, Overwriting)

# Temporary memory

proc `=destroy`(s: Scratch) =
  if s.onDevice: freeDevice(s.data, s.bytes)
  else: freeAligned(s.data)

proc `=wasMoved`(s: var Scratch) = s.data = nil
proc `=copy`(dst: var Scratch; src: Scratch) {.error.}
proc `=dup`(s: Scratch): Scratch {.error.}

proc newScratch*(bytes: int; onDevice: bool): Scratch =
  ## No bytes have the address nil.
  result = Scratch(data: nil, bytes: bytes, onDevice: onDevice)
  if bytes > 0:
    if onDevice: result.data = allocateDevice(bytes)
    elif allocateAligned(addr result.data, 64, csize_t(bytes)) != 0:
      fail("halo buffer allocation failed")

func at*(s: Scratch; offset: int): Address =
  cast[Address](cast[uint](s.data) + uint(offset))
