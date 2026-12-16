#[
file: src/qremix/backend/device.nim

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

## The driver of the accelerator. Those for HIP and CUDA have the same
## procedures under different prefixes. A build for the CPU has no driver.
##
## Device memory that ranks of a node see through IPC follows Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/target
import qremix/comms/job

import std/envvars
import std/tables

const onGpu* = remixBackend != "cpu"
  ## Whether the program is built for an accelerator

const
  OutOfMemory = cint(2)
  EventNotReady = cint(600) # cudaErrorNotReady / hipErrorNotReady
  AnyDirection = cint(4)
  NonBlocking = cuint(1)
  NoTiming = cuint(2)
  EnablePeers = cuint(1)
  GroupSize* = 256 ## Threads that run together

type
  Address* = unchecked pointer
    ## Where something is in memory, or nil

  Stream* = object
    ## A queue of work on the device
    handle: Address

  Event* = object
    ## A place in a stream, to wait for
    handle: Address

  MemoryName* {.bycopy.} = object
    ## Device memory's name in other processes. The driver takes it by value.
    data: array[8, uint64]

type
  Device = ref object
    open: bool
    index: int
    name, bus: string
    main, side: Stream
    ready: Event
    idle: seq[Event]
    answer: Address
    answerBytes: int
    program: Address
    kernels: Table[uint, Address] ## By the addresses of their names

let thisDevice = Device(index: -1, kernels: initTable[uint, Address]())

# The link driver embeds the program's kernels under this name.
when onGpu:
  let kernelImage {.importc: "remix_kernels".}: uint8

proc exitProcess(code: cint) {.importc: "_exit", noreturn.}

proc fail*(problem: string) {.noreturn.} =
  ## Report a problem with memory or with a kernel, and end the program.
  writeErr "remix execution: " & problem & "\n"
  exitProcess(20)

proc missing() {.noreturn.} = fail("a CPU executable has no device")

# Declared ahead: what foreign declares calls it, and it calls GetErrorString.
proc check(status: cint)

template foreign(
  prefix: static[string],
  header: static[string];
  body: untyped
) {.plugin: "../compiler/foreign".}

template declareDriver(runtime, modules, launcher: untyped) {.untyped.} =
  foreign runtime, "":
    proc GetErrorString(status: cint): cstring = discard
    proc GetDeviceCount(n: ptr cint) = discard
    proc SetDevice(index: cint) = discard
    proc DeviceGetPCIBusId(text: Address; length, index: cint) = discard
    proc MemGetInfo(available, total: ptr int) = discard
    proc Malloc(p: ptr Address; bytes: int) = discard
    proc Free(p: Address) = discard
    proc HostAlloc(p: ptr Address; bytes: int; flags: cuint) = discard
    proc FreeHost(p: Address) = discard
    proc MemcpyAsync(to, source: Address; bytes: int; kind: cint; s: Address) =
      discard
    proc MemsetAsync(p: Address; value: cint; bytes: int; s: Address) = discard
    proc StreamCreateWithFlags(s: ptr Address; flags: cuint) = discard
    proc StreamSynchronize(s: Address) = discard
    proc StreamWaitEvent(s, e: Address; flags: cuint) = discard
    proc EventCreateWithFlags(e: ptr Address; flags: cuint) = discard
    proc EventRecord(e, s: Address) = discard
    proc EventQuery(e: Address): cint = discard
    proc EventSynchronize(e: Address) = discard
    proc EventDestroy(e: Address) = discard
    proc IpcGetMemHandle(name: ptr MemoryName; p: Address) = discard
    proc IpcOpenMemHandle(p: ptr Address; name: MemoryName; flags: cuint) =
      discard
    proc IpcCloseMemHandle(p: Address) = discard
  foreign modules, "":
    proc DeviceGetName(text: Address; length, index: cint) = discard
    proc ModuleLoadData(m: ptr Address; image: Address) = discard
    proc ModuleGetFunction(f: ptr Address; m: Address; name: cstring) = discard
  foreign launcher, "":
    proc LaunchKernel(
      f: Address;
      groups: cuint,
      groupsY: cuint,
      groupsZ: cuint,
      size: cuint,
      sizeY: cuint,
      sizeZ: cuint,
      shared: cuint;
      s: Address;
      arguments: ptr Address;
      extra: Address
    ) = discard

when remixBackend == "hip": declareDriver("hip", "hip", "hipModule")
elif remixBackend == "cuda": declareDriver("cuda", "cu", "cu")
else: declareDriver("", "", "")

proc check(status: cint) =
  if status != 0: fail(fromCString(GetErrorString(status)))

# Opening

proc newStream(): Stream =
  result = Stream()
  StreamCreateWithFlags(addr result.handle, NonBlocking)

proc newEvent(d: Device): Event =
  if d.idle.len > 0: return d.idle.pop()
  result = Event()
  EventCreateWithFlags(addr result.handle, NoTiming)

proc chosenIndex(count: int): int =
  if count < 1: fail("no accelerator devices are visible")
  if not existsEnv("REMIX_DEVICE"): return activeJob().nodeRank mod count
  let text = getEnv("REMIX_DEVICE")
  result = if text.len > 0: 0 else: count
  for c in text:
    if c in {'0'..'9'} and result < count:
      result = 10*result + ord(c) - ord('0')
    else: result = count
  if result >= count: fail("invalid REMIX_DEVICE")

proc open(d: Device) =
  var
    count = cint(0)
    text = default(array[256, char])
  let size = cint(sizeof(text))
  d.open = true
  GetDeviceCount(addr count)
  d.index = chosenIndex(int(count))
  SetDevice(cint(d.index))
  DeviceGetName(addr text, size, cint(d.index))
  d.name = fromCString(cast[cstring](addr text))
  DeviceGetPCIBusId(addr text, size, cint(d.index))
  d.bus = fromCString(cast[cstring](addr text))
  d.main = newStream()
  d.side = newStream()
  d.ready = newEvent(d)

proc opened(): Device =
  result = thisDevice
  if onGpu and not result.open: open(result)

proc deviceIndex*(): int =
  ## This rank's device among those that it can see, or -1 without any
  opened().index

proc deviceName*(): string = opened().name

proc deviceBus*(): string =
  ## Ranks of a node with the same text share a device. The index does not
  ## tell, as a launcher can show each rank a different device.
  opened().bus

# Memory

proc driverMemory*(): int =
  ## The size of the device
  var available = 0
  result = 0
  discard opened()
  MemGetInfo(addr available, addr result)

proc driverAllocate*(bytes: int): Address =
  ## Memory on the device, or nil when none is left
  result = nil
  discard opened()
  let status = MallocStatus(addr result, bytes)
  if status == OutOfMemory: return nil
  check status

proc driverFree*(p: Address) =
  ## Free memory once no kernel uses it.
  StreamSynchronize(opened().main.handle)
  Free(p)

proc answerSpace*(bytes: int): Address =
  ## Memory of the host that kernels can write to, for what they find out. It
  ## is good until the next call, and saves a copy.
  let d = opened()
  if d.answerBytes < bytes:
    if d.answer != nil: FreeHost(d.answer)
    d.answer = nil
    d.answerBytes = max(bytes, 1 shl 16)
    HostAlloc(addr d.answer, d.answerBytes, 0)
  d.answer

proc startCopy*(to, source: Address; bytes: int; stream: Stream) =
  ## Copy to, from or within the device once the stream gets to it.
  MemcpyAsync(to, source, bytes, AnyDirection, stream.handle)

proc startCopy*(to, source: Address; bytes: int) =
  ## Copy to, from or within the device, in the main stream.
  startCopy(to, source, bytes, opened().main)

proc startFill*(p: Address; value, bytes: int) =
  ## Set each of the bytes at p to the value, in the main stream.
  MemsetAsync(p, cint(value), bytes, opened().main.handle)

proc exportMemory*(p: Address; name: var MemoryName): bool =
  ## Whether other processes can open this allocation
  IpcGetMemHandleStatus(addr name, p) == 0

proc importMemory*(name: MemoryName): Address =
  ## Another process's memory, or nil when this device cannot reach it
  result = nil
  if IpcOpenMemHandleStatus(addr result, name, EnablePeers) != 0: result = nil

proc releaseMemory*(p: Address) =
  ## Close memory that importMemory opened.
  IpcCloseMemHandle(p)

# Streams

proc mainStream*(): Stream = opened().main

func driverHandle*(s: Stream): Address =
  ## The driver's handle of the stream, for a library that takes one, such as
  ## the BLAS of the GPU's vendor
  s.handle

proc sideStream*(): Stream =
  ## A stream for work that overlaps the main one. It starts after what is in
  ## the main stream now.
  let d = opened()
  EventRecord(d.ready.handle, d.main.handle)
  StreamWaitEvent(d.side.handle, d.ready.handle, 0)
  d.side

proc finish*(s: Stream) =
  ## Wait until all work in the stream is done.
  StreamSynchronize(s.handle)

proc record*(e: var Event; stream: Stream) =
  ## Let the event stand for all work in the stream so far.
  let d = opened()
  if e.handle == nil: e = newEvent(d)
  EventRecord(e.handle, stream.handle)

proc record*(e: var Event) =
  ## The same in the main stream.
  record(e, mainStream())

proc finished*(e: Event): bool =
  ## Whether the work that the event stands for is done. It does not wait.
  let status = EventQuery(e.handle)
  if status == EventNotReady: return false
  check(status)
  true

proc wait*(e: Event) =
  ## Wait until the work that the event stands for is done.
  EventSynchronize(e.handle)

proc release*(e: Event) =
  ## Keep the event for another use.
  if e.handle != nil: opened().idle.add e

# Kernels

proc kernel(d: Device; name: cstring): Address =
  let key = cast[uint](name)
  result = d.kernels.getOrDefault(key, nil)
  if result == nil:
    when onGpu:
      if d.program == nil: ModuleLoadData(addr d.program, addr kernelImage)
    var entry = "K_" & fromCString(name)
    ModuleGetFunction(addr result, d.program, entry.toCString)
    d.kernels[key] = result

proc launchKernel*(s: Stream; name: cstring; env: Address; count: int) =
  ## Start a kernel for every index below the count. It gets a copy of its
  ## captures.
  var
    n = count
    arguments = [env, cast[Address](addr n)]
  LaunchKernel(
    kernel(opened(), name),
    cuint((n + GroupSize - 1) div GroupSize), 1, 1, cuint(GroupSize), 1, 1, 0,
    s.handle, addr arguments[0], nil
  )

proc launchReduction*(
  s: Stream;
  name: cstring;
  env: Address;
  count: int,
  groups: int;
  sums: Address,
  start: Address
) =
  ## Start a kernel that returns something for every index below the count. Each
  ## group of threads combines what its part of them return, beginning with the
  ## value at `start`, and leaves its result among `sums`.
  var
    n = count
    parts = groups
    results = sums
    arguments = [
      env, cast[Address](addr n), cast[Address](addr parts),
      cast[Address](addr results), start
    ]
  LaunchKernel(
    kernel(opened(), name), cuint(groups), 1, 1, cuint(GroupSize), 1, 1, 0,
    s.handle, addr arguments[0], nil
  )
