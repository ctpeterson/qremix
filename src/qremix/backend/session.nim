#[
file: src/qremix/backend/session.nim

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

## The remix object starts and stops QrEmiX, and describes what this process
## runs on. A program begins with remix.init() and ends with remix.finalize(),
## both on the MPI main thread.

import qremix/backend/device
import qremix/backend/memory
import qremix/backend/target
import qremix/backend/threads
import qremix/comms/job

import std/syncio

export DeviceMemory

type
  Facts = object
    worldRank, worldSize, nodeRank, nodeSize: int
    threads, device, deviceRanks: int
    deviceName, localTransport: string
    gpuAwareMpi, checksCollectives: bool

  Remix* = ref object
    ## What QrEmiX knows about this process. Its one instance is `remix`.
    ready: bool
    facts: Facts
    finalizers: seq[proc ()] ## What finalize runs, the last first

# Nimony lets procedures use a global only if it cannot be assigned.
let remix* = Remix()

proc sharedBy(j: Job): int =
  ## Ranks with this one's device. They divide its memory.
  if not onGpu: return 1
  let bus = deviceBus()
  var mine = default(array[32, char])
  for i in 0..<min(bus.len, mine.len): mine[i] = bus[i]
  result = 0
  for theirs in gathered(j.node, mine):
    if theirs == mine: inc result

proc init*(r: Remix) =
  ## Start MPI, unless the application has, and open this rank's device.
  let j = activeJob()
  j.deviceRanks = sharedBy(j)
  r.facts = Facts(
    worldRank: j.rank,
    worldSize: j.size,
    nodeRank: j.nodeRank,
    nodeSize: j.nodeSize,
    deviceRanks: j.deviceRanks,
    gpuAwareMpi: j.gpuAware,
    localTransport:
      if j.peering: "auto" elif j.sharing: "shared" else: "mpi",
    checksCollectives: j.checking,
    threads: hostThreads(),
    device: deviceIndex(),
    deviceName: deviceName()
  )
  r.ready = true

proc wait*(r: Remix) =
  ## Wait until the device has run all kernels so far. Contexts do not wait
  ## for theirs when they end. Whatever gets data from a device does, so that
  ## a program needs this only to measure the time that kernels take.
  when onGpu: finish(mainStream())

proc atFinalize*(r: Remix; action: proc ()) =
  ## Run the action in finalize, once the device has done its work and before
  ## communication ends, as a library releases what it holds on the device.
  ## Actions run in the reverse order of these calls, and once.
  r.finalizers.add action

proc finalize*(r: Remix) =
  ## Run the actions of atFinalize and end communication. MPI ends with it
  ## unless the application started MPI. What remix knows about the process
  ## can still be read.
  wait(r)
  while r.finalizers.len > 0:
    let action = r.finalizers.pop()
    action()
  finishJob()

proc known(r: Remix): Facts =
  if not r.ready: panic("remix is used before remix.init()\n")
  r.facts

proc worldRank*(r: Remix): int =
  ## This process among all ranks.
  r.known.worldRank

proc worldSize*(r: Remix): int =
  ## The number of ranks
  r.known.worldSize

proc nodeRank*(r: Remix): int =
  ## This process among the ranks on its node.
  r.known.nodeRank

proc nodeSize*(r: Remix): int =
  ## The number of ranks on this process's node
  r.known.nodeSize

proc threads*(r: Remix): int =
  ## Threads that run this rank's host kernels.
  r.known.threads

proc backend*(r: Remix): string =
  ## Where Accelerator code runs: cpu, hip or cuda.
  remixBackend

proc arch*(r: Remix): string =
  ## The GPU architecture selected for the build, if any.
  remixArch

proc device*(r: Remix): int =
  ## The index of this rank's device among those it can see, or -1 for the CPU.
  r.known.device

proc deviceName*(r: Remix): string =
  ## The name its driver gives the device. It is empty for the CPU.
  r.known.deviceName

proc deviceRanks*(r: Remix): int =
  ## Ranks known to share this rank's device, including itself.
  r.known.deviceRanks

proc deviceMemory*(r: Remix): DeviceMemory =
  ## What this rank has on its device now.
  deviceMemory()

proc localTransport*(r: Remix): string =
  ## The REMIX_LOCAL_TRANSPORT in effect: auto, shared or mpi.
  r.known.localTransport

proc gpuAwareMpi*(r: Remix): bool =
  ## Whether every rank hands device buffers to MPI directly.
  r.known.gpuAwareMpi

proc checksCollectives*(r: Remix): bool =
  ## Whether REMIX_CHECK_COLLECTIVES is on.
  r.known.checksCollectives

template print*() {.varargs.} =
  ## Echo on the master rank. Every rank evaluates the arguments, so they can
  ## include collectives.
  let master = remix.worldRank == 0
  for argument in unpack():
    let value = argument
    if master: write stdout, value
  if master: write stdout, '\n'
