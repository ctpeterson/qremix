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

import qremix/backend/memory
import qremix/backend/target

import std/syncio

type
  Facts = object
    worldRank, worldSize, nodeRank, nodeSize: int
    threads, device, deviceRanks, localTransport: int
    deviceName: string
    gpuAwareMpi, checksCollectives: bool

  Remix* = ref object
    ready: bool
    facts: Facts

# Nimony lets procedures use a global only if it cannot be assigned.
let remix* = Remix()

proc openRuntime() {.importc: "qcomm_init".}
proc closeRuntime() {.importc: "qcomm_finalize".}
proc commsInfo(item: int): int {.importc: "qcomm_info".}
proc hostThreads(): int {.importc: "remix_thread_count".}
proc deviceIndex(): int {.importc: "remix_accelerator_index".}
proc deviceLabel(): cstring {.importc: "remix_accelerator_name".}

proc init*(r: Remix) =
  ## Start MPI, unless the application has, and open this rank's device.
  openRuntime()
  r.facts = Facts(
    worldRank: commsInfo(0),
    worldSize: commsInfo(1),
    nodeRank: commsInfo(2),
    nodeSize: commsInfo(3),
    deviceRanks: commsInfo(4),
    gpuAwareMpi: commsInfo(5) != 0,
    localTransport: commsInfo(6),
    checksCollectives: commsInfo(7) != 0,
    threads: hostThreads(),
    device: deviceIndex(),
    deviceName: fromCString(deviceLabel())
  )
  r.ready = true

proc finalize*(r: Remix) =
  ## End communication. MPI ends with it unless the application started MPI.
  ## What remix knows about the process can still be read.
  closeRuntime()

proc known(r: Remix): Facts =
  if not r.ready: panic("remix is used before remix.init()\n")
  r.facts

proc worldRank*(r: Remix): int =
  ## This process among all ranks.
  r.known.worldRank

proc worldSize*(r: Remix): int = r.known.worldSize

proc nodeRank*(r: Remix): int =
  ## This process among the ranks on its node.
  r.known.nodeRank

proc nodeSize*(r: Remix): int = r.known.nodeSize

proc threads*(r: Remix): int =
  ## OpenMP threads that run this rank's host kernels.
  r.known.threads

proc backend*(r: Remix): string =
  ## Where Accelerator code runs: cpu, hip, cuda or sycl.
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
  case r.known.localTransport
  of 0: "mpi"
  of 1: "shared"
  else: "auto"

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
