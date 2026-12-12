#[
file: src/qremix/comms/job.nim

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

## The ranks of a job and the options that they have in common. The job's
## communicator carries reductions and traffic between nodes. The node's holds
## the ranks that can share memory, which need not be numbered together.
##
## Sending traffic within a node through shared memory follows Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/target
import qremix/backend/threads
import qremix/comms/mpi

import std/envvars

export mpi

type
  Transport* = enum
    ## Routes counted by the halo exchange, in received bytes.
    SharedMemory, DevicePeer, GlobalMpi

  Operation* = enum
    ## What ranks enter together.
    Synchronizing, Reducing, Broadcasting, DeclaringPlan, MakingRoute,
    MakingGather, MakingScatter, MakingStencil, Shifting, Exchanging,
    OpeningFile, MovingBytes, MovingSites, ClosingFile, Finishing,
    StartingExchange, ClosingExchange

type
  SharedWindow = object
    handle: Window
    base: nil pointer
    bytes: int

  Job* = ref object
    ## The ranks of the job, their communicators and their shared options
    everyone*, node*: Comm
    rank*, size*, nodeRank*, nodeSize*: int
    members*: seq[int] ## The ranks on this node
    onNode*: seq[int]  ## The node rank of every rank, or -1 on other nodes
    sharing*, peering*: bool ## Use shared memory and device peers in a node.
    gpuAware*, checking*: bool
    deviceRanks*: int ## Ranks that share this one's device
    received*: array[Transport, int]
    windows: seq[SharedWindow] ## One per simultaneously used packet slot
    plans: int
    open, closed, ownsMpi: bool

let thisJob = Job(deviceRanks: 1, size: 1, nodeSize: 1, windows: @[])

# MPI_THREAD_FUNNELED allows calls from the thread that started MPI alone.
var mainThread {.threadvar.}: bool

proc atExit(
  action: proc() {.cdecl.}
): cint {.importc: "atexit", header: "<stdlib.h>".}

proc symbol(
  library: nil pointer;
  name: cstring
): nil pointer {.importc: "dlsym".}

proc agree*(j: Job; operation: Operation; a, b, c: uint64 = 0; always = false) =
  ## Check that all ranks enter the same operation with the same arguments.
  ## REMIX_CHECK_COLLECTIVES checks those that need not always be.
  if j.size == 1 or not (always or j.checking): return
  let mine = [uint64(ord(operation)), a, b, c]
  var first = mine
  broadcast(j.everyone, first, 0)
  if first != mine: endJob("collective order or arguments differ across ranks")

func agreed*(x: int): uint64 = cast[uint64](x)

proc finishJob*() =
  ## Collectively free the job's shared memory and communicators, and finalize
  ## MPI if the job started it. Nothing happens if the job is not open.
  let j = thisJob
  if not j.open: return
  if not ended():
    agree(j, Finishing)
    for i in 0..<j.windows.len:
      if j.windows[i].bytes >= 0: free(j.windows[i].handle)
    free(j.node)
    free(j.everyone)
    if j.ownsMpi: finish()
  j.open = false
  j.closed = true

proc finishAtExit() {.cdecl.} = finishJob()

func parseCount(text: string): int =
  ## A positive number, or zero for other text
  result = 0
  for c in text:
    if c notin {'0'..'9'} or result > high(int32): return 0
    result = 10*result + ord(c) - ord('0')

proc checkSize(size: int) =
  var expected = getEnv("REMIX_EXPECT_RANKS")
  # Hydra also gives directly launched processes a PMI connection and job
  # size. A process that could not join that job can come up as a singleton.
  if not existsEnv("REMIX_EXPECT_RANKS"):
    if size > 1 or not existsEnv("PMI_FD") or not existsEnv("PMI_RANK") or
        not existsEnv("PMI_SIZE"): return
    expected = getEnv("PMI_SIZE")

  let ranks = parseCount(expected)
  if ranks < 1: endJob("expected MPI rank count must be a positive integer")
  if size != ranks:
    endJob(
      "requested " & $ranks & " MPI ranks, MPI_COMM_WORLD has " & $size &
      ". Check that the launcher supports the linked MPI library."
    )

proc gpuAware(): bool =
  ## Whether device buffers can be handed to MPI
  let option = getEnv("REMIX_GPU_AWARE_MPI", "auto")
  var
    supported = -1
    name =
      if remixBackend == "cuda": "MPIX_Query_cuda_support"
      else: "MPIX_Query_rocm_support"
  if option == "0" or remixBackend == "cpu": return false
  if option != "1" and option != "auto":
    endJob("REMIX_GPU_AWARE_MPI requires auto, 0 or 1")

  # Some MPI libraries have no capability query. An explicit choice is needed
  # before passing a device allocation to one of them.
  let query = symbol(nil, name.toCString)
  if query != nil: supported = int(cast[proc(): cint {.cdecl.}](query)())
  if option == "1" and supported == 0:
    endJob("MPI reports that this accelerator transport is unsupported")
  supported > 0 or option == "1"

proc open(j: Job) =
  if ended(): endJob("MPI already finalized")
  j.ownsMpi = start()
  j.open = true
  mainThread = true

  # The communicators of the job and of this node
  j.everyone = duplicate(world)
  j.rank = rank(j.everyone)
  j.size = size(j.everyone)
  checkSize(j.size)
  j.node = node(j.everyone)
  j.nodeRank = rank(j.node)
  j.nodeSize = size(j.node)
  j.members = gathered(j.node, j.rank)
  j.onNode = newSeq[int](j.size)
  for i in 0..<j.size: j.onNode[i] = -1
  for i in 0..<j.nodeSize: j.onNode[j.members[i]] = i
  shareProcessors(j.nodeSize)

  # Options, which every rank must share
  let transport = getEnv("REMIX_LOCAL_TRANSPORT", "auto")
  if transport notin ["auto", "shared", "mpi"]:
    endJob("REMIX_LOCAL_TRANSPORT requires auto, shared or mpi")
  j.sharing = transport != "mpi"
  j.peering = transport == "auto"
  j.checking = getEnv("REMIX_CHECK_COLLECTIVES") == "1"
  j.gpuAware = reduced(j.everyone, ord(gpuAware()), Least) == 1

  let options = ord(j.sharing) + 2*ord(j.peering) + 4*ord(j.checking)
  if reduced(j.everyone, options, Least) !=
      reduced(j.everyone, options, Greatest):
    endJob("transport options differ across ranks")
  discard atExit(finishAtExit)

proc activeJob*(): Job =
  ## The job, which starts on first use.
  result = thisJob
  if result.closed: endJob("communicator used after finalization")
  if not result.open: open(result)
  elif not mainThread: endJob("MPI operation outside its initializing thread")
  elif ended(): endJob("communicator used after external MPI finalization")

proc ownMemory*(j: Job; slot = 0): pointer =
  ## What this rank shares with the others of its node
  cast[pointer](j.windows[slot].base)

proc sharedMemory*(j: Job; length: int; slot = 0): pointer =
  ## Collectively ask for memory that the other ranks of this node can read.
  ## All ask for as much. It can be the same as before.
  while j.windows.len <= slot: j.windows.add SharedWindow(bytes: -1)
  if j.windows[slot].bytes < length:
    if j.windows[slot].bytes >= 0: free(j.windows[slot].handle)
    j.windows[slot].handle = newWindow(j.node, length, j.windows[slot].base)
    j.windows[slot].bytes = length
  ownMemory(j, slot)

proc theirMemory*(j: Job; nodeRank, first, length: int; slot = 0): pointer =
  ## A part of what another rank of this node shares
  var size = 0
  result = part(j.windows[slot].handle, nodeRank, size)
  if first > size - length: endJob("invalid shared window extent")
  result = cast[pointer](cast[uint](result) + uint(first))

proc syncMemory*(j: Job; slot = 0) =
  ## Make what was written to shared memory visible.
  sync(j.windows[slot].handle)

proc newPlan*(j: Job): int =
  ## A number by which ranks can tell that they use the same plan.
  inc j.plans
  j.plans
