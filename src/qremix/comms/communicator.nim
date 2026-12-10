#[
file: src/qremix/comms/communicator.nim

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

## The job communicator carries reductions and traffic between nodes. Its
## shared-memory subcommunicator contains only ranks on this physical node.
## Initialize and finalize QrEmiX on the MPI main thread. Every rank must enter
## collectives in the same order and use matching buffer sizes and types.
##
## Sending traffic within a node through shared memory follows Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/target

type Transport* = enum
  ## Routes counted by the halo exchange, in received bytes.
  SharedMemory, DevicePeer, GlobalMpi

proc remixInit*() {.importc: "qcomm_init".}

proc remixFinalize*() {.importc: "qcomm_finalize".}

proc barrier*() {.importc: "qcomm_barrier".}

proc inquiry(item: int): int {.importc: "qcomm_info".}

proc worldRank*(): int = inquiry(0)

proc worldSize*(): int = inquiry(1)

proc nodeRank*(): int = inquiry(2)

proc nodeSize*(): int = inquiry(3)

## Return the peer's node-communicator rank, or -1 for an off-node peer.
proc nodeRankOf*(worldRank: int): int {.importc: "qcomm_node_of".}

proc receivedBytes(kind: int): int {.importc: "qcomm_bytes".}

proc transportBytes*(route: Transport): int = receivedBytes(ord(route))

proc reduceSum(p: pointer; n, kind: int) {.importc: "qcomm_sum".}

template reductionType(T: typedesc): untyped {.untyped.} =
  when T is float64: 0
  elif T is float32: 1
  elif T is int64 or (T is int and sizeof(int) == 8): 2
  elif T is int32 or (T is int and sizeof(int) == 4): 3
  elif T is uint64 or (T is uint and sizeof(uint) == 8): 4
  elif T is uint32 or (T is uint and sizeof(uint) == 4): 5
  else:
    {.error: "collectives support 32/64-bit integers and reals".}
    -1

proc globalSum*[T](value: T): T {.untyped.} =
  ## Return the element sum across all ranks.
  result = value
  reduceSum(addr result, 1, reductionType(T))

proc globalSumInPlace*[T](values: var openArray[T]) {.untyped.} =
  ## Sum corresponding entries across ranks and replace each local entry.
  let p: pointer =
    if values.len > 0: cast[pointer](addr values[0])
    else: cast[pointer](0)

  reduceSum(p, values.len, reductionType(T))

proc broadcast*(value: var uint64; root: int = 0) {.importc: "qcomm_bcast_u64".}

proc globalSumBuffer*[T](p: pointer; n: int; t: typedesc[T]) {.untyped.} =
  ## Sum n contiguous entries of type T in the supplied host buffer.
  reduceSum(p, n, reductionType(T))

proc reduce(p: pointer; count, kind, op: int) {.importc: "qcomm_reduction".}

proc globalMin*[T: SomeNumber](value: T): T {.untyped.} =
  result = value
  reduce(addr result, 1, reductionType(T), 1)

proc globalMax*[T: SomeNumber](value: T): T {.untyped.} =
  result = value
  reduce(addr result, 1, reductionType(T), 2)

proc globalXor*[T: SomeInteger](value: T): T {.untyped.} =
  result = value
  reduce(addr result, 1, reductionType(T), 3)

proc broadcastBytes(
  p: pointer;
  bytes, root: int
) {.importc: "qcomm_bcast_bytes".}

proc broadcastNumber(
  p: pointer;
  kind, root: int
) {.importc: "qcomm_bcast_number".}

proc broadcast*[T: SomeNumber](value: var T; root: int = 0) {.untyped.} =
  broadcastNumber(addr value, reductionType(T), root)

proc broadcast*(value: var string; root: int = 0) =
  ## Resize each receiver to the root's length, preserving embedded nulls.
  var count = uint64(value.len)
  broadcast(count, root)
  if count > uint64(high(int)): panic("broadcast string too large")
  if worldRank() != root: value = newString(int(count))
  if count > 0:
    broadcastBytes(cast[pointer](value.toCString), int(count), root)
