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
## Every rank must enter collectives in the same order, on the MPI main thread,
## and use matching buffer sizes and types.
##
## Sending traffic within a node through shared memory follows Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/session
import qremix/backend/target
import qremix/comms/job
import qremix/comms/mpi
from qremix/field/analysisfunctors import recordReduction

export session, Transport

proc barrier*() =
  ## Wait until every rank of the job has called barrier.
  let j = activeJob()
  agree(j, Synchronizing)
  barrier(j.everyone)

proc worldRank*(): int = activeJob().rank

proc worldSize*(): int = activeJob().size

proc nodeRank*(): int = activeJob().nodeRank

proc nodeSize*(): int = activeJob().nodeSize

proc nodeRankOf*(worldRank: int): int =
  ## Return the peer's node-communicator rank, or -1 for an off-node peer.
  let j = activeJob()
  if worldRank < 0 or worldRank >= j.size: endJob("invalid peer rank")
  j.onNode[worldRank]

proc transportBytes*(route: Transport): int =
  ## The bytes that this rank's halo exchanges have received by `route`.
  activeJob().received[route]

proc transportBytes*(r: Remix; route: Transport): int = transportBytes(route)

# Reductions

proc combine[T](data: ptr T; n: int; how: Reduction) {.untyped.} =
  let j = activeJob()
  agree(j, Reducing, agreed(n), agreed(sizeof(T)), agreed(ord(how)))
  reduce(j.everyone, data, n, how)
  recordReduction(n*sizeof(T))

proc globalSum*[T](value: T): T {.untyped.} =
  ## Return the element sum across all ranks.
  result = value
  combine(addr result, 1, Sum)

proc globalSumInPlace*[T](values: var openArray[T]) {.untyped.} =
  ## Sum corresponding entries across ranks and replace each local entry.
  if values.len > 0: combine(addr values[0], values.len, Sum)

proc globalSumBuffer*[T](p: pointer; n: int; t: typedesc[T]) {.untyped.} =
  ## Sum n contiguous entries of type T in the supplied host buffer.
  combine(cast[ptr T](p), n, Sum)

proc globalReduce*[T](data: ptr T; n: int; how: Reduction) {.untyped.} =
  ## Combine n numbers with those of the other ranks, and replace them.
  combine(data, n, how)

proc globalMin*[T: SomeNumber](value: T): T {.untyped.} =
  ## Return the least value across all ranks.
  result = value
  combine(addr result, 1, Least)

proc globalMax*[T: SomeNumber](value: T): T {.untyped.} =
  ## Return the greatest value across all ranks.
  result = value
  combine(addr result, 1, Greatest)

proc globalXor*[T: SomeInteger](value: T): T {.untyped.} =
  ## Return the bitwise exclusive or of the values of all ranks.
  result = value
  combine(addr result, 1, Xor)

# Broadcasts

proc broadcastBytes(p: pointer; bytes, root: int) =
  let j = activeJob()
  agree(j, Broadcasting, agreed(root), agreed(bytes))
  if root < 0 or root >= j.size: endJob("invalid broadcast root")
  broadcast(j.everyone, p, bytes, root)

proc broadcast*[T: SomeNumber](value: var T; root: int = 0) {.untyped.} =
  ## Give every rank the root's value.
  broadcastBytes(addr value, sizeof(T), root)

proc broadcast*(value: var string; root: int = 0) =
  ## Resize each receiver to the root's length, preserving embedded nulls.
  var count = value.len
  broadcast(count, root)
  if worldRank() != root: value = newString(count)
  if count > 0:
    broadcastBytes(beginStore(value, count), count, root)
    endStore(value)
