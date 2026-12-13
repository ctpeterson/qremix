#[
file: tests/backend/tsession.nim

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

## Start QrEmiX through the remix object, and compare what the object says with
## the communicator, the build and the environment. Actions given to
## atFinalize run in finalize, the last first.

import qremix

import std/envvars

type Order = ref object
  ran: seq[int] ## The actions of atFinalize that ran, in order

let order = Order(ran: @[])

proc first() = order.ran.add 1

proc second() = order.ran.add 2

proc check() =
  # Local variables can have the names of facts.
  let
    rank = worldRank()
    threads = remix.threads
    onHost = remix.backend == "cpu"
  var transport = getEnv("REMIX_LOCAL_TRANSPORT")

  require(
    remix.worldRank == rank and remix.worldSize == worldSize(), "world ranks"
  )
  require(
    remix.nodeRank == nodeRank() and remix.nodeSize == nodeSize(), "node ranks"
  )
  require(threads > 0 and remix.threads == threads, "host threads")

  require((remix.device < 0) == onHost, "device index")
  require((remix.deviceName.len == 0) == onHost, "device name")
  require(
    remix.deviceRanks >= 1 and remix.deviceRanks <= remix.nodeSize,
    "ranks sharing a device"
  )
  require(
    remix.deviceMemory.limit == deviceMemory().limit and
      (remix.deviceMemory.limit == 0 or not onHost),
    "device memory"
  )
  require(not (onHost and remix.gpuAwareMpi), "device MPI buffers on the host")

  if transport.len == 0: transport = "auto"
  require(remix.localTransport == transport, "local transport")
  require(
    remix.checksCollectives == (getEnv("REMIX_CHECK_COLLECTIVES") == "1"),
    "collective checks"
  )
  require(remix.transportBytes(GlobalMpi) == 0, "traffic before any exchange")

remix.init()
remix.init() # has no further effect
check()

let ranks = remix.worldSize

remix.atFinalize(first)
remix.atFinalize(second)
require(order.ran.len == 0, "actions before finalize")
remix.finalize()
require(remix.worldSize == ranks, "facts after the end")
require(
  order.ran.len == 2 and order.ran[0] == 2 and order.ran[1] == 1,
  "finalize runs its actions, the last first"
)
