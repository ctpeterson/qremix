#[
file: tests/nimony/tcommunicator.nim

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

## Enter a QrEmiX session from an already-initialized MPI application. The
## application owns MPI_Finalize and remains free to use MPI after QrEmiX exits.

import qremix/comms/comms
import qremix/comms/halo
import qremix/comms/node
import qremix/backend/execution

import std/cmdline
import std/syncio

let funneled {.importc: "MPI_THREAD_FUNNELED", header: "<mpi.h>".}: cint

proc initThread(
  argc: pointer,
  argv: pointer;
  wanted: cint;
  provided: ptr cint
): cint {.importc: "MPI_Init_thread", header: "<mpi.h>".}

proc finalized(
  flag: ptr cint
): cint {.importc: "MPI_Finalized", header: "<mpi.h>".}

proc finish(): cint {.importc: "MPI_Finalize", header: "<mpi.h>".}

var provided: cint

require(
  initThread(
    cast[pointer](0), cast[pointer](0), funneled, addr provided
  ) == 0 and provided >= funneled,
  "MPI initialization"
)
commsInit()
require(
  nRanks() == worldSize() and myRank() == worldRank() and
    getRanksPerNode() == nodeSize(),
  "communicator entry points"
)
let
  l = newLattice([8*worldSize()])
  plan = newNeighbourPlan(l, [[1]])
  token = plan.point(0)
  rank = worldRank()

if paramCount() > 0 and paramStr(1) == "external-finalize":
  require(finish() == 0, "external MPI finalization")
  discard worldSize() # must report loss of its communicator
elif paramCount() > 0 and paramStr(1) == "mismatch":
  if rank == 0: discard globalSum(1)
  else: barrier()
else:
  commsFinalize()
  remixFinalize()
  if paramCount() > 0 and paramStr(1) == "closed": discard globalSum(1)
  var flag = 1'i32

  require(
    finalized(addr flag) == 0 and flag == 0,
    "QrEmiX finalized application-owned MPI"
  )
  require(finish() == 0, "application MPI finalization")
  require(token.destinationParity == UnsetParity, "plan metadata after close")
  if rank == 0: echo "checked externally owned MPI session"
