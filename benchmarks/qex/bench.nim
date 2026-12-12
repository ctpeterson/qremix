#[
file: benchmarks/qex/bench.nim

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

## Time pieces of code, and print what they computed to compare it with the
## other libraries. The programs use QEX (https://github.com/jcosborn/qex).

import qex
import physics/qcdTypes
import comms/comms
import base/profile

import std/os
import std/strutils

const
  Warmup = 0.3 ## Seconds. Processors and memories speed up when they work.
  Batch = 0.06
  Batches = 7

type Timer* = object
  ## What bench keeps between calls. Warmup seconds of calls come first, then
  ## Batches batches of reps calls each, or three for code that takes more
  ## than half a second.
  name: string
  reps*: int ## Calls in a batch: about Batch seconds of them, at least one
  calls, batch: int
  begun, start: float

proc newTimer*(name: string): Timer =
  Timer(name: name, reps: 1, calls: 0, batch: -1)

proc more*(t: var Timer): bool =
  ## Whether to call the code another t.reps times.
  let comm = getDefaultComm()
  comm.barrier()
  var time = qexTime()
  comm.broadcast(time)
  inc t.calls
  if t.batch < 0:
    # The first call prepares what later ones reuse.
    if t.calls == 2: t.start = time
    if t.calls > 2 and time - t.start > Warmup:
      let each = (time - t.start)/float(t.calls - 2)
      t.reps = max(1, int(Batch/each))
      t.batch = if each > 0.5: Batches - 3 else: 0
  else:
    echo "time ", t.name, " ", (time - t.begun)/float(t.reps)
    inc t.batch
  result = t.batch < Batches
  resetTimers() # of the profile that QEX keeps
  t.begun = qexTime()
  comm.broadcast(t.begun)

template bench*(title: string; body: untyped) =
  ## Time the body. All ranks do this together.
  block:
    var timer = newTimer(title)
    while timer.more():
      for call in 0..<timer.reps: body

proc report*(name: string; value: float) =
  ## A number that every library should compute
  echo "value ", name, " ", value

proc argument(i: int): string =
  if i > paramCount(): qexError("usage: PROGRAM LATTICE RANKS DIRECTORY")
  paramStr(i)

proc numbers(text: string): seq[int] =
  ## The numbers of 16.16.16.32
  for number in text.split('.'): result.add parseInt(number)

proc lattice*(): auto =
  ## The lattice of the first argument, on the grid of ranks of the second
  let
    size = numbers(argument(1))
    ranks = numbers(argument(2))
  newLayout(size, ranks)

proc configuration*(): string =
  ## Where the gauge field is
  argument(3) & "/links" & argument(1) & ".lime"

proc readLinks*(u: auto) =
  ## Read the gauge field of configuration() into u, or stop with an error
  if u.loadGauge(configuration()) != 0:
    qexError("the gauge field could not be read")

proc key*(lo: Layout; i: int): int =
  ## A number for the local site i, from its coordinates
  lo.coords[0][i].int + 3*lo.coords[1][i].int + 5*lo.coords[2][i].int +
    7*lo.coords[3][i].int
