#[
file: benchmarks/qremix/bench.nim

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
## other libraries.

import qremix

import std/cmdline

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
  begun, start: float64

proc now(): float64 =
  remix.wait()
  seconds(getTics())

proc newTimer*(name: string): Timer =
  Timer(name: name, reps: 1, calls: 0, batch: -1, begun: 0.0, start: 0.0)

proc more*(t: var Timer): bool =
  ## Whether to call the code another t.reps times.
  barrier()
  var time = now()
  broadcast(time)
  inc t.calls
  if t.batch < 0:
    # The first call prepares what later ones reuse.
    if t.calls == 2: t.start = time
    if t.calls > 2 and time - t.start > Warmup:
      let each = (time - t.start)/float64(t.calls - 2)
      t.reps = max(1, int(Batch/each))
      t.batch = if each > 0.5: Batches - 3 else: 0
  else:
    print "time ", t.name, " ", (time - t.begun)/float64(t.reps)
    inc t.batch
  result = t.batch < Batches
  t.begun = now()
  broadcast(t.begun)

template bench*(title: string; body: untyped) {.untyped.} =
  ## Time the body. All ranks do this together.
  block:
    var timer = newTimer(title)
    while timer.more():
      for call in 0..<timer.reps: body

proc report*(name: string; value: float64) =
  ## A number that every library should compute
  print "value ", name, " ", value

proc argument(i: int): string =
  require(i <= paramCount(), "usage: PROGRAM LATTICE RANKS DIRECTORY")
  paramStr(i)

proc numbers(text: string): seq[int] =
  ## The numbers of 16.16.16.32
  var
    number = 0
    digits = 0
    valid = true
  result = @[]
  for c in text & ".":
    if c == '.':
      valid = valid and digits > 0
      result.add number
      number = 0
      digits = 0
    else:
      valid = valid and c in '0'..'9'
      number = 10*number + ord(c) - ord('0')
      inc digits
  require(valid, "LATTICE and RANKS are numbers such as 16.16.16.32")

proc lattice*(): Lattice[RemixLanes] =
  ## The lattice of the first argument, on the grid of ranks of the second
  newLattice(numbers(argument(1)), mpi = numbers(argument(2)))

proc path*(name: string): string =
  ## A file for the benchmarks to read or write
  argument(3) & "/" & name

proc configuration*(): string =
  ## Where the gauge field is, without the ending
  path("links" & argument(1))
