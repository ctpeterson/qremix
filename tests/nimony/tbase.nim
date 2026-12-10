#[
file: tests/nimony/tbase.nim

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

## Exercise nested host timing, integer grid setup and configuration.

import qremix/base
import ../base/tparams

import std/strutils
import std/syncio

proc nested() =
  tic("call")
  toc("stage", flops = 12)

proc checkTiming() {.raises.} =
  resetTimers()
  tic("job")
  nested()
  toc("stage", flops = 4)
  freezeTimers()
  nested()
  thawTimers()
  toc("end")
  require(getElapsedTime() >= 0.0, "monotonic elapsed time")
  let stage = timerStats("stage")
  require(stage.count == 2 and stage.flops == 16.0, "timer totals")
  require(timerStats("end").count == 1, "resume profiling")
  require(timerReport().contains("job/call/stage"), "nested timer path")
  require(maxRssMiB() > 0.0, "peak resident memory")

proc checkGrid() =
  let shape = [4, 3, 2]
  require(product(shape) == 24, "shape volume")
  for i in 0..<product(shape):
    var coord = [0'i16, 0'i16, 0'i16]
    lexCoord(coord, i, shape)
    require(lexIndex(coord, shape) == i, "mixed radix round trip")
    require(int(coord[0]) == i mod 4, "contiguous dimension")
  require(factor(-72) == @[-1, 2, 2, 2, 3, 3], "factorization")
  require(factor(low(int)).len == sizeof(int)*8, "lowest signed integer")
  require(getDivisors(36) == @[1, 2, 3, 4, 6, 9, 12, 18, 36], "divisors")
  require(latticeFromLocalLattice([2, 4], 6) == [4, 12], "static grid")
  require(latticeFromLocalLattice(@[3, 2], 20) == @[6, 20], "dynamic grid")

remixInit()
try:
  checkParameters()
  checkProcessParameters()
  checkTiming()
  checkGrid()
  if worldRank() == 0: echo "Parameters, XML, profiling and grid setup passed"
except: panic("base utilities failed")
remixFinalize()
