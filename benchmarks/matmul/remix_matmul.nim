#[
file: benchmarks/matmul/remix_matmul.nim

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

## Dense three-by-three matrix products on packed physical sites.

import qremix

import std/syncio
import std/cmdline
import std/posix/posix

type Site = Matrix[Complex[D], 3]

let threadClock {.
  importc: "CLOCK_THREAD_CPUTIME_ID", header: "<time.h>"
.}: ClockId

proc workers(): cint {.importc: "omp_get_max_threads", header: "<omp.h>".}

proc wallSeconds(): float64 {.importc: "omp_get_wtime", header: "<omp.h>".}

proc seconds(): float64 =
  if workers() != 1: return wallSeconds()

  var stamp = default(Timespec)
  require(clock_gettime(threadClock, stamp) == 0,
          "thread CPU clock unavailable")
  float64(stamp.tv_sec)+1.0e-9*float64(stamp.tv_nsec)

proc multiply(l: Lattice[RemixLanes]; a, b: Field[Site]; c: var Field[Site]) =
  within Host:
    let
      x = a.view(Read)
      y = b.view(Read)
    var z = c.view(WriteDiscard)

    parallel for n in l.sites(Packed): z[n] = x[n]*y[n]

proc bench(side: int) =
  let l = newLattice([side, side, side, side], simd = [1, 1, 2, 2])
  var
    a = l.newField(Site)
    b = l.newField(Site)
    c = l.newField(Site)
    left = default(Site)
    right = default(Site)

  for i in 0..<3:
    for j in 0..<3:
      left[i, j] = complex[D](float64(1+2*i-j), float64(i+j))
      right[i, j] = complex[D](float64(j+1), float64(1-i))

  within Host:
    var
      x = a.view(WriteDiscard)
      y = b.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      x[n] = left
      y[n] = right

  multiply(l, a, b, c)
  var reps = 1
  while true:
    let begin = seconds()
    for i in 0..<reps: multiply(l, a, b, c)
    if seconds()-begin >= 0.06: break
    reps *= 2

  for batch in 0..<7:
    let begin = seconds()
    for i in 0..<reps: multiply(l, a, b, c)
    echo "seconds ", (seconds()-begin)/float64(reps)

  let total = sum(c)
  for i in 0..<3:
    for j in 0..<3:
      var
        re = 0
        im = 0

      for k in 0..<3:
        re += (1+2*i-k)*(j+1)-(i+k)*(1-k)
        im += (1+2*i-k)*(1-k)+(i+k)*(j+1)
      require(
        total[i, j] == complex[D](float64(re*l.globalSites),
                                  float64(im*l.globalSites)),
        "QrEmiX matrix product checksum failed"
      )

remixInit()
bench(if paramCount() > 0 and paramStr(1) == "8": 8 else: 4)
remixFinalize()
