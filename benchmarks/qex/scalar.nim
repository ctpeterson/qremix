#[
file: benchmarks/qex/scalar.nim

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

## The φ⁴ theory on four dimensions, with QEX.

import qex
import physics/qcdTypes
import bench

const
  MassSquared = 0.5
  Lambda = 1.0

proc action(x, forward: auto): float =
  var total = 0.0
  threads:
    var s = 0.0
    for mu in 0..<4: startSB(forward[mu], x[ix])
    for i in x:
      let here = x[i]
      var near {.noInit.}: evalType(x[i])
      near := 0
      for mu in 0..<4: localSB(forward[mu], i, near += it, x[ix])
      let square = here*here
      s += simdSum((0.5*MassSquared + 4.0)*square +
                   (Lambda/24.0)*square*square - here*near)
    for mu in 0..<4:
      template remote(i, it: untyped) = s -= simdSum(x[i]*it)
      boundarySB2(forward[mu], remote)
    threadRankSum(s)
    threadMaster: total = s
  total

proc force(f, x, forward, backward: auto) =
  threads:
    for mu in 0..<4: startSB(forward[mu], x[ix])
    for mu in 0..<4: startSB(backward[mu], x[ix])
    for i in x:
      let here = x[i]
      var total {.noInit.}: evalType(x[i])
      total := (MassSquared + 8.0)*here + (Lambda/6.0)*here*here*here
      for mu in 0..<4:
        localSB(forward[mu], i, total -= it, x[ix])
        localSB(backward[mu], i, total -= it, x[ix])
      f[i] := total

    template remote(i, it: untyped) = f[i] -= it
    for mu in 0..<4: boundarySB2(forward[mu], remote)
    for mu in 0..<4: boundarySB2(backward[mu], remote)

proc square(x: auto): float =
  var total = 0.0
  threads:
    let t = x.norm2
    threadMaster: total = t
  total

proc trajectory(x, p, f, start, momentum, forward, backward: auto): float =
  ## The change of energy in ten leapfrog steps
  let time = 0.05
  threads:
    x := start
    p := momentum
  let before = 0.5*square(p) + action(x, forward)
  force(f, x, forward, backward)
  threads: p -= (0.5*time)*f
  for i in 1..10:
    threads: x += time*p
    force(f, x, forward, backward)
    let kick = if i < 10: time else: 0.5*time
    threads: p -= kick*f
  0.5*square(p) + action(x, forward) - before

proc main() =
  let lo = lattice()
  var
    start = lo.Real
    momentum = lo.Real
    x = lo.Real
    p = lo.Real
    f = lo.Real
    forward = createShiftBufs(x, 1, "all")
    backward = createShiftBufs(x, -1, "all")
    number = 0.0

  # Numbers that any library can make
  for i in 0..<lo.nSites:
    let k = key(lo, i)
    start{i} := 0.1*float(k mod 11) - 0.5
    momentum{i} := 0.1*float(k*k mod 13) - 0.6

  bench("scalar action"): number = action(start, forward)
  report("scalar action", number)
  bench("scalar force"): force(f, start, forward, backward)
  report("scalar force", square(f))
  bench("scalar trajectory"):
    number = trajectory(x, p, f, start, momentum, forward, backward)
  report("scalar trajectory", number)

qexInit()
main()
qexFinalize()
