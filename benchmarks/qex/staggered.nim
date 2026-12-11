#[
file: benchmarks/qex/staggered.nim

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

## Staggered fermions with QEX: the naive operator, the improved one with
## three-link hops, and an even-odd solver.

import qex
import physics/qcdTypes
import physics/stagD
import solvers/cg
import solvers/solverBase
import gauge
import bench

const Mass = 0.1

proc phases(g: auto) =
  ## The staggered signs (-1)^0, (-1)^x, (-1)^(x+y) and (-1)^(x+y+z)
  threads: g.stagPhase([0, 1, 3, 7])

proc lines(u: auto): auto =
  ## The products of three links
  result = u[0].l.newGauge
  for mu in 0..<u.len:
    var line = newOneOf(u[mu])
    threads: line := u[mu]
    for i in 1..2:
      var shifter = newShifter(line, mu, 1)
      threads:
        let next = u[mu]*(shifter ^* line)
        threadBarrier()
        line := next
    let f = result[mu]
    threads: f := line

proc pattern(x: auto) =
  ## Numbers that any library can make
  let lo = x.l
  for i in 0..<lo.nSites:
    let k = key(lo, i)
    for c in 0..<3:
      x{i}[c].re := 0.1*float((k + c) mod 11) - 0.5
      x{i}[c].im := 0.1*float((k*k + 2*c) mod 13) - 0.6

proc square(x: auto): float =
  var total = 0.0
  threads:
    let t = x.norm2
    threadMaster: total = t
  total

proc hop(y, g, x, d: auto) =
  threads: stagD1(d, y, g, x)

proc main() =
  let lo = lattice()
  var
    u = lo.newGauge
    x = lo.ColorVector
    y = lo.ColorVector
  readLinks(u)
  let long = lines(u)
  var
    thin = lo.newGauge
    fat = lo.newGauge
    naik = lo.newGauge
  phases(u)
  phases(long)
  threads:
    for mu in 0..<4:
      thin[mu] := 0.5*u[mu]
      fat[mu] := (9.0/16.0)*u[mu]
      naik[mu] := (-1.0/48.0)*long[mu]
  pattern(x)

  let all = initStagD(x, "all")
  bench("staggered"): hop(y, thin, x, all)
  report("staggered", square(y))

  let
    improved = newStag3(fat, naik)
    all3 = initStagD3(x, "all")
  bench("improved staggered"): hop(y, improved.g, x, all3)
  report("improved staggered", square(y))

  # (m² - D²) on even sites. QEX's operator is four times this one, so that
  # the links need no factor.
  let s = newStag(u)
  var solver = initSolverParams()
  solver.r2req = 1e-16
  solver.maxits = 10000
  solver.verbosity = 0
  solver.subset.layoutSubset(lo, "even")
  proc apply(a, b: typeof(x)) =
    threadBarrier()
    stagD2ee(s.se, s.so, a, s.g, b, Mass*Mass)
  let operator = (apply: apply, precon: cpNone)
  var state = newCgState(y, x)
  bench("staggered solve"):
    threads: y := 0
    state.reset
    state.solve(operator, solver)
  report("staggered iterations", float(solver.iterations))
  threads: y := 4.0*y
  report("staggered solve", square(y))

qexInit()
main()
qexFinalize()
