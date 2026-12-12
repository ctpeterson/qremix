#[
file: benchmarks/qex/wilson.nim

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

## Wilson fermions with QEX, and an even-odd solver.

import qex
import physics/qcdTypes
import physics/wilsonD
import solvers/cg
import solvers/solverBase
import gauge
import bench

const
  Mass = 0.1
  Diagonal = 4.0 + Mass

proc pattern(x: auto; spin: int) =
  ## Numbers that any library can make, at one spin
  let lo = x.l
  threads: x := 0
  for i in 0..<lo.nSites:
    let k = key(lo, i)
    for c in 0..<3:
      x{i}[spin][c].re := 0.1*float((k + c) mod 11) - 0.5
      x{i}[spin][c].im := 0.1*float((k*k + 2*c) mod 13) - 0.6

proc square(x: auto): float =
  var total = 0.0
  threads:
    let t = x.norm2
    threadMaster: total = t
  total

proc hop(y, g, x, d: auto) =
  threads:
    wilsonDM(d, y, g, x, 6):
      rir := Diagonal*x[ir]

proc main() =
  let lo = lattice()
  var
    u = lo.newGauge
    half = lo.newGauge
    x = lo.DiracFermion
    y = lo.DiracFermion
    t = lo.DiracFermion
    total = 0.0
  readLinks(u)
  threads:
    for mu in 0..<4: half[mu] := 0.5*u[mu]

  let all = initWilsonD(x, "all")
  pattern(x, 0)
  bench("wilson"): hop(y, half, x, all)

  # The sum over the spins of the source is the same for any γ matrices.
  for spin in 0..<4:
    pattern(x, spin)
    hop(y, half, x, all)
    total += square(y)
  report("wilson", total)

  # M†M on even sites, where M is the Schur complement
  let s = newWilson(u)
  var
    solver = initSolverParams()
    state = newCgState(y, x)
  solver.r2req = 1e-16
  solver.maxits = 10000
  solver.verbosity = 0
  solver.subset.layoutSubset(lo, "even")
  proc apply(a, b: typeof(x)) =
    threadBarrier()
    wilsonD2eex(s.se, s.so, t, s.g, b, Diagonal*Diagonal)
    threadBarrier()
    wilsonD2ee(s.se, s.so, a, s.g, t, Diagonal*Diagonal)
    threadBarrier()
  let operator = (apply: apply, precon: cpNone)
  bench("wilson solve"):
    threads: y := 0
    state.reset
    state.solve(operator, solver)
  report("wilson iterations", float(solver.iterations))

qexInit()
main()
qexFinalize()
