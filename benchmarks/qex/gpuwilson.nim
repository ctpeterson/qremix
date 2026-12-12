#[
file: benchmarks/qex/gpuwilson.nim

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

## Wilson fermions on one GPU with QEX, and an even-odd solver.

import gpu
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

# In a kernel

template ahead1(total, g, x, near, mu, s, project, reconstruct: untyped) =
  block:
    let
      site = near.ahead(mu, s)
      half = project(x[site])
      turned = g[mu][s]*half
    total += reconstruct(turned)

template behind1(total, g, x, near, mu, s, project, reconstruct: untyped) =
  block:
    let
      site = near.behind(mu, s)
      half = project(x[site])
      turned = g[mu][site].adj*half
    total += reconstruct(turned)

template hops(total, g, x, near, s: untyped) =
  ## total += Σ (1 - γ) U x + (1 + γ) U† x
  ahead1(total, g, x, near, 0, s, spproj1m, sprecon1m)
  ahead1(total, g, x, near, 1, s, spproj2m, sprecon2m)
  ahead1(total, g, x, near, 2, s, spproj3m, sprecon3m)
  ahead1(total, g, x, near, 3, s, spproj4m, sprecon4m)
  behind1(total, g, x, near, 0, s, spproj1p, sprecon1p)
  behind1(total, g, x, near, 1, s, spproj2p, sprecon2p)
  behind1(total, g, x, near, 2, s, spproj3p, sprecon3p)
  behind1(total, g, x, near, 3, s, spproj4p, sprecon4p)

template adjointHops(total, g, x, near, s: untyped) =
  ## total += Σ (1 + γ) U x + (1 - γ) U† x
  ahead1(total, g, x, near, 0, s, spproj1p, sprecon1p)
  ahead1(total, g, x, near, 1, s, spproj2p, sprecon2p)
  ahead1(total, g, x, near, 2, s, spproj3p, sprecon3p)
  ahead1(total, g, x, near, 3, s, spproj4p, sprecon4p)
  behind1(total, g, x, near, 0, s, spproj1m, sprecon1m)
  behind1(total, g, x, near, 1, s, spproj2m, sprecon2m)
  behind1(total, g, x, near, 2, s, spproj3m, sprecon3m)
  behind1(total, g, x, near, 3, s, spproj4m, sprecon4m)

# On the GPU

proc norm(x, sum: auto; n: int): float =
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let s = Site(i)
      part += x[s].norm2
    sum.reduce part
  sum.value

proc hop(y, g, x: auto; near: Near; n: int) =
  onGpu(n):
    for i in gpuRange(n):
      let s = Site(i)
      var total {.noInit.}: index(typeof(x), Site)
      total := Diagonal*x[s]
      hops(total, g, x, near, s)
      y[s] := total

# The solver. Even sites come before odd ones, and the links hold -U/2.

template defineHalf(odd, even, hops: untyped) =
  ## Half of M†M, where M is the Schur complement. odd(t, x) comes first and
  ## even(y, t, x) gives x·y.

  proc odd(y, g, x: auto; near: Near; n: int) =
    launch(n, false):
      for i in gpuRange(n):
        let s = Site(n + i)
        var total {.noInit.}: index(typeof(x), Site)
        total := 0
        hops(total, g, x, near, s)
        y[s] := total

  proc even(y, g, t, x: auto; near: Near; n: int) =
    launch(n, false):
      for i in gpuRange(n):
        let s = Site(i)
        var total {.noInit.}: index(typeof(x), Site)
        total := 0
        hops(total, g, t, near, s)
        total *= -1.0/Diagonal
        total += Diagonal*x[s]
        y[s] := total

  proc even(y, g, t, x, v, sum: auto; near: Near; n: int): float =
    ## and v·y
    onGpu(n):
      var part = 0.0
      for i in gpuRange(n):
        let s = Site(i)
        var total {.noInit.}: index(typeof(x), Site)
        total := 0
        hops(total, g, t, near, s)
        total *= -1.0/Diagonal
        total += Diagonal*x[s]
        y[s] := total
        part += redot(v[s], total)
      sum.reduce part
    sum.value

defineHalf(hopOdd, hopEven, hops)
defineHalf(adjointOdd, adjointEven, adjointHops)

proc start(x, r, p, b, sum: auto; n: int): float =
  ## The norm of b
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let s = Site(i)
      x[s] := 0
      r[s] := b[s]
      p[s] := b[s]
      part += b[s].norm2
    sum.reduce part
  sum.value

proc residual(r, a, sum: auto; alpha: float; n: int): float =
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let s = Site(i)
      r[s] -= alpha*a[s]
      part += r[s].norm2
    sum.reduce part
  sum.value

proc advance(x, p, r: auto; alpha, beta: float; n: int) =
  launch(n, false):
    for i in gpuRange(n):
      let s = Site(i)
      x[s] += alpha*p[s]
      p[s] := r[s] + beta*p[s]

proc solve(x, b, r, p, a, t, g, sum: auto; near: Near; n: int): int =
  ## The number of steps. Odd sites of a and of t are for the operator.
  var square = start(x, r, p, b, sum, n)
  let target = 1e-16*square
  while square > target:
    hopOdd(t, g, p, near, n)
    hopEven(t, g, t, p, near, n)
    adjointOdd(a, g, t, near, n)
    let
      alpha = square/adjointEven(a, g, a, t, p, sum, near, n)
      next = residual(r, a, sum, alpha, n)
    advance(x, p, r, alpha, next/square, n)
    square = next
    inc result
  # The last kernel ends before this one does.
  discard norm(r, sum, n)

proc main() =
  let
    lo = lattice()
    n = lo.nSites
  var
    u = lo.newGauge
    half = lo.newGauge
    x = lo.DiracFermion
    sum = newGpuSum[float](n)
    total = 0.0
    steps = 0
  readLinks(u)
  threads:
    for mu in 0..<4: half[mu] := -0.5*u[mu]
  pattern(x, 0)
  var sources = [x.send, x.send, x.send, x.send]
  for spin in 1..<4:
    pattern(x, spin)
    sources[spin] = x.send
  let
    near = lo.neighbours
    links = half.send
    source = sources[3]
    target = x.send
    r = x.send
    p = x.send
    a = x.send
    t = x.send

  bench("wilson"): hop(target, links, source, near, n)

  # The sum over the spins of the source is the same for any γ matrices.
  for source in sources:
    hop(target, links, source, near, n)
    total += norm(target, sum, n)
  report("wilson", total)

  # M†M on even sites, where M is the Schur complement
  bench("wilson solve"):
    steps = solve(target, source, r, p, a, t, links, sum, near, n div 2)
  report("wilson iterations", float(steps))

qexInit()
main()
qexFinalize()
