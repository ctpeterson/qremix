#[
file: benchmarks/qex/gpustaggered.nim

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

## Staggered fermions on one GPU with QEX: the naive operator, the improved
## one with three-link hops, and an even-odd solver.

import gpu
import physics/stagD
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
    let f = result[mu]
    var line = newOneOf(u[mu])
    threads: line := u[mu]
    for i in 1..2:
      var shifter = newShifter(line, mu, 1)
      threads:
        let next = u[mu]*(shifter ^* line)
        threadBarrier()
        line := next
    threads: f := line

proc pattern(x: auto) =
  ## Numbers that any library can make
  let lo = x.l
  for i in 0..<lo.nSites:
    let k = key(lo, i)
    for c in 0..<3:
      x{i}[c].re := 0.1*float((k + c) mod 11) - 0.5
      x{i}[c].im := 0.1*float((k*k + 2*c) mod 13) - 0.6

template hops(total, g, x, near, s: untyped) =
  ## Add the hops from the sites around s but the first one
  block:
    let site = near.behind(0, s)
    total -= g[0][site].adj*x[site]
  for mu in 1..<4:
    block:
      let site = near.ahead(mu, s)
      total += g[mu][s]*x[site]
    block:
      let site = near.behind(mu, s)
      total -= g[mu][site].adj*x[site]

proc hop(y, g, x: auto; near: Near; n: int) =
  onGpu(n):
    for i in gpuRange(n):
      let
        s = Site(i)
        site = near.ahead(0, s)
      var total = g[0][s]*x[site]
      hops(total, g, x, near, s)
      y[s] := total

proc hop3(y, g, x, h: auto; near, far: Near; n: int) =
  onGpu(n):
    for i in gpuRange(n):
      let
        s = Site(i)
        site = near.ahead(0, s)
      var total = g[0][s]*x[site]
      hops(total, g, x, near, s)
      let next = far.ahead(0, s)
      total += h[0][s]*x[next]
      hops(total, h, x, far, s)
      y[s] := total

# The solver. Even sites come before odd ones.

proc norm(x, sum: auto; n: int): float =
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let s = Site(i)
      part += x[s].norm2
    sum.reduce part
  sum.value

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

proc hopOdd(y, g, x: auto; near: Near; n: int) =
  launch(n, false):
    for i in gpuRange(n):
      let
        s = Site(n + i)
        site = near.ahead(0, s)
      var total = g[0][s]*x[site]
      hops(total, g, x, near, s)
      y[s] := total

proc apply(y, g, t, x, sum: auto; near: Near; n: int): float =
  ## y = m² x - D t on even sites, and x·y
  let square = Mass*Mass
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let
        s = Site(i)
        site = near.ahead(0, s)
      var total = g[0][s]*t[site]
      hops(total, g, t, near, s)
      var here = square*x[s]
      here -= total
      y[s] := here
      part += redot(x[s], here)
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
  ## The number of steps
  var square = start(x, r, p, b, sum, n)
  let target = 1e-16*square
  while square > target:
    hopOdd(t, g, p, near, n)
    let
      alpha = square/apply(a, g, t, p, sum, near, n)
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
    x = lo.ColorVector
    y = lo.ColorVector
    sum = newGpuSum[float](n)
    thin = lo.newGauge
    fat = lo.newGauge
    naik = lo.newGauge
  readLinks(u)
  phases(u)
  let long = lines(u)
  threads:
    for mu in 0..<4:
      thin[mu] := 0.5*u[mu]
      fat[mu] := (9.0/16.0)*u[mu]
      naik[mu] := (-1.0/48.0)*long[mu]
  pattern(x)
  let
    near = lo.neighbours
    far = lo.neighbours(3)
    source = x.send
    target = y.send
    links = thin.send
    links1 = fat.send
    links3 = naik.send

  bench("staggered"): hop(target, links, source, near, n)
  report("staggered", norm(target, sum, n))

  bench("improved staggered"):
    hop3(target, links1, source, links3, near, far, n)
  report("improved staggered", norm(target, sum, n))

  # (m² - D²) on even sites
  var
    work: array[4, type(x)]
    steps = 0
  for w in work.mitems: w = lo.ColorVector
  let
    r = work[0].send
    p = work[1].send
    a = work[2].send
    t = work[3].send
  bench("staggered solve"):
    steps = solve(target, source, r, p, a, t, links, sum, near, n div 2)
  report("staggered iterations", float(steps))
  report("staggered solve", norm(target, sum, n div 2))

qexInit()
main()
qexFinalize()
