#[
file: benchmarks/qex/gpuscalar.nim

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

## Scalar field theory with a φ⁴ interaction, on one GPU with QEX.

import gpu
import bench

const
  MassSquared = 0.5
  Lambda = 1.0

# In a kernel

template actionAt(x, near, s: untyped): untyped =
  block:
    var here, next, total: float
    here := x[s]
    for mu in 0..<4:
      let site = near.ahead(mu, s)
      next := x[site]
      total += next
    let square = here*here
    (0.5*MassSquared + 4.0)*square + (Lambda/24.0)*square*square - here*total

template forceAt(f, x, near, s: untyped) =
  var f: float
  block:
    var here, next: float
    here := x[s]
    f = (MassSquared + 8.0)*here + (Lambda/6.0)*here*here*here
    for mu in 0..<4:
      let site = near.ahead(mu, s)
      next := x[site]
      f -= next
      let last = near.behind(mu, s)
      next := x[last]
      f -= next

# On the GPU

proc action(x, sum: auto; near: Near; n: int): float =
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let s = Site(i)
      part += actionAt(x, near, s)
    sum.reduce part
  sum.value

proc energy(x, p, sum: auto; near: Near; n: int): float =
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let s = Site(i)
      var momentum: float
      momentum := p[s]
      part += 0.5*momentum*momentum
      part += actionAt(x, near, s)
    sum.reduce part
  sum.value

proc force(f, x: auto; near: Near; n: int) =
  onGpu(n):
    for i in gpuRange(n):
      let s = Site(i)
      forceAt(here, x, near, s)
      f[s] := here

proc norm(x, sum: auto; n: int): float =
  onGpu(n):
    var part = 0.0
    for i in gpuRange(n):
      let s = Site(i)
      part += x[s].norm2
    sum.reduce part
  sum.value

proc copy(y, x: auto; n: int) =
  launch(n, false):
    for i in gpuRange(n):
      let s = Site(i)
      y[s] := x[s]

proc kick(p: auto; time: float; x: auto; near: Near; n: int) =
  launch(n, false):
    for i in gpuRange(n):
      let s = Site(i)
      forceAt(here, x, near, s)
      p[s] -= time*here

proc drift(x: auto; time: float; p: auto; n: int) =
  launch(n, false):
    for i in gpuRange(n):
      let s = Site(i)
      x[s] += time*p[s]

proc trajectory(x, p, start, momentum, sum: auto; near: Near; n: int): float =
  ## The change of energy in ten leapfrog steps
  let time = 0.05
  copy(x, start, n)
  copy(p, momentum, n)
  let before = energy(x, p, sum, near, n)
  kick(p, 0.5*time, x, near, n)
  for i in 1..10:
    drift(x, time, p, n)
    kick(p, (if i < 10: time else: 0.5*time), x, near, n)
  energy(x, p, sum, near, n) - before

proc main() =
  let
    lo = lattice()
    n = lo.nSites
  var
    field = lo.Real
    field2 = lo.Real
    sum = newGpuSum[float](n)
    number = 0.0

  # Numbers that any library can make
  for i in 0..<n:
    let k = key(lo, i)
    field{i} := 0.1*float(k mod 11) - 0.5
    field2{i} := 0.1*float(k*k mod 13) - 0.6
  let
    near = lo.neighbours
    start = field.send
    momentum = field2.send
    x = field.send
    p = field.send
    f = field.send

  bench("scalar action"): number = action(start, sum, near, n)
  report("scalar action", number)
  bench("scalar force"): force(f, start, near, n)
  report("scalar force", norm(f, sum, n))
  bench("scalar trajectory"):
    number = trajectory(x, p, start, momentum, sum, near, n)
  report("scalar trajectory", number)

qexInit()
main()
qexFinalize()
