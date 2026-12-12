#[
file: benchmarks/qex/gpulinks.nim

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

## Pure gauge theory with an SU(3) field on four dimensions, on one GPU with
## QEX.

import gpu
import gauge
import bench

const
  Pi = 3.141592653589793
  Beta = 6.0

# In a kernel. Those on links and planes have a thread for every one.

template element(u: untyped): untyped = index(typeof(u[0]), Site)

template forceAt(f, u, near, mu, s: untyped) =
  ## f = TA(U S), where S is the sum of the staples
  var f {.noInit.}: element(u)
  block:
    let right = near.ahead(mu, s)
    var
      staples {.noInit.}: element(u)
      m {.noInit.}: element(u)
    staples := 0
    for nu in 0..<4:
      if nu != mu:
        let
          up = near.ahead(nu, s)
          down = near.behind(nu, s)
          rightDown = near.ahead(mu, down)
        var a {.noInit.}, b {.noInit.}: element(u)
        a := u[nu][right]*u[mu][up].adj
        staples += a*u[nu][s].adj
        b := u[mu][down]*u[nu][rightDown]
        staples += b.adj*u[nu][down]
    m := u[mu][s]*staples
    f.projectTAH m

template exponential(r, m, u: untyped) =
  ## r = exp(m), where m is antihermitian. This is QEX's expAH, whose code
  ## does not compile in a kernel.
  var r {.noInit.}: element(u)
  block:
    var
      square = m.norm2
      scale = 1.0
      times = 0
      x {.noInit.}: element(u)
      x2 {.noInit.}: element(u)
      x3 {.noInit.}: element(u)
      t {.noInit.}: element(u)
    while square > 1.0/16.0:
      square *= 0.25
      scale *= 0.5
      inc times
    x := scale*m
    x2 := x*x
    x3 := x2*x
    t := (1.0/479001600.0)*x3 + (1.0/39916800.0)*x2 + (1.0/3628800.0)*x
    t[] += 1.0/362880.0
    r := t*x3
    r += (1.0/40320.0)*x2 + (1.0/5040.0)*x
    r[] += 1.0/720.0
    t := r*x3
    t += (1.0/120.0)*x2 + (1.0/24.0)*x
    t[] += 1.0/6.0
    r := t*x3
    r += 0.5*x2 + x
    for i in 0..<times:
      t := r
      t[] += 2.0
      x := r*t
      r := x
    r[] += 1.0

template strength(f, u, near, mu, nu, s: untyped) =
  ## The field strength from the clover, the plaquettes at the corners of s
  var f {.noInit.}: element(u)
  block:
    let
      right = near.ahead(mu, s)
      up = near.ahead(nu, s)
      left = near.behind(mu, s)
      down = near.behind(nu, s)
      leftUp = near.ahead(nu, left)
      leftDown = near.behind(nu, left)
      rightDown = near.behind(nu, right)
    var
      a {.noInit.}: element(u)
      b {.noInit.}: element(u)
      clover {.noInit.}: element(u)
    a := u[mu][s]*u[nu][right]
    b := u[nu][s]*u[mu][up]
    clover := a*b.adj
    a := u[nu][left]*u[mu][leftUp]
    b := u[nu][s]*a.adj
    clover += b*u[mu][left]
    a := u[nu][leftDown]*u[mu][left]
    b := u[mu][leftDown]*u[nu][down]
    clover += a.adj*b
    a := u[mu][down]*u[nu][rightDown]
    b := a*u[mu][s].adj
    clover += u[nu][down].adj*b
    f := 0.125*clover
    f -= 0.125*clover.adj

# On the GPU

proc plaquette(u, sum: auto; near: Near; n: int): float =
  onGpu(6*n):
    var part = 0.0
    for i in gpuRange(6*n):
      let
        s = Site(i mod n)
        plane = i div n
        mu = if plane < 3: 0 elif plane < 5: 1 else: 2
        nu = if plane < 3: plane + 1 elif plane < 5: plane - 1 else: 3
        right = near.ahead(mu, s)
        up = near.ahead(nu, s)
      var
        a {.noInit.}: element(u)
        b {.noInit.}: element(u)
      a := u[mu][s]*u[nu][right]
      b := u[nu][s]*u[mu][up]
      part += redot(b, a)
    sum.reduce part
  sum.value/float(18*n)

proc force(f, u: auto; near: Near; n: int; wait = true) =
  launch(4*n, wait):
    for i in gpuRange(4*n):
      let
        s = Site(i mod n)
        mu = i div n
      forceAt(here, u, near, mu, s)
      f[mu][s] := here

proc turn(v: auto; scale: float; p, u: auto; n: int; wait = true) =
  ## v = exp(scale p) u
  launch(4*n, wait):
    for i in gpuRange(4*n):
      let
        s = Site(i mod n)
        mu = i div n
      var x {.noInit.}: element(u)
      x := scale*p[mu][s]
      exponential(y, x, u)
      x := y*u[mu][s]
      v[mu][s] := x

proc smear(v: auto; scale: float; u: auto; near: Near; n: int) =
  launch(4*n, true):
    for i in gpuRange(4*n):
      let
        s = Site(i mod n)
        mu = i div n
      forceAt(here, u, near, mu, s)
      here *= scale
      exponential(y, here, u)
      here := y*u[mu][s]
      v[mu][s] := here

proc kick(p: auto; a, b: float; u: auto; near: Near; n: int; wait = true) =
  ## p = a f + b p
  launch(4*n, wait):
    for i in gpuRange(4*n):
      let
        s = Site(i mod n)
        mu = i div n
      forceAt(here, u, near, mu, s)
      here *= a
      if b != 0.0: here += b*p[mu][s]
      p[mu][s] := here

proc square(p, sum: auto; n: int): float =
  onGpu(4*n):
    var part = 0.0
    for i in gpuRange(4*n):
      let
        s = Site(i mod n)
        mu = i div n
      part += p[mu][s].norm2
    sum.reduce part
  sum.value

proc copy(v, u: auto; n: int) =
  launch(4*n, false):
    for i in gpuRange(4*n):
      let
        s = Site(i mod n)
        mu = i div n
      v[mu][s] := u[mu][s]

proc flowStep(u, p: auto; near: Near; n: int; time: float) =
  ## The third-order scheme of arXiv:1006.4518
  kick(p, -0.25*time, 0.0, u, near, n, wait = false)
  turn(u, 1.0, p, u, n, wait = false)
  kick(p, -8.0/9.0*time, -17.0/9.0, u, near, n, wait = false)
  turn(u, 1.0, p, u, n, wait = false)
  kick(p, -0.75*time, -1.0, u, near, n, wait = false)
  turn(u, 1.0, p, u, n)

proc charge(u, sum: auto; near: Near; n: int): float =
  onGpu(3*n):
    var part = 0.0
    for i in gpuRange(3*n):
      let
        s = Site(i mod n)
        # The planes 0 k and j l
        k = i div n + 1
        j = if k == 1: 2 else: 1
        l = if k == 3: 2 else: 3
      strength(e, u, near, 0, k, s)
      strength(b, u, near, j, l, s)
      if k == 2: part -= redot(e, b)
      else: part += redot(e, b)
    sum.reduce part
  sum.value/(4.0*Pi*Pi)

proc energy(p, u, sum: auto; near: Near; n: int): float =
  square(p, sum, n) + Beta*float(6*n)*(1.0 - plaquette(u, sum, near, n))

proc trajectory(u, p, start, momentum, sum: auto; near: Near; n: int): float =
  ## The change of energy in ten leapfrog steps
  let
    time = 0.02
    push = -time*Beta/6.0
  copy(u, start, n)
  copy(p, momentum, n)
  let before = energy(p, u, sum, near, n)
  kick(p, 0.5*push, 1.0, u, near, n, wait = false)
  for i in 1..10:
    turn(u, time, p, u, n, wait = false)
    let push = if i < 10: push else: 0.5*push
    kick(p, push, 1.0, u, near, n, wait = false)
  energy(p, u, sum, near, n) - before

proc main() =
  let
    lo = lattice()
    n = lo.nSites
  var
    links = lo.newGauge
    start = lo.newGauge
    sum = newGpuSum[float](6*n)
    number = 0.0
  readLinks(links)
  # The momentum comes from the links, so that it is the same in other
  # libraries.
  threads:
    for mu in 0..<4:
      for e in start[mu]: start[mu][e].projectTAH links[mu][e]
  let
    near = lo.neighbours
    u = links.send
    v = links.send
    f = links.send
    p = links.send
    momentum = start.send

  bench("plaquette"): number = plaquette(u, sum, near, n)
  report("plaquette", number)

  bench("force"): force(f, u, near, n)
  report("force", square(f, sum, n))

  bench("link update"): turn(v, -0.1, f, u, n)
  report("link update", plaquette(v, sum, near, n))

  bench("stout smearing"): smear(v, -0.1, u, near, n)
  report("stout smearing", plaquette(v, sum, near, n))

  copy(v, u, n)
  flowStep(v, p, near, n, 0.01)
  report("flow step", plaquette(v, sum, near, n))
  bench("flow step"): flowStep(v, p, near, n, 0.01)

  # The field strength is smooth after some flow.
  copy(v, u, n)
  for i in 1..20: flowStep(v, p, near, n, 0.05)
  bench("topological charge"): number = charge(v, sum, near, n)
  report("topological charge", number)

  bench("trajectory"): number = trajectory(v, p, u, momentum, sum, near, n)
  report("trajectory", number)

qexInit()
main()
qexFinalize()
