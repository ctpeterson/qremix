#[
file: benchmarks/qex/links.nim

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

## Pure gauge theory with an SU(3) field on four dimensions, with QEX.

import qex
import physics/qcdTypes
import comms/comms
import comms/halo
import gauge
import bench

const
  Pi = 3.141592653589793
  Beta = 6.0

# The coefficient cancels the 1/3 of QEX's force.
let action = GaugeActionCoeffs(plaq: 3.0)

type Charge[H, M] = object
  ## The links with halos, and the maps that fill them for the clover
  halos: seq[H]
  maps: seq[M]

proc plaquette(u: auto): float = u.plaq.sum

proc force(f, u, work: auto) = action.force(u, f, work = work)

proc turn(v: auto; scale: float; p, u: auto) =
  ## v = exp(scale p) u
  threads:
    for mu in 0..<v.len:
      for e in v[mu]:
        var x {.noInit.}: type(load1(p[0][0]))
        x := scale*p[mu][e]
        let y = expAH(x)*u[mu][e]
        v[mu][e] := y

proc square(p: auto): float =
  var total = 0.0
  threads:
    var t = 0.0
    for mu in 0..<p.len: t += p[mu].norm2
    threadMaster: total = t
  total

proc copy(v, u: auto) =
  threads:
    for mu in 0..<v.len: v[mu] := u[mu]

# Wilson flow

proc flowStage(u, p, f: auto; a, b: float) =
  ## p = a f + b p, u = exp(p) u
  threads:
    for mu in 0..<u.len:
      for e in u[mu]:
        var x {.noInit.}: type(load1(p[0][0]))
        if b == 0.0: x := a*f[mu][e]
        else: x := a*f[mu][e] + b*p[mu][e]
        let y = expAH(x)*u[mu][e]
        p[mu][e] := x
        u[mu][e] := y

proc flowStep(u, p, f, work: auto; time: float) =
  ## The third-order scheme of arXiv:1006.4518
  force(f, u, work)
  flowStage(u, p, f, -0.25*time, 0.0)
  force(f, u, work)
  flowStage(u, p, f, -8.0/9.0*time, -17.0/9.0)
  force(f, u, work)
  flowStage(u, p, f, -0.75*time, -1.0)

# Topological charge

proc newCharge(u: auto): auto =
  let
    lo = u[0].l
    hl = lo.makeHaloLayout([1, 1, 1, 1], [1, 1, 1, 1])
  var
    halos: seq[type(makeHalo(hl, u[0]))]
    maps: seq[HaloMap[type(lo)]]
  for mu in 0..<4:
    var offsets: seq[seq[int32]]
    for nu in 0..<4:
      if nu != mu:
        for (a, b) in [(0, 1), (0, -1), (-1, 0), (-1, 1), (-1, -1), (1, -1)]:
          var offset = newSeq[int32](4)
          offset[mu] = int32(a)
          offset[nu] = int32(b)
          offsets.add offset
    maps.add hl.makeHaloMap(getDefaultComm(), offsets)
    halos.add makeHalo(hl, u[mu])
  Charge[type(halos[0]), type(maps[0])](halos: halos, maps: maps)

proc charge(work: auto): float =
  ## From the clover, the plaquettes at each corner of a site
  let
    h = work.halos
    hl = h[0].layout
    comm = getDefaultComm()
  var total = 0.0
  for mu in 0..<4: h[mu].update(work.maps[mu], comm)
  threads:
    var t = 0.0
    for i in h[0].field:
      type M = type(load1(h[0][0]))
      template strength(f: untyped; mu, nu: int) =
        var f {.noInit.}: M
        block:
          let
            right = hl.neighborFwd[mu][i]
            up = hl.neighborFwd[nu][i]
            left = hl.neighborBck[mu][i]
            down = hl.neighborBck[nu][i]
            leftUp = hl.neighborFwd[nu][left]
            leftDown = hl.neighborBck[nu][left]
            rightDown = hl.neighborBck[nu][right]
          var a {.noInit.}, b {.noInit.}, clover {.noInit.}: M
          a := h[mu][i]*h[nu][right]
          b := h[nu][i]*h[mu][up]
          clover := a*b.adj
          a := h[nu][left]*h[mu][leftUp]
          b := h[nu][i]*a.adj
          clover += b*h[mu][left]
          a := h[nu][leftDown]*h[mu][left]
          b := h[mu][leftDown]*h[nu][down]
          clover += a.adj*b
          a := h[mu][down]*h[nu][rightDown]
          b := a*h[mu][i].adj
          clover += h[nu][down].adj*b
          f := 0.125*clover
          f -= 0.125*clover.adj
      strength(xy, 0, 1)
      strength(zt, 2, 3)
      strength(xz, 0, 2)
      strength(yt, 1, 3)
      strength(xt, 0, 3)
      strength(yz, 1, 2)
      t += simdSum(redot(xy, zt) - redot(xz, yt) + redot(xt, yz))
    threadRankSum(t)
    threadMaster: total = t
  total/(4.0*Pi*Pi)

# Molecular dynamics

proc kick(p, u, work: auto; time: float) =
  discard action.forceKick(u, p, p, -time*Beta/6.0, work = work)

proc energy(p, u: auto): float =
  let planes = 6.0*float(u[0].l.physVol)
  square(p) + Beta*planes*(1.0 - plaquette(u))

proc trajectory(u, p, start, work: auto): float =
  ## The change of energy in ten leapfrog steps. The momentum comes from the
  ## links, so that it is the same in other libraries.
  let time = 0.02
  threads:
    for mu in 0..<u.len:
      for e in u[mu]:
        u[mu][e] := start[mu][e]
        p[mu][e].projectTAH start[mu][e]
  let before = energy(p, u)
  kick(p, u, work, 0.5*time)
  for i in 1..10:
    turn(u, time, p, u)
    kick(p, u, work, (if i < 10: time else: 0.5*time))
  energy(p, u) - before

proc main() =
  let lo = lattice()
  var
    u = lo.newGauge
    v = lo.newGauge
    f = lo.newGauge
    p = lo.newGauge
    number = 0.0
  readLinks(u)
  let work = newLoopWork(u[0])

  bench("plaquette"): number = plaquette(u)
  report("plaquette", number)

  bench("force"): force(f, u, work)
  report("force", square(f))

  bench("link update"): turn(v, -0.1, f, u)
  report("link update", plaquette(v))

  bench("stout smearing"):
    force(f, u, work)
    turn(v, -0.1, f, u)
  report("stout smearing", plaquette(v))

  copy(v, u)
  flowStep(v, p, f, work, 0.01)
  report("flow step", plaquette(v))
  bench("flow step"): flowStep(v, p, f, work, 0.01)

  # The field strength is smooth after some flow.
  copy(v, u)
  for i in 1..20: flowStep(v, p, f, work, 0.05)
  let smooth = newCharge(v)
  bench("topological charge"): number = charge(smooth)
  report("topological charge", number)

  bench("trajectory"): number = trajectory(v, p, u, work)
  report("trajectory", number)

qexInit()
main()
qexFinalize()
