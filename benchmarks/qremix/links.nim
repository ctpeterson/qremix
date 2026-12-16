#[
file: benchmarks/qremix/links.nim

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

## Pure gauge theory with an SU(3) field on four dimensions.

import qremix
import bench
import gauge

const
  Pi = 3.141592653589793
  Beta = 6.0
  Planes = planarStencil(4)

# Wilson flow

proc flowStage(u, p: var Gauge; f: Gauge; a, b: float64) =
  ## p = a f + b p, u = exp(p) u
  within Accelerator: p = a*f + b*p
  turn(u, 1.0, p)

proc flowStep(u, p, f: var Gauge; s: Stencil[Staples]; time: float64) =
  ## The third-order scheme of arXiv:1006.4518
  force(f, u, s)
  within Accelerator: p = (-0.25*time)*f
  turn(u, 1.0, p)
  force(f, u, s)
  flowStage(u, p, f, -8.0/9.0*time, -17.0/9.0)
  force(f, u, s)
  flowStage(u, p, f, -0.75*time, -1.0)

# Topological charge

proc topologicalCharge(u: Gauge; s: Stencil[Planes]): float64 =
  ## From the clover, the plaquettes at each corner of a site
  let l = u.lattice
  var density = l.newField(Real[D])
  sequester Halo(s), Async:
    u.exchange()
    within Accelerator:
      let
        v = u.view(Read)
        h = s.view(Read)
      var e = density.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        template clover(name, mu, nu: untyped) {.untyped.} =
          let
            x = v[n][mu]
            y = v[n][nu]
            left = v[n -> h.backward[mu]][mu]
            down = v[n -> h.backward[nu]][nu]
            name =
              x*v[n -> h.forward[mu]][nu]*adj(y*v[n -> h.forward[nu]][mu]) +
              y*adj(v[n -> h.backward[mu]][nu]*
                    v[n -> h.diagonal[mu, nu, -1, 1]][mu])*left +
              adj(v[n -> h.diagonal[mu, nu, -1, -1]][nu]*left)*
                (v[n -> h.diagonal[mu, nu, -1, -1]][mu]*down) +
              adj(x*adj(v[n -> h.backward[nu]][mu]*
                        v[n -> h.diagonal[mu, nu, 1, -1]][nu])*down)

        # Contract one pair at a time. The diagonal stencil keys require
        # both pairs to be in ascending order.
        var charge = default(typeof(norm2(v[n][0])))
        for nu in 1..<4:
          let
            rho = (if nu == 1: 2 else: 1)
            sigma = (if nu == 3: 2 else: 3)
          clover(first, 0, nu)
          clover(second, rho, sigma)
          # F = (C - C†)/8. Under redot the map C → C - C† is
          # self-adjoint and its square is twice itself.
          let pair = (1.0/32.0)*redot(first - adj(first), second)
          if nu == 2: charge = charge - pair
          else: charge = charge + pair
        e[n] = charge
  sum(density).toDouble/(4.0*Pi*Pi)

# Molecular dynamics

proc kick(p, f: var Gauge; u: Gauge; s: Stencil[Staples]; time: float64) =
  force(f, u, s)
  within Accelerator: p = p - (time*Beta/6.0)*f

proc energy(p, u: Gauge; s: Stencil[Forward]): float64 =
  let planes = 6.0*float64(u.lattice.globalSites)
  norm2(p) + Beta*planes*(1.0 - plaquette(u, s))

proc trajectory(
  u: var Gauge,
  p: var Gauge,
  f: var Gauge;
  start: Gauge;
  forward: Stencil[Forward];
  staples: Stencil[Staples]
): float64 =
  ## The change of energy in ten leapfrog steps. The momentum comes from the
  ## links, so that it is the same in other libraries.
  let
    l = start.lattice
    time = 0.02
  within Accelerator: copyField(u, start)
  within Accelerator:
    let x = start.view(Read)
    var y = p.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: y[n][mu] = algebra(x[n][mu])
  let before = energy(p, u, forward)
  kick(p, f, u, staples, 0.5*time)
  for i in 1..10:
    turn(u, time, p)
    kick(p, f, u, staples, (if i < 10: time else: 0.5*time))
  energy(p, u, forward) - before

proc main() {.raises.} =
  let
    l = lattice()
    forward = l.newStencil(Forward)
    staples = l.newStencil(Staples)
    planes = l.newStencil(Planes)
  var
    u = l.newGauge()
    v = l.newGauge()
    f = l.newGauge()
    p = l.newGauge()
    number = 0.0
  sequester IO[Read](configuration() & ".lime"): u.read()

  bench("plaquette"): number = plaquette(u, forward)
  report("plaquette", number)

  bench("force"): force(f, u, staples)
  report("force", norm2(f))

  bench("link update"): turn(v, -0.1, f, u)
  report("link update", plaquette(v, forward))

  bench("stout smearing"):
    force(f, u, staples)
    turn(v, -0.1, f, u)
  report("stout smearing", plaquette(v, forward))

  within Accelerator: copyField(v, u)
  flowStep(v, p, f, staples, 0.01)
  report("flow step", plaquette(v, forward))
  bench("flow step"): flowStep(v, p, f, staples, 0.01)

  # The field strength is smooth after some flow.
  within Accelerator: copyField(v, u)
  for i in 1..20: flowStep(v, p, f, staples, 0.05)
  bench("topological charge"): number = topologicalCharge(v, planes)
  report("topological charge", number)

  bench("trajectory"): number = trajectory(v, p, f, u, forward, staples)
  report("trajectory", number)

remix.init()
try: main()
except: panic("the gauge field could not be read")
remix.finalize()
