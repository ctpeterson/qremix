#[
file: benchmarks/qremix/gauge.nim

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

## SU(3) gauge fields: matrix functions, loops and forces.

import qremix

const
  Forward* = forwardStencil(4)
  Staples* = stapleStencil(4)

type
  Su3* = Matrix[Complex[D], nc]
  Gauge* = Field[Vector[Su3, 4]]

proc newGauge*(l: Lattice[RemixLanes]): Gauge = l.newField(Vector[Su3, 4])

func algebra*[M](m: M): M {.untyped, acceleratorInline.} =
  ## The traceless antihermitian part
  let a = 0.5*(m - adj(m))
  a + (-1.0/3.0)*trace(a)

func exponential*[M](x: M): M {.untyped, acceleratorInline.} =
  ## exp(x) of a traceless 3×3 matrix. As x³ = t x + d, each step of the
  ## Taylor series is a step for the coefficients of 1, x and x².
  let
    x2 = x*x
    t = 0.5*trace(x2)
    d = (1.0/3.0)*trace(x2*x)
  var
    c0 = 0.0*t + makeComplex[D](1)
    c1 = 0.0*t
    c2 = 0.0*t
  for i in 0..<16:
    let
      over = 1.0/float64(16 - i)
      last = c2
    c2 = over*c1
    c1 = over*(c0 + last*t)
    c0 = over*(last*d) + makeComplex[D](1)
  c2*x2 + c1*x + c0

proc plaquette*(u: Gauge; s: Stencil[Forward]): float64 =
  ## The average of Re tr U/3 over all plaquettes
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
        var total = redot(v[n][1]*v[n -> h.forward[1]][0],
                          v[n][0]*v[n -> h.forward[0]][1])
        for mu in 2..<4:
          for nu in 0..<mu:
            total = total + redot(v[n][mu]*v[n -> h.forward[mu]][nu],
                                  v[n][nu]*v[n -> h.forward[nu]][mu])
        e[n] = total
  sum(density).toDouble/(18.0*float64(l.globalSites))

proc force*(f: var Gauge; u: Gauge; s: Stencil[Staples]) =
  ## f = the traceless antihermitian part of u times the sum of its staples
  let l = u.lattice
  sequester Halo(s), Async:
    u.exchange()
    within Accelerator:
      let
        v = u.view(Read)
        h = s.view(Read)
      var e = f.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        for mu in 0..<4:
          var staples = 0.0*v[n][mu]
          for nu in 0..<4:
            if nu != mu:
              let
                above = v[n][nu]*v[n -> h.forward[nu]][mu]
                below = v[n -> h.backward[nu]][mu]*v[n -> h.side[mu, nu]][nu]
              staples = staples + v[n -> h.forward[mu]][nu]*adj(above) +
                        adj(below)*v[n -> h.backward[nu]][nu]
          e[n][mu] = algebra(v[n][mu]*staples)

proc turn*(v: var Gauge; scale: float64; p, u: Gauge) =
  ## v = exp(scale p) u
  let l = u.lattice
  within Accelerator:
    let
      x = p.view(Read)
      y = u.view(Read)
    var z = v.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = exponential(scale*x[n][mu])*y[n][mu]

proc turn*(u: var Gauge; scale: float64; p: Gauge) =
  ## u = exp(scale p) u
  let l = u.lattice
  within Accelerator:
    let x = p.view(Read)
    var z = u.view(Write)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = exponential(scale*x[n][mu])*value(z[n][mu])
