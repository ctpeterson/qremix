#[
file: benchmarks/qremix/force.nim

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

## Compare the fused gauge force with one matrix product per lattice pass.

import qremix
import bench
import gauge

proc unfused(
  f: var Gauge;
  u: Gauge;
  s: Stencil[Staples];
  pair, staples: var Field[Su3]
) =
  ## Same shifts, order of products and halo exchange as gauge.force.
  ## Reuse two matrix fields for all four directions.
  let l = u.lattice
  sequester Halo(s), Async:
    u.exchange()
    within Accelerator:
      let
        v = u.view(Read)
        h = s.view(Read)
      var
        p = pair.view(WriteDiscard)
        a = staples.view(WriteDiscard)
        e = f.view(WriteDiscard)

      for mu in 0..<4:
        parallel for n in l.sites(Packed): a[n] = 0.0*v[n][mu]
        for nu in 0..<4:
          if nu != mu:
            parallel for n in l.sites(Packed):
              p[n] = v[n][nu]*v[n -> h.forward[nu]][mu]
            parallel for n in l.sites(Packed):
              a[n] += v[n -> h.forward[mu]][nu]*adj(value(p[n]))
            parallel for n in l.sites(Packed):
              p[n] = v[n -> h.backward[nu]][mu]*v[n -> h.side[mu, nu]][nu]
            parallel for n in l.sites(Packed):
              a[n] += adj(value(p[n]))*v[n -> h.backward[nu]][nu]
        parallel for n in l.sites(Packed):
          e[n][mu] = algebra(v[n][mu]*value(a[n]))

proc main() {.raises.} =
  let
    l = lattice()
    s = l.newStencil(Staples)
  var
    u = l.newGauge()
    f = l.newGauge()
    g = l.newGauge()
    pair = l.newField(Su3)
    staples = l.newField(Su3)
  sequester IO[Read](configuration() & ".lime"): u.read()

  bench("fused force"): force(f, u, s)
  bench("unfused force"): unfused(g, u, s, pair, staples)

  let reference = norm2(f)
  report("fused force", reference)
  report("unfused force", norm2(g))
  within Accelerator: g -= f
  let difference = norm2(g)
  report("squared force difference", difference)
  require(difference <= 1.0e-24*reference, "the gauge forces disagree")

remix.init()
try: main()
except: panic("the gauge field could not be read")
remix.finalize()
