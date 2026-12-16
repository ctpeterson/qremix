#[
file: benchmarks/qremix/scalar.nim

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

## The φ⁴ theory on four dimensions.

import qremix
import bench

const
  MassSquared = 0.5
  Lambda = 1.0
  Near = axialStencil(4)

# At a site

func density(
  x: FieldView[Real[D], Read];
  h: StencilView[Near];
  n: Site
): Real[D] {.acceleratorInline.} =
  ## Of the action
  block:
    let
      here = x[n]
      square = here*here
    (0.5*MassSquared + 4.0)*square + (Lambda/24.0)*square*square -
      here*(x[n -> h.forward[0]] + x[n -> h.forward[1]] +
            x[n -> h.forward[2]] + x[n -> h.forward[3]])

func forceAt(
  x: FieldView[Real[D], Read];
  h: StencilView[Near];
  n: Site
): Real[D] {.acceleratorInline.} =
  block:
    let here = x[n]
    (MassSquared + 8.0)*here + (Lambda/6.0)*here*here*here -
      x[n -> h.forward[0]] - x[n -> h.forward[1]] -
      x[n -> h.forward[2]] - x[n -> h.forward[3]] -
      x[n -> h.backward[0]] - x[n -> h.backward[1]] -
      x[n -> h.backward[2]] - x[n -> h.backward[3]]

# Of whole fields

proc action(phi: Field[Real[D]]; s: Stencil[Near]): float64 =
  let l = phi.lattice
  sequester Halo(s), Async:
    phi.exchange()
    within Accelerator:
      let
        x = phi.view(Read)
        h = s.view(Read)

      result.reduce for n in l.sites(Packed): return density(x, h, n)

proc energy(phi, p: Field[Real[D]]; s: Stencil[Near]): float64 =
  let l = phi.lattice
  sequester Halo(s), Async:
    phi.exchange()
    within Accelerator:
      let
        x = phi.view(Read)
        m = p.view(Read)
        h = s.view(Read)

      result.reduce for n in l.sites(Packed):
        return 0.5*m[n]*m[n] + density(x, h, n)

proc force(f: var Field[Real[D]]; phi: Field[Real[D]]; s: Stencil[Near]) =
  let l = phi.lattice
  sequester Halo(s), Async:
    phi.exchange()
    within Accelerator:
      let
        x = phi.view(Read)
        h = s.view(Read)
      var y = f.view(WriteDiscard)

      parallel for n in l.sites(Packed): y[n] = forceAt(x, h, n)

proc kick(
  p: var Field[Real[D]];
  time: float64;
  phi: Field[Real[D]];
  s: Stencil[Near]
) =
  let l = phi.lattice
  sequester Halo(s), Async:
    phi.exchange()
    within Accelerator:
      let
        x = phi.view(Read)
        h = s.view(Read)
      var m = p.view(Write)

      parallel for n in l.sites(Packed): m[n] -= time*forceAt(x, h, n)

proc trajectory(
  phi: var Field[Real[D]],
  p: var Field[Real[D]];
  start: Field[Real[D]],
  momentum: Field[Real[D]];
  s: Stencil[Near]
): float64 =
  ## The change of energy in ten leapfrog steps
  let time = 0.05
  within Accelerator:
    phi.copyField(start)
    p.copyField(momentum)
  let before = energy(phi, p, s)
  kick(p, 0.5*time, phi, s)
  for i in 1..10:
    within Accelerator: phi += time*p
    kick(p, (if i < 10: time else: 0.5*time), phi, s)
  energy(phi, p, s) - before

proc main() =
  let
    l = lattice()
    s = l.newStencil(Near)
  var
    start = l.newField(Real[D])
    momentum = l.newField(Real[D])
    phi = l.newField(Real[D])
    p = l.newField(Real[D])
    f = l.newField(Real[D])
    number = 0.0

  # Numbers that any library can make
  within Accelerator:
    var
      x = start.view(WriteDiscard)
      y = momentum.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let
        at = l.globalCoords(n, UnsetParity)
        k = at[0] + 3*at[1] + 5*at[2] + 7*at[3]
      x[n] = makeReal[D](0.1*float64(k mod 11) - 0.5)
      y[n] = makeReal[D](0.1*float64(k*k mod 13) - 0.6)

  bench("scalar action"): number = action(start, s)
  report("scalar action", number)
  bench("scalar force"): force(f, start, s)
  report("scalar force", norm2(f))
  bench("scalar trajectory"): number = trajectory(phi, p, start, momentum, s)
  report("scalar trajectory", number)

remix.init()
main()
remix.finalize()
