#[
file: benchmarks/qremix/staggered.nim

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

## Staggered fermions: the naive operator, the improved one with three-link
## hops, and an even-odd solver.

import qremix
import bench
import fermions
import gauge

const
  Mass = 0.1
  Naik = axialStencil(4, [1, 3])

proc hop(
  y: var Field[Color];
  hops: Field[Hops];
  x: Field[Color];
  s: Stencil[Near]
) =
  let l = x.lattice
  sequester Halo(s), Async:
    x.exchange()
    within Accelerator:
      let
        u = hops.view(Read)
        p = x.view(Read)
        h = s.view(Read)
      var q = y.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        var total = u[n][0]*p[n -> h.forward[0]] -
                    u[n][4]*p[n -> h.backward[0]]
        for mu in 1..<4:
          total = total + u[n][mu]*p[n -> h.forward[mu]] -
                  u[n][4 + mu]*p[n -> h.backward[mu]]
        q[n] = total

proc hop(
  y: var Field[Color];
  hops: Field[Hops],
  long: Field[Hops];
  x: Field[Color];
  s: Stencil[Naik]
) =
  ## With the three-link hops
  let l = x.lattice
  sequester Halo(s), Async:
    x.exchange()
    within Accelerator:
      let
        u = hops.view(Read)
        v = long.view(Read)
        p = x.view(Read)
        h = s.view(Read)
      var q = y.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        var total = u[n][0]*p[n -> h.forward[0, 1]] -
                    u[n][4]*p[n -> h.backward[0, 1]] +
                    v[n][0]*p[n -> h.forward[0, 3]] -
                    v[n][4]*p[n -> h.backward[0, 3]]
        for mu in 1..<4:
          total = total + u[n][mu]*p[n -> h.forward[mu, 1]] -
                  u[n][4 + mu]*p[n -> h.backward[mu, 1]] +
                  v[n][mu]*p[n -> h.forward[mu, 3]] -
                  v[n][4 + mu]*p[n -> h.backward[mu, 3]]
        q[n] = total

proc pattern(x: var Field[Color]) =
  ## Numbers that any library can make
  let l = x.lattice
  within Accelerator:
    var y = x.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let
        at = l.globalCoords(n, UnsetParity)
        k = at[0] + 3*at[1] + 5*at[2] + 7*at[3]
      for c in 0..<3:
        y[n][c] = makeComplex[D](0.1*float64((k + c) mod 11) - 0.5,
                             0.1*float64((k*k + 2*c) mod 13) - 0.6)

type StaggeredOperator = object
  t: ptr Field[Color]
  odd, even: ptr Field[Hops]
  fromEven, fromOdd: Stencil[Near]

proc apply(op: StaggeredOperator; ap: var Field[Color]; p: Field[Color]) =
  hop(op.t[], op.odd[], p, op.fromEven)
  hop(ap, op.even[], op.t[], op.fromOdd)
  within Accelerator: ap = (Mass*Mass)*p - ap

proc main() {.raises.} =
  let
    l = lattice()
    near = l.newStencil(Near)
    naik = l.newStencil(Naik)
  var
    u = l.newGauge()
    x = l.newField(Color)
    y = l.newField(Color)
  sequester IO[Read](configuration() & ".lime"): u.read()
  let
    links = newHops(u, 0.5, staggered = true)
    fat = newHops(u, 9.0/16.0, staggered = true)
    long = newHops(u, -1.0/48.0, length = 3, staggered = true)
  pattern(x)

  bench("staggered"): hop(y, links, x, near)
  report("staggered", norm2(y))

  bench("improved staggered"): hop(y, fat, long, x, naik)
  report("improved staggered", norm2(y))

  # (m² - D²) on even sites
  let
    half = l.newCheckerboardLattice()
    fromEven = half.newStencil(Even, Near)
    fromOdd = half.newStencil(Odd, Near)
  var
    even = half.newField(Hops)
    odd = half.newField(Hops)
    b = half.newField(Color)
  pickCheckerboard(Even, even, links)
  pickCheckerboard(Odd, odd, links)
  pickCheckerboard(Even, b, x)
  # Even like b, which pickCheckerboard has made even
  var
    solution = b.newLike()
    r = b.newLike()
    p = b.newLike()
    ap = b.newLike()
    t = half.newField(Color)
    iterations = 0
  t.setParity(Odd)
  let op = StaggeredOperator(
    t: addr t, odd: addr odd, even: addr even,
    fromEven: fromEven, fromOdd: fromOdd
  )
  bench("staggered solve"):
    iterations = conjugateGradient(solution, r, p, ap, b, op)
  report("staggered iterations", float64(iterations))
  report("staggered solve", norm2(solution))

remix.init()
try: main()
except: panic("the gauge field could not be read")
remix.finalize()
