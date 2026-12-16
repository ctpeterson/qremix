#[
file: benchmarks/qremix/wilson.nim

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

## Wilson fermions and an even-odd solver.
##
## The spin projections are those of Grid (https://github.com/paboyle/Grid).
## See ATTRIBUTION.md.

import qremix
import bench
import fermions
import gauge

const
  Mass = 0.1
  Diagonal = 4.0 + Mass

type Spinor = SpinorSite[D, 4]

func `+`[T; N: static[int]](
  v: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} = v

# 1 ± γ times a link times a neighbour. Two of the four spins are enough to
# carry it through the link, and the first two of the result give the others.

template project0(a, b, plus, link, x: untyped) {.untyped.} =
  let
    near = x
    a = link*plus(near[0], timesI(near[3]))
    b = link*plus(near[1], timesI(near[2]))

template project1(a, b, plus, minus, link, x: untyped) {.untyped.} =
  let
    near = x
    a = link*minus(near[0], near[3])
    b = link*plus(near[1], near[2])

template project2(a, b, plus, minus, link, x: untyped) {.untyped.} =
  let
    near = x
    a = link*plus(near[0], timesI(near[2]))
    b = link*minus(near[1], timesI(near[3]))

template project3(a, b, plus, link, x: untyped) {.untyped.} =
  let
    near = x
    a = link*plus(near[0], near[2])
    b = link*plus(near[1], near[3])

template hopping(plus, minus: untyped) {.untyped.} =
  within Accelerator:
    let
      u = hops.view(Read)
      p = x.view(Read)
      h = s.view(Read)
    var q = y.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      project3(a3, b3, minus, u[n][3], p[n -> h.forward[3]])
      var
        t0 = a3
        t1 = b3
        t2 = minus(a3)
        t3 = minus(b3)

      template add(a, b, c, d: untyped) {.untyped.} =
        t0 = t0 + a
        t1 = t1 + b
        t2 = c
        t3 = d

      project3(a7, b7, plus, u[n][7], p[n -> h.backward[3]])
      add(a7, b7, plus(t2, a7), plus(t3, b7))
      project0(a0, b0, minus, u[n][0], p[n -> h.forward[0]])
      add(a0, b0, plus(t2, timesI(b0)), plus(t3, timesI(a0)))
      project0(a4, b4, plus, u[n][4], p[n -> h.backward[0]])
      add(a4, b4, minus(t2, timesI(b4)), minus(t3, timesI(a4)))
      project1(a1, b1, minus, plus, u[n][1], p[n -> h.forward[1]])
      add(a1, b1, minus(t2, b1), plus(t3, a1))
      project1(a5, b5, plus, minus, u[n][5], p[n -> h.backward[1]])
      add(a5, b5, plus(t2, b5), minus(t3, a5))
      project2(a2, b2, minus, plus, u[n][2], p[n -> h.forward[2]])
      add(a2, b2, plus(t2, timesI(a2)), minus(t3, timesI(b2)))
      project2(a6, b6, plus, minus, u[n][6], p[n -> h.backward[2]])
      add(a6, b6, minus(t2, timesI(a6)), plus(t3, timesI(b6)))
      q[n][0] = t0
      q[n][1] = t1
      q[n][2] = t2
      q[n][3] = t3

proc hop(
  y: var Field[Spinor];
  hops: Field[Hops];
  x: Field[Spinor];
  s: Stencil[Near];
  adjoint = false
) =
  ## The hopping term of the Wilson operator, or its adjoint
  let l = x.lattice
  sequester Halo(s), Async:
    x.exchange()
    if adjoint: hopping(`-`, `+`)
    else: hopping(`+`, `-`)

proc pattern(x: var Field[Spinor]; spin: int) =
  ## Numbers that any library can make, at one spin
  let l = x.lattice
  within Accelerator:
    var y = x.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let
        at = l.globalCoords(n, UnsetParity)
        k = at[0] + 3*at[1] + 5*at[2] + 7*at[3]
      for s in 0..<4:
        for c in 0..<3:
          let size = if s == spin: 1.0 else: 0.0
          y[n][s][c] = makeComplex[D](
            size*(0.1*float64((k + c) mod 11) - 0.5),
            size*(0.1*float64((k*k + 2*c) mod 13) - 0.6)
          )

proc main() {.raises.} =
  let
    l = lattice()
    near = l.newStencil(Near)
  var
    u = l.newGauge()
    x = l.newField(Spinor)
    y = l.newField(Spinor)
    total = 0.0
  sequester IO[Read](configuration() & ".lime"): u.read()
  let links = newHops(u, 0.5)

  pattern(x, 0)
  bench("wilson"):
    hop(y, links, x, near)
    within Accelerator: y = Diagonal*x - y

  # The sum over the spins of the source is the same for any γ matrices.
  for spin in 0..<4:
    pattern(x, spin)
    hop(y, links, x, near)
    within Accelerator: y = Diagonal*x - y
    total += norm2(y)
  report("wilson", total)

  # M†M on even sites, where M is the Schur complement
  let
    half = l.newCheckerboardLattice()
    fromEven = half.newStencil(Even, Near)
    fromOdd = half.newStencil(Odd, Near)
  var
    even = half.newField(Hops)
    odd = half.newField(Hops)
    b = half.newField(Spinor)
  pickCheckerboard(Even, even, links)
  pickCheckerboard(Odd, odd, links)
  pickCheckerboard(Even, b, x)
  # Even like b, which pickCheckerboard has made even
  var
    solution = b.newLike()
    r = b.newLike()
    p = b.newLike()
    ap = b.newLike()
    w = b.newLike()
    t = half.newField(Spinor)
    iterations = 0
  t.setParity(Odd)
  bench("wilson solve"):
    conjugateGradient(solution, r, p, ap, b, iterations):
      hop(t, odd, p, fromEven)
      hop(w, even, t, fromOdd)
      within Accelerator: w = Diagonal*p - (1.0/Diagonal)*w
      hop(t, odd, w, fromEven, adjoint = true)
      hop(ap, even, t, fromOdd, adjoint = true)
      within Accelerator: ap = Diagonal*w - (1.0/Diagonal)*ap
  report("wilson iterations", float64(iterations))

remix.init()
try: main()
except: panic("the gauge field could not be read")
remix.finalize()
