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

type Pair = Vector[Color, 2]

# 1 ± γ times a link times a neighbour. Two of the four spins are enough to
# carry it through the link, and the first two of the result give the others.

func combine(a, b: Color; sign: static[int]): Color {.acceleratorInline.} =
  if sign > 0: a + b
  else: a - b

func project0(
  link: Su3; near: Spinor; sign: static[int]
): Pair {.acceleratorInline.} =
  typeof(result)(data: [
    link*(combine(near[0], timesI(near[3]), sign)),
    link*(combine(near[1], timesI(near[2]), sign))
  ])

func project1(
  link: Su3; near: Spinor; sign: static[int]
): Pair {.acceleratorInline.} =
  typeof(result)(data: [
    link*(combine(near[0], near[3], -sign)),
    link*(combine(near[1], near[2], sign))
  ])

func project2(
  link: Su3; near: Spinor; sign: static[int]
): Pair {.acceleratorInline.} =
  typeof(result)(data: [
    link*(combine(near[0], timesI(near[2]), sign)),
    link*(combine(near[1], timesI(near[3]), -sign))
  ])

func project3(
  link: Su3; near: Spinor; sign: static[int]
): Pair {.acceleratorInline.} =
  typeof(result)(data: [
    link*(combine(near[0], near[2], sign)),
    link*(combine(near[1], near[3], sign))
  ])

func add(top, pair: Pair): Pair {.acceleratorInline.} =
  typeof(result)(data: [top[0] + pair[0], top[1] + pair[1]])

proc hopping(
  q: var FieldView[Spinor, WriteDiscard];
  u: FieldView[Hops, Read];
  p: FieldView[Spinor, Read];
  h: StencilView[Near];
  n: Site;
  sign: static[int]
) {.acceleratorInline.} =
  var
    top = project3(u[n][3], p[n -> h.forward[3]], -sign)
    c = if sign > 0: -top[0] else: top[0]
    d = if sign > 0: -top[1] else: top[1]
  let p7 = project3(u[n][7], p[n -> h.backward[3]], sign)
  top = add(top, p7)
  c = combine(c, p7[0], sign)
  d = combine(d, p7[1], sign)
  let p0 = project0(u[n][0], p[n -> h.forward[0]], -sign)
  top = add(top, p0)
  c = combine(c, timesI(p0[1]), sign)
  d = combine(d, timesI(p0[0]), sign)
  let p4 = project0(u[n][4], p[n -> h.backward[0]], sign)
  top = add(top, p4)
  c = combine(c, timesI(p4[1]), -sign)
  d = combine(d, timesI(p4[0]), -sign)
  let p1 = project1(u[n][1], p[n -> h.forward[1]], -sign)
  top = add(top, p1)
  c = combine(c, p1[1], -sign)
  d = combine(d, p1[0], sign)
  let p5 = project1(u[n][5], p[n -> h.backward[1]], sign)
  top = add(top, p5)
  c = combine(c, p5[1], sign)
  d = combine(d, p5[0], -sign)
  let p2 = project2(u[n][2], p[n -> h.forward[2]], -sign)
  top = add(top, p2)
  c = combine(c, timesI(p2[0]), sign)
  d = combine(d, timesI(p2[1]), -sign)
  let p6 = project2(u[n][6], p[n -> h.backward[2]], sign)
  top = add(top, p6)
  c = combine(c, timesI(p6[0]), -sign)
  d = combine(d, timesI(p6[1]), sign)
  q[n][0] = top[0]
  q[n][1] = top[1]
  q[n][2] = c
  q[n][3] = d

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
    within Accelerator:
      let
        u = hops.view(Read)
        p = x.view(Read)
        h = s.view(Read)
      var q = y.view(WriteDiscard)

      if adjoint:
        parallel for n in l.sites(Packed):
          hopping(q, u, p, h, n, -1)
      else:
        parallel for n in l.sites(Packed):
          hopping(q, u, p, h, n, 1)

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

type WilsonOperator = object
  t, w: ptr Field[Spinor]
  odd, even: ptr Field[Hops]
  fromEven, fromOdd: Stencil[Near]

proc diagonalTerm(y: var Field[Spinor]; x: Field[Spinor]) =
  within Accelerator: y = Diagonal*x - (1.0/Diagonal)*y

proc apply(op: WilsonOperator; ap: var Field[Spinor]; p: Field[Spinor]) =
  hop(op.t[], op.odd[], p, op.fromEven)
  hop(op.w[], op.even[], op.t[], op.fromOdd)
  diagonalTerm(op.w[], p)
  hop(op.t[], op.odd[], op.w[], op.fromEven, adjoint = true)
  hop(ap, op.even[], op.t[], op.fromOdd, adjoint = true)
  diagonalTerm(ap, op.w[])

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
  let op = WilsonOperator(
    t: addr t, w: addr w, odd: addr odd, even: addr even,
    fromEven: fromEven, fromOdd: fromOdd
  )
  bench("wilson solve"):
    iterations = conjugateGradient(solution, r, p, ap, b, op)
  report("wilson iterations", float64(iterations))

remix.init()
try: main()
except: panic("the gauge field could not be read")
remix.finalize()
