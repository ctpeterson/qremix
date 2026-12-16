#[
file: benchmarks/qremix/fermions.nim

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

## What the fermion benchmarks share.

import qremix
import gauge

const
  Near* = axialStencil(4)
  Tolerance* = 1.0e-8 ## Of the solvers, relative to the source

type
  Color* = Vector[Complex[D], nc]
  Hops* = Vector[Su3, 8] ## The links to the neighbours, forward and backward

func sign(x: Coordinates; mu: int): float64 {.acceleratorInline.} =
  ## The staggered sign of direction mu
  var total = 0
  for nu in 0..<mu: total += x[nu]
  1.0 - 2.0*float64(total mod 2)

proc newHops*(
  u: Gauge;
  scale: float64;
  length = 1;
  staggered = false
): Field[Hops] =
  ## Straight lines of links, at the sites that they bring neighbours to.
  ## Entry mu at n is scale times the line of length links from n along mu,
  ## and entry 4 + mu is scale times the adjoint of the line that ends at n.
  ## With staggered, both carry the staggered sign of direction mu at n.
  let l = u.lattice
  result = l.newField(Hops)
  for mu in 0..<4:
    var
      link = l.newField(Su3)
      line = l.newField(Su3)
    within Accelerator:
      let x = u.view(Read)
      var y = link.view(WriteDiscard)

      parallel for n in l.sites(Packed): y[n] = x[n][mu]

    # line(n) = U(n) U(n + mu) ... U(n + (length - 1) mu)
    line.copyField(link)
    for i in 2..length:
      let shifted = Cshift(line, mu, 1)
      within Accelerator: line = link*shifted

    let behind = Cshift(line, mu, -length)
    within Accelerator:
      let
        x = line.view(Read)
        y = behind.view(Read)
      var z = result.view(WriteDiscard)

      parallel for n in l.sites(Dense):
        var a = scale
        if staggered: a = a*sign(l.globalCoords(n, UnsetParity), mu)
        z[n][mu] = a*x[n]
        z[n][4 + mu] = a*adj(y[n])

proc conjugateGradient*[F: LinearField; O: FieldOperator[F]](
  x, r, p, ap: var F;
  b: F;
  operator: O
): int =
  ## Hestenes and Stiefel, J. Res. NBS 49 (1952), 409–436.
  var rho = 0.0
  scaled(x, 0.0, b)
  copyField(r, b)
  copyField(p, b)
  rho = norm2(r)
  let goal = Tolerance*Tolerance*rho
  result = 0
  while rho > goal and result < 5000:
    apply(operator, ap, p)
    let alpha = rho/realInner(p, ap)
    addScaled(x, alpha, p)
    subtractScaled(r, alpha, ap)
    let remaining = norm2(r)
    scaleAdd(p, remaining/rho, r)
    rho = remaining
    inc result
