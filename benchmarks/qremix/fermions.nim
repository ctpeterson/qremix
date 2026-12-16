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

template conjugateGradient*(
  x: untyped,
  r: untyped,
  p: untyped,
  ap: untyped,
  b: untyped;
  count: var int;
  operator: untyped
) {.untyped.} =
  ## Solve A x = b by conjugate gradients, starting from x = 0. The operator
  ## sets ap = A p, where A is hermitian and positive definite; r, p and ap
  ## are work fields. It stops once |r|² ≤ Tolerance² |b|², or after 5000
  ## steps, and count is the number of steps.
  block:
    var rho = 0.0
    within Accelerator:
      x = 0.0*b
      r.copyField(b)
      p.copyField(b)
      rho = norm2(r)
    let goal = Tolerance*Tolerance*rho
    count = 0
    while rho > goal and count < 5000:
      operator
      within Accelerator:
        let alpha = rho/innerProduct(p, ap).re
        x = x + alpha*p
        r = r - alpha*ap
        let remaining = norm2(r)
        p = r + (remaining/rho)*p
        rho = remaining
      inc count
