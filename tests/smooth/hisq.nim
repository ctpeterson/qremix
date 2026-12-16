#[
file: tests/smooth/hisq.nim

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

## The pieces of an action for staggered quarks on smeared links, as smooth
## procedures: the Lüscher–Weisz gauge action, the two fat-7 levels and the
## unitarization of HISQ smearing without its Naik term, and the action of a
## pseudofermion. Their tangents and cotangents are those of the links as
## complex matrices, paired by Re tr(a† b) and summed over links.

import qremix

const
  Plaquettes = 5.0/3.0 ## The weights of the loops of the gauge action
  Rects = -1.0/12.0
  Polar = 12 ## Newton steps of the unitarization

type
  Su3* = Matrix[Complex[D], nc]
  Gauge* = Field[Vector[Su3, 4]]
  Links* = Field[Su3]
  Color* = Vector[Complex[D], nc]
  Fermion* = Field[Color]

type
  Fat7* = object
    ## Coefficients of a fat-7 level, for links without staggered signs
    one*, three*, five*, seven*, lepage*: float64

# The levels of HISQ smearing are values of Fat7, so they follow it.
const
  First* = Fat7(one: 1.0/8.0, three: 1.0/16.0, five: 1.0/64.0,
                seven: 1.0/384.0, lepage: 0.0)
    ## The first level of HISQ smearing
  Second* = Fat7(one: 7.0/8.0, three: 1.0/16.0, five: 1.0/64.0,
                 seven: 1.0/384.0, lepage: -1.0/8.0)
    ## The second, after unitarization, with no Naik term. The one-link
    ## coefficient is (1 + 3·2)/8, so that unit links stay unit links.

func shifted(dims, mu, a, nu, b: int): seq[int] =
  result = newSeq[int](dims)
  result[mu] = a
  result[nu] = b

func rectangleStencil*(dims: int): StencilPattern =
  ## loop[mu, nu, a, b] is a steps along mu and b along nu, for mu != nu,
  ## a from -1 to 2 and b from -2 to 2: what the loops of the Lüscher–Weisz
  ## action that pass through a link along mu need
  stencilPattern:
    for mu in 0..<dims:
      for nu in 0..<dims:
        if mu != nu:
          for a in [-1, 0, 1, 2]:
            for b in [-2, -1, 0, 1, 2]:
              if a != 0 or b != 0:
                loop[mu, nu, a, b]: shifted(dims, mu, a, nu, b)

# The patterns are computed at compile time by rectangleStencil and the
# library, so they, and the type whose fields they parametrize, follow it.
const
  Staples* = stapleStencil(4)
  Near* = axialStencil(4)
  Rectangles* = rectangleStencil(4)

type
  Stencils* = object
    ## The stencils of the action, made once for a lattice
    staples*: Stencil[Staples]
    near*: Stencil[Near]
    rectangles*: Stencil[Rectangles]

proc newStencils*(l: Lattice[RemixLanes]): Stencils =
  Stencils(staples: l.newStencil(Staples), near: l.newStencil(Near),
           rectangles: l.newStencil(Rectangles))

proc newGauge*(l: Lattice[RemixLanes]): Gauge = l.newField(Vector[Su3, 4])

func algebra*(m: Su3): Su3 {.acceleratorInline.} =
  ## The traceless antihermitian part
  let a = 0.5*(m - adj(m))
  a + (-1.0/3.0)*trace(a)

func exponential*(x: Su3): Su3 {.acceleratorInline.} =
  ## exp(x) of a traceless 3×3 matrix, from x³ = t x + d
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

func inverse*(w: Su3): Su3 {.acceleratorInline.} =
  ## The inverse of a 3×3 matrix, by the Cayley–Hamilton theorem
  let
    w2 = w*w
    t1 = trace(w)
    t2 = trace(w2)
    det = (1.0/6.0)*(t1*t1*t1 - 3.0*t1*t2 + 2.0*trace(w2*w))
  (conj(det)/norm2(det))*(w2 - t1*w + 0.5*(t1*t1 - t2))

func polarStep(w: Su3): Su3 {.acceleratorInline.} = 0.5*(w + adj(inverse(w)))

func polar(w: Su3): Su3 {.acceleratorInline.} =
  ## The unitary factor of w, by Newton's iteration
  var x = w
  for k in 0..<Polar: x = polarStep(x)
  x

func polarTangent(w, dw: Su3): Su3 {.acceleratorInline.} =
  var
    x = w
    dx = dw
  for k in 0..<Polar:
    let a = adj(inverse(x))
    dx = 0.5*(dx - a*adj(dx)*a)
    x = 0.5*(x + a)
  dx

func polarCotangent(w, sigma: Su3): Su3 {.acceleratorInline.} =
  ## Each step dx -> (dx - a dx† a)/2 is its own adjoint, so the cotangent
  ## goes back through the steps, which are computed again
  var g = sigma
  for i in 0..<Polar:
    var x = w
    for k in 0..<(Polar - 1 - i): x = polarStep(x)
    let a = adj(inverse(x))
    g = 0.5*(g - a*adj(g)*a)
  g

func outer(a, b: Color; zero: Su3): Su3 {.acceleratorInline.} =
  ## a b†, a matrix of the type of zero
  result = zero
  for i in 0..<3:
    for j in 0..<3: result[i, j] = a[i]*conj(b[j])

func at(
  v: FieldView[Vector[Su3, 4], Read];
  s: StencilView[Rectangles];
  n: Site;
  mu, nu, a, b, dir: int
): Su3 {.acceleratorInline.} =
  v[n -> s.loop[mu, nu, a, b]][dir]

proc gaugeAction(
  g: var Gauge;
  u: Gauge;
  beta: float64;
  h: Stencil[Rectangles]
): float64 =
  ## The Lüscher–Weisz action, and in g its gradient: G_mu(x) is -beta/3
  ## times the adjoint of the weighted sum of what follows U_mu(x) in the
  ## loops through it
  let
    l = u.lattice
    scale = -beta/3.0
    loops = float64(l.globalSites)*(6.0*Plaquettes + 12.0*Rects)
  var traces = 0.0
  sequester Halo(h), Async:
    u.exchange()
    within Accelerator:
      let
        v = u.view(Read)
        s = h.view(Read)
      var e = g.view(WriteDiscard)

      traces.reduce for n in l.sites(Packed):
        var total = 0.0*redot(v[n][0], v[n][0])
        for mu in 0..<4:
          let x = v[n][mu]
          var
            plaquettes = 0.0*x
            rectangles = 0.0*x
          for nu in 0..<4:
            if nu != mu:
              let
                y = v[n][nu]
                up = at(v, s, n, mu, nu, 1, 0, nu)*
                     adj(y*at(v, s, n, mu, nu, 0, 1, mu))
                down = adj(at(v, s, n, mu, nu, 0, -1, mu)*
                     at(v, s, n, mu, nu, 1, -1, nu))*
                     at(v, s, n, mu, nu, 0, -1, nu)
                r1 = at(v, s, n, mu, nu, 1, 0, mu)*
                     at(v, s, n, mu, nu, 2, 0, nu)*
                     adj(y*at(v, s, n, mu, nu, 0, 1, mu)*
                     at(v, s, n, mu, nu, 1, 1, mu))
                r2 = at(v, s, n, mu, nu, 1, 0, nu)*
                     adj(at(v, s, n, mu, nu, -1, 0, nu)*
                     at(v, s, n, mu, nu, -1, 1, mu)*
                     at(v, s, n, mu, nu, 0, 1, mu))*
                     at(v, s, n, mu, nu, -1, 0, mu)
                r3 = at(v, s, n, mu, nu, 1, 0, mu)*
                     adj(at(v, s, n, mu, nu, 0, -1, mu)*
                     at(v, s, n, mu, nu, 1, -1, mu)*
                     at(v, s, n, mu, nu, 2, -1, nu))*
                     at(v, s, n, mu, nu, 0, -1, nu)
                r4 = adj(at(v, s, n, mu, nu, -1, -1, mu)*
                     at(v, s, n, mu, nu, 0, -1, mu)*
                     at(v, s, n, mu, nu, 1, -1, nu))*
                     at(v, s, n, mu, nu, -1, -1, nu)*
                     at(v, s, n, mu, nu, -1, 0, mu)
                r5 = at(v, s, n, mu, nu, 1, 0, nu)*
                     at(v, s, n, mu, nu, 1, 1, nu)*
                     adj(y*at(v, s, n, mu, nu, 0, 1, nu)*
                     at(v, s, n, mu, nu, 0, 2, mu))
                r6 = adj(at(v, s, n, mu, nu, 0, -2, mu)*
                     at(v, s, n, mu, nu, 1, -2, nu)*
                     at(v, s, n, mu, nu, 1, -1, nu))*
                     at(v, s, n, mu, nu, 0, -2, nu)*
                     at(v, s, n, mu, nu, 0, -1, nu)
              plaquettes = plaquettes + up + down
              rectangles = rectangles + r1 + r2 + r3 + r4 + r5 + r6
              if mu < nu: total = total + Plaquettes*redot(x, adj(up))
              total = total + Rects*redot(x, adj(r1))
          e[n][mu] = scale*adj(Plaquettes*plaquettes + Rects*rectangles)
        return total
  beta*loops + scale*traces

proc luscherWeisz*(
  u: Gauge;
  beta {.fixed.}: float64;
  h: Stencil[Rectangles]
): float64 {.smooth.} =
  ## beta times the sum over plaquettes P and 2×1 rectangles R of
  ## 5/3 (1 - Re tr P/3) - 1/12 (1 - Re tr R/3)
  var gradient = newGauge(u.lattice)
  result = gaugeAction(gradient, u, beta, h)
  within Accelerator: tangent = innerProduct(gradient, u.tangent).re
  cotangent = proc (sigma: float64) =
    within Accelerator: u.cotangent += sigma*gradient

proc component(u: Gauge; mu: int): Links =
  let l = u.lattice
  result = l.newField(Su3)
  within Accelerator:
    let v = u.view(Read)
    var y = result.view(WriteDiscard)

    parallel for n in l.sites(Packed): y[n] = v[n][mu]

proc addTo(g: var Gauge; mu: int; a: float64; y: Links) =
  ## g_mu += a y
  let l = g.lattice
  within Accelerator:
    let x = y.view(Read)
    var z = g.view(Write)

    parallel for n in l.sites(Packed): z[n][mu] = value(z[n][mu]) + a*x[n]

proc staple(y: Links; u: Gauge; mu, nu: int; h: Stencil[Staples]): Links =
  ## S(y)(x) = U_nu(x) y(x+nu) U_nu(x+mu)† +
  ## U_nu(x-nu)† y(x-nu) U_nu(x-nu+mu), linear in y and its own adjoint
  let l = u.lattice
  result = l.newField(Su3)
  sequester Halo(h), Async:
    u.exchange()
    y.exchange()
    within Accelerator:
      let
        a = u.view(Read)
        b = y.view(Read)
        s = h.view(Read)
      var c = result.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        c[n] = a[n][nu]*b[n -> s.forward[nu]]*adj(a[n -> s.forward[mu]][nu]) +
               adj(a[n -> s.backward[nu]][nu])*b[n -> s.backward[nu]]*
                 a[n -> s.side[mu, nu]][nu]

proc stapleTangent(
  y: Links,
  dy: Links;
  u: Gauge,
  du: Gauge;
  mu: int,
  nu: int;
  h: Stencil[Staples]
): Links =
  ## The tangent of S(y) along dy and du
  let l = u.lattice
  result = l.newField(Su3)
  sequester Halo(h), Async:
    u.exchange(du)
    y.exchange(dy)
    within Accelerator:
      let
        a = u.view(Read)
        da = du.view(Read)
        b = y.view(Read)
        db = dy.view(Read)
        s = h.view(Read)
      var c = result.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        let
          left = a[n][nu]
          dleft = da[n][nu]
          right = a[n -> s.forward[mu]][nu]
          dright = da[n -> s.forward[mu]][nu]
          top = b[n -> s.forward[nu]]
          dtop = db[n -> s.forward[nu]]
          below = a[n -> s.backward[nu]][nu]
          dbelow = da[n -> s.backward[nu]][nu]
          corner = a[n -> s.side[mu, nu]][nu]
          dcorner = da[n -> s.side[mu, nu]][nu]
          bottom = b[n -> s.backward[nu]]
          dbottom = db[n -> s.backward[nu]]
        c[n] = dleft*top*adj(right) + left*dtop*adj(right) +
               left*top*adj(dright) + adj(dbelow)*bottom*corner +
               adj(below)*dbottom*corner + adj(below)*bottom*dcorner

proc arm(
  g: var Gauge;
  sigma: Links,
  y: Links;
  u: Gauge;
  mu: int,
  nu: int;
  h: Stencil[Staples]
) =
  ## Adds to g_nu the cotangent of the links along nu that S(y) is made
  ## with, where sigma is the cotangent of S(y)
  let l = u.lattice
  sequester Halo(h), Async:
    u.exchange()
    y.exchange(sigma)
    within Accelerator:
      let
        a = u.view(Read)
        b = y.view(Read)
        c = sigma.view(Read)
        s = h.view(Read)
      var z = g.view(Write)

      parallel for n in l.sites(Packed):
        let
          ahead = a[n -> s.forward[mu]][nu]
          behind = a[n -> s.backward[mu]][nu]
        z[n][nu] = value(z[n][nu]) +
                   c[n]*ahead*adj(b[n -> s.forward[nu]]) +
                   adj(c[n -> s.backward[mu]])*behind*b[n -> s.side[nu, mu]] +
                   b[n]*ahead*adj(c[n -> s.forward[nu]]) +
                   adj(b[n -> s.backward[mu]])*behind*c[n -> s.side[nu, mu]]

proc fat7Value(u: Gauge; c: Fat7; h: Stencil[Staples]): Gauge =
  ## The Lepage term is a staple of a staple in the same direction, which
  ## also retraces the link once for each of the six sides
  let
    l = u.lattice
    (c1, c3, c5, c7, cl) =
      (c.one - 6.0*c.lepage, c.three, c.five, c.seven, c.lepage)
  result = zeroOf(u)
  for mu in 0..<4:
    let link = component(u, mu)
    var total = l.newField(Su3)
    within Accelerator: total = c1*link
    for nu in 0..<4:
      if nu == mu: continue
      let s1 = staple(link, u, mu, nu, h)
      within Accelerator: total += c3*s1
      if cl != 0.0:
        let lepage = staple(s1, u, mu, nu, h)
        within Accelerator: total += cl*lepage
      for rho in 0..<4:
        if rho == mu or rho == nu: continue
        let
          s2 = staple(s1, u, mu, rho, h)
          s3 = staple(s2, u, mu, 6 - mu - nu - rho, h)
        within Accelerator: total += c5*s2 + c7*s3
    addTo(result, mu, 1.0, total)

proc fat7Tangent(u, du: Gauge; c: Fat7; h: Stencil[Staples]): Gauge =
  let
    l = u.lattice
    (c1, c3, c5, c7, cl) =
      (c.one - 6.0*c.lepage, c.three, c.five, c.seven, c.lepage)
  result = zeroOf(u)
  for mu in 0..<4:
    let
      link = component(u, mu)
      dlink = component(du, mu)
    var total = l.newField(Su3)
    within Accelerator: total = c1*dlink
    for nu in 0..<4:
      if nu == mu: continue
      let
        s1 = staple(link, u, mu, nu, h)
        d1 = stapleTangent(link, dlink, u, du, mu, nu, h)
      within Accelerator: total += c3*d1
      if cl != 0.0:
        let lepage = stapleTangent(s1, d1, u, du, mu, nu, h)
        within Accelerator: total += cl*lepage
      for rho in 0..<4:
        if rho == mu or rho == nu: continue
        let
          tau = 6 - mu - nu - rho
          s2 = staple(s1, u, mu, rho, h)
          d2 = stapleTangent(s1, d1, u, du, mu, rho, h)
          d3 = stapleTangent(s2, d2, u, du, mu, tau, h)
        within Accelerator: total += c5*d2 + c7*d3
    addTo(result, mu, 1.0, total)

proc fat7Cotangent(u, sigma: Gauge; c: Fat7; h: Stencil[Staples]): Gauge =
  ## Back through the staples of each link: the cotangent of a staple of y
  ## is the staple of the cotangent, and `arm` adds those of its sides
  let
    l = u.lattice
    (c1, c3, c5, c7, cl) =
      (c.one - 6.0*c.lepage, c.three, c.five, c.seven, c.lepage)
  result = zeroOf(u)
  for mu in 0..<4:
    let
      link = component(u, mu)
      back = component(sigma, mu)
    addTo(result, mu, c1, back)
    for nu in 0..<4:
      if nu == mu: continue
      let s1 = staple(link, u, mu, nu, h)
      var g1 = l.newField(Su3)
      within Accelerator: g1 = c3*back
      if cl != 0.0:
        let lepage = staple(back, u, mu, nu, h)
        var scaled = l.newField(Su3)
        within Accelerator:
          g1 += cl*lepage
          scaled = cl*back
        arm(result, scaled, s1, u, mu, nu, h)
      for rho in 0..<4:
        if rho == mu or rho == nu: continue
        let
          tau = 6 - mu - nu - rho
          s2 = staple(s1, u, mu, rho, h)
          turned = staple(back, u, mu, tau, h)
        var
          scaled = l.newField(Su3)
          g2 = l.newField(Su3)
        within Accelerator:
          scaled = c7*back
          g2 = c5*back + c7*turned
        arm(result, scaled, s2, u, mu, tau, h)
        let lower = staple(g2, u, mu, rho, h)
        within Accelerator: g1 += lower
        arm(result, g2, s1, u, mu, rho, h)
      let lower = staple(g1, u, mu, nu, h)
      addTo(result, mu, 1.0, lower)
      arm(result, g1, link, u, mu, nu, h)

proc fat7*(u: Gauge; c: Fat7; h: Stencil[Staples]): Gauge {.smooth.} =
  ## c.one U + c.three (3-staples) + c.five (5-staples) + c.seven (7-staples)
  ## + c.lepage (Lepage staples), along each direction
  result = fat7Value(u, c, h)
  tangent = fat7Tangent(u, u.tangent, c, h)
  cotangent = proc (sigma: Gauge) =
    let g = fat7Cotangent(u, sigma, c, h)
    within Accelerator: u.cotangent += g

proc unitarized(v: Gauge): Gauge =
  let l = v.lattice
  result = newGauge(l)
  within Accelerator:
    let a = v.view(Read)
    var z = result.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = polar(a[n][mu])

proc unitarizedTangent(v, dv: Gauge): Gauge =
  let l = v.lattice
  result = newGauge(l)
  within Accelerator:
    let
      a = v.view(Read)
      b = dv.view(Read)
    var z = result.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = polarTangent(a[n][mu], b[n][mu])

proc unitarizedCotangent(v, sigma: Gauge): Gauge =
  let l = v.lattice
  result = newGauge(l)
  within Accelerator:
    let
      a = v.view(Read)
      b = sigma.view(Read)
    var z = result.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = polarCotangent(a[n][mu], b[n][mu])

proc unitarize*(v: Gauge): Gauge {.smooth.} =
  ## V (V† V)^(-1/2) on each link
  result = unitarized(v)
  tangent = unitarizedTangent(v, v.tangent)
  cotangent = proc (sigma: Gauge) =
    let g = unitarizedCotangent(v, sigma)
    within Accelerator: v.cotangent += g

proc hisq*(u: Gauge; h: Stencil[Staples]): Gauge {.smooth.} =
  ## HISQ smearing without the Naik term. Its rules are derived.
  let
    v = fat7(u, First, h)
    w = unitarize(v)
  result = fat7(w, Second, h)

func sign(x: Coordinates; mu: int): float64 =
  ## The staggered sign of direction mu
  var total = 0
  for nu in 0..<mu: total += x[nu]
  1.0 - 2.0*float64(total mod 2)

proc phased*(u: Gauge): Gauge =
  ## The links times their staggered signs, which are their own inverses
  let l = u.lattice
  result = newGauge(l)
  within Accelerator:
    let a = u.view(Read)
    var z = result.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let x = l.globalCoords(n, UnsetParity)
      for mu in 0..<4: z[n][mu] = sign(x, mu)*a[n][mu]

proc hop(y: var Fermion; p: Gauge; x: Fermion; h: Stencil[Near]) =
  ## y = D x = sum over mu of (p_mu(n) x(n+mu) - p_mu(n-mu)† x(n-mu))/2
  let l = x.lattice
  sequester Halo(h), Async:
    p.exchange()
    x.exchange()
    within Accelerator:
      let
        a = p.view(Read)
        b = x.view(Read)
        s = h.view(Read)
      var c = y.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        var total = 0.0*b[n]
        for mu in 0..<4:
          total = total + a[n][mu]*b[n -> s.forward[mu]] -
                  adj(a[n -> s.backward[mu]][mu])*b[n -> s.backward[mu]]
        c[n] = 0.5*total

proc dirac(
  y: var Fermion;
  p: Gauge;
  x: Fermion;
  mass: float64;
  h: Stencil[Near]
) =
  ## y = M x = (mass + D) x
  hop(y, p, x, h)
  within Accelerator: y = mass*x + y

proc solve(p: Gauge; phi: Fermion; mass: float64; h: Stencil[Near]): Fermion =
  ## (M† M)^-1 phi, where M† M = mass² - D², by conjugate gradients
  let l = phi.lattice
  var
    r = l.newField(Color)
    q = l.newField(Color)
    aq = l.newField(Color)
    t = l.newField(Color)
    rho = 0.0
    count = 0
  result = l.newField(Color)
  within Accelerator:
    result = 0.0*phi
    r.copyField(phi)
    q.copyField(phi)
    rho = norm2(r)

  # iterate until the residual is 1e-12 of the source in norm
  let goal = 1.0e-24*rho
  while rho > goal and count < 5000:
    hop(t, p, q, h)
    hop(aq, p, t, h)
    within Accelerator:
      aq = (mass*mass)*q - aq
      let alpha = rho/innerProduct(q, aq).re
      result = result + alpha*q
      r = r - alpha*aq
      let remaining = norm2(r)
      q = r + (remaining/rho)*q
      rho = remaining
    inc count

proc fermionForce(
  p: Gauge;
  y: Fermion,
  chi: Fermion;
  sigma: float64;
  h: Stencil[Near]
): Gauge =
  ## The cotangent of the signed links: -sigma (y(n) chi(n+mu)† -
  ## chi(n) y(n+mu)†)
  let
    l = p.lattice
    scale = -sigma
  result = newGauge(l)
  sequester Halo(h), Async:
    y.exchange(chi)
    within Accelerator:
      let
        a = y.view(Read)
        b = chi.view(Read)
        w = p.view(Read)
        s = h.view(Read)
      var e = result.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        let zero = 0.0*w[n][0]
        for mu in 0..<4:
          let
            here = value(a[n])
            there = value(a[n -> s.forward[mu]])
            source = value(b[n])
            next = value(b[n -> s.forward[mu]])
          e[n][mu] = scale*(outer(here, next, zero) -
                            outer(source, there, zero))

proc staggered*(
  u: Gauge;
  phi {.fixed.}: Fermion;
  mass {.fixed.}: float64;
  h: Stencil[Near]
): float64 {.smooth.} =
  ## Re⟨phi, (M† M)^-1 phi⟩ for the staggered operator M on the links u
  let
    p = phased(u)
    chi = solve(p, phi, mass, h)
  within Accelerator: result = innerProduct(phi, chi).re
  cotangent = proc (sigma: float64) =
    var y = chi.lattice.newField(Color)
    dirac(y, p, chi, mass, h)
    let g = phased(fermionForce(p, y, chi, sigma, h))
    within Accelerator: u.cotangent += g

proc hamiltonian*(
  u: Gauge;
  p {.fixed.}: Gauge;
  phi {.fixed.}: Fermion;
  beta {.fixed.}: float64;
  mass {.fixed.}: float64;
  s: Stencils
): float64 {.smooth.} =
  ## Momenta, gauge action, and the pseudofermion on HISQ links. Its rules
  ## are derived.
  let fat = hisq(u, s.staples)
  result = 0.5*norm2(p) + luscherWeisz(u, beta, s.rectangles) +
           staggered(fat, phi, mass, s.near)
