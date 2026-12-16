#[
file: tests/backend/tkernels.nim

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

## Check kernels that read and write components of sites, expressions that fuse
## shifts and arithmetic on numbers, contexts that follow one another, and the
## coordinates that kernels ask of lattices.

import qremix

import std/assertions

type
  Colour = Vector[Complex[D], 3]
  Spinor = Vector[Colour, 4]
  Link = Matrix[Complex[D], 3]

proc make[T](
  l: Lattice[RemixLanes];
  site: typedesc[T];
  packed: bool
): Field[T] =
  if packed: l.newField(T) else: l.newField(T, layout = Lexicographic)

func pattern(site, part: int): Complex[D] {.acceleratorInline.} =
  let k = site*7 + part*5
  makeComplex[D](float64(k mod 23) - 11.0, float64(k mod 19) - 9.0)

proc fillSpinor(x: var Field[Spinor]) =
  let l = x.lattice

  within Accelerator:
    var v = x.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)

      for s in 0..<4:
        for c in 0..<3: v[n][s][c] = pattern(site, 3*s + c)

proc fillLink(u: var Field[Link]) =
  let l = u.lattice

  within Accelerator:
    var v = u.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)

      for i in 0..<3:
        for j in 0..<3: v[n][i, j] = pattern(site, 20 + 3*i + j)

func part(
  a: FieldView[Link, Read]; b: FieldView[Spinor, Read];
  n: Site; to, other: int
): Colour {.acceleratorInline.} =
  let near = b[n][to]
  a[n]*near - timesI(b[n][other])

proc testComponents(l: Lattice[RemixLanes]; packed: bool) =
  ## A part of a site's value is the same part that the whole value has.
  var
    u = l.make(Link, packed)
    x = l.make(Spinor, packed)
    y = l.make(Spinor, packed)
    z = l.make(Spinor, packed)

  template compute(sitesOf: untyped) {.untyped.} =
    within Accelerator:
      let
        a = u.view(Read)
        b = x.view(Read)
      var
        c = y.view(WriteDiscard)
        d = z.view(WriteDiscard)

      parallel for n in l.sites(sitesOf):
        # Whole values
        let
          link = a[n]
          spinor = b[n]
        var whole = spinor
        for s in 0..<4: whole[s] = link*spinor[s] - timesI(spinor[3 - s])
        c[n] = whole

        # Compute the same result one spin at a time.
        for s in 0..<4: d[n][s] = part(a, b, n, s, 3 - s)

  fillLink(u)
  fillSpinor(x)
  if packed: compute(Packed)
  else: compute(Dense)

  within Host:
    let
      a = y.view(Read)
      b = z.view(Read)

    for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        value = a[n]

      assert value == b[n]
      for s in 0..<4:
        for i in 0..<3:
          var e = -timesI(pattern(site, 3*(3 - s) + i))
          for j in 0..<3:
            e = e + pattern(site, 20 + 3*i + j)*pattern(site, 3*s + j)
          assert value[s][i] == e

proc testImaginary() =
  let z = makeComplex[D](3, 4)
  var
    v = default(Colour)
    m = default(Link)

  assert timesI(z) == makeComplex[D](-4, 3)
  for i in 0..<3:
    v[i] = pattern(1, i)
    for j in 0..<3: m[i, j] = pattern(2, 3*i + j)
  let
    w = timesI(v)
    k = timesI(m)

  for i in 0..<3:
    assert w[i] == makeComplex[D](0, 1)*v[i]
    for j in 0..<3: assert k[i, j] == makeComplex[D](0, 1)*m[i, j]

proc testExpressions(l: Lattice[RemixLanes]; packed: bool) =
  ## An expression's shifts and numbers do not change its value.
  let
    step = 0.5
    steps = 4
  var
    x = l.make(Colour, packed)
    y = l.newField(Colour)
    z = l.make(Colour, packed)

  within Accelerator:
    var
      a = x.view(WriteDiscard)
      b = y.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)

      for c in 0..<3:
        a[n][c] = pattern(site, c)
        b[n][c] = pattern(site, 3 + c)

  within Accelerator:
    z = (step/float64(steps))*Cshift(x, 0, 1) - 2.0*step*y + Cshift(y, 1, -1)

  # Compare with the shifts taken one at a time.
  var
    ahead = Cshift(x, 0, 1)
    behind = Cshift(y, 1, -1)
  within Host:
    let
      a = ahead.view(Read)
      b = behind.view(Read)
      c = y.view(Read)
      d = z.view(Read)

    for n in l.sites(Dense):
      for i in 0..<3: assert d[n][i] == 0.125*a[n][i] - c[n][i] + b[n][i]

  # The field that an expression changes can be one that it shifts.
  within Accelerator: z = Cshift(z, 0, 1) - Cshift(z, 0, 1) + x/2.0
  within Host:
    let
      a = x.view(Read)
      d = z.view(Read)

    for n in l.sites(Dense):
      for i in 0..<3: assert d[n][i] == 0.5*a[n][i]

proc testOrder(l: Lattice[RemixLanes]) =
  ## Contexts do not wait for their kernels, but what comes next sees what
  ## they wrote.
  var
    x = l.newField(Real[D])
    y = l.newField(Real[D])
    expected = 0.0

  x.fill(makeReal[D](1))
  y.fill(makeReal[D](0))
  for step in 1..20:
    # Its memory goes to the next one, while kernels may still use it.
    var t = l.newField(Real[D])
    within Accelerator: t = float64(step)*x
    within Accelerator: y = y + t
    expected += float64(step)
    if step mod 7 == 0:
      within Host:
        let v = y.view(Read)
        for n in l.sites(Dense): assert v[n] == makeReal[D](expected)
    if step mod 5 == 0:
      within Host:
        var v = y.view(Write)
        for n in l.sites(Dense): v[n] = v[n] + makeReal[D](1)
      expected += 1.0
    if step mod 4 == 0:
      assert sum(y).toDouble == expected*float64(l.globalSites)
    if step mod 6 == 0: y = Cshift(y, 1, 1)
    remix.wait()
  assert sum(y).toDouble == expected*float64(l.globalSites)

proc testCoordinates(l: Lattice[RemixLanes]; parity: int) =
  ## A kernel that asks its lattice only for coordinates captures what they
  ## need. What it gets agrees with the lattice, and with a kernel that
  ## captures the whole lattice.
  var
    dense = l.newField(Real[D])
    packed = l.newField(int)
    whole = l.newField(int)

  dense.setParity(parity)
  packed.setParity(parity)
  whole.setParity(parity)
  within Accelerator:
    var
      d = dense.view(WriteDiscard)
      p = packed.view(WriteDiscard)
      w = whole.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let x = l.globalCoords(n, parity)
      d[n] = makeReal[D](
        l.coordinate(n, 1, parity) + 100*l.globalLinear(n, parity) +
          7*l.siteParity(x) + 3*x[0]
      )
    parallel for n in l.sites(Packed):
      p[n] = l.coordinate(n, 1, parity) + 100*l.globalLinear(n, parity)
    # Asking the lattice for more captures the whole of it.
    parallel for n in l.sites(Packed):
      w[n] = l.coordinate(n, 1, parity) + 0*l.localSites
  within Host:
    let
      d = dense.view(Read)
      p = packed.view(Read)
      w = whole.view(Read)

    for n in l.sites(Dense):
      let
        x = l.globalCoords(n, parity)
        k = l.coordinate(n, 1, parity) + 100*l.globalLinear(n, parity)

      assert d[n] == makeReal[D](k + 7*l.siteParity(x) + 3*x[0])
      assert p[n] == k
      assert w[n] == l.coordinate(n, 1, parity)

proc main() =
  let
    l = newLattice([8, 4, 4, 8])
    half = l.newCheckerboardLattice(mask = [1, 1, 0, 1], checkerDim = 1)

  testImaginary()
  for packed in [true, false]:
    testComponents(l, packed)
    testExpressions(l, packed)
  testOrder(l)
  testCoordinates(l, UnsetParity)
  for parity in [Even, Odd]: testCoordinates(half, parity)

remix.init()
main()
remix.finalize()
