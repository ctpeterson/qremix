#[
file: tests/field/tchoices.nim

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

## Choose values site by site: comparisons, and if and case statements whose
## conditions are fields or packed words.

import qremix

import std/assertions

type Size = enum
  Small, Large

proc start(grid: Lattice[RemixLanes]; x: var Field[Real[D]]) =
  ## Each site has its global index less 60.
  within Host:
    var a = x.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      a[n] = makeReal[D](float64(grid.globalLinear(n, UnsetParity)) - 60.0)

proc valueAt(grid: Lattice[RemixLanes]; n: LaneIndex[RemixLanes]): float64 =
  float64(grid.globalLinear(n, UnsetParity)) - 60.0

proc band(x: Real[D]): Real[D] {.acceleratorInline.} =
  ## A procedure that branches takes one site.
  result = makeReal[D](2)
  if x < 0.0: result = makeReal[D](-1)
  else:
    case int(toDouble(x)) div 10
    of 0: result = makeReal[D](0)
    of 1, 2: result = makeReal[D](1)
    else: discard

proc testKernels[packed: static[bool]](grid: Lattice[RemixLanes]) =
  ## In a packed loop on the host, conditions are masks; elsewhere bools.
  var
    x = grid.newField(Real[D])
    y = grid.newField(Real[D])
    z = grid.newField(Real[D])
    w = grid.newField(Real[D])
    s = grid.newField(Real[D])
    c = grid.newField(Complex[D])
    q = grid.newField(Real[D])
    ordered = grid.newField(Real[D])
    scaled = grid.newField(Real[D])
    magnitude = grid.newField(Real[D])
    banded = grid.newField(Real[D])
  grid.start(x)
  w.fill(makeReal[D](7))

  within Accelerator:
    let a = x.view(Read)
    var
      b = y.view(WriteDiscard)
      d = z.view(WriteDiscard)
      e = w.view(Write)
      f = s.view(WriteDiscard)
      g = c.view(WriteDiscard)
      h = q.view(WriteDiscard)
      i = ordered.view(WriteDiscard)
      j = scaled.view(WriteDiscard)
      k = magnitude.view(WriteDiscard)
      m = banded.view(WriteDiscard)

    parallel for n in grid.sites(when packed: Packed else: Dense):
      let t = grid.coordinate(n, 0, UnsetParity)

      b[n] = if a[n] < 0.0: -a[n]
             elif a[n] > 30.0: makeReal[D](30)
             else: a[n]
      d[n] = case t
        of 0, 15: makeReal[D](1)
        of 1..3:
          let two = makeReal[D](2)
          two
        of 4..<6: makeReal[D](5)
        elif a[n] > 0: makeReal[D](3)
        else: makeReal[D](4)
      if a[n] < -10.0:
        let twice = 2.0*a[n]
        e[n] = twice
        f[n] = makeReal[D](-1)
      elif a[n] > 10.0:
        e[n] += 1
        if t mod 2 == 0: f[n] = makeReal[D](2)
        else: f[n] = makeReal[D](1)
      else:
        f[n] = makeReal[D](0)

      g[n] =
        if a[n] <= 0: makeComplex[D](0.0, 1.0) else: makeComplex[D](1.0, 0.0)
      h[n] = if t mod 2 == 0 and not (a[n] > 10): makeReal[D](1)
             else: makeReal[D](2.5)

      # The statements of a branch run in order, and read what it assigns.
      i[n] = a[n]
      if a[n] < 0.0:
        i[n] = -a[n]
        j[n] = 2.0*i[n]
        i[n] += j[n]
        if t mod 2 == 0: i[n] += 1
        j[n] = j[n] + i[n]
      else:
        j[n] = a[n]

      # A case of a mask needs no else.
      case a[n] < 0.0
      of true: k[n] = -a[n]
      of false: k[n] = a[n]

      # A procedure that branches is called at each site of the word.
      for site in n.unpack(): m[site] = band(a[site])

  var negatives, odd = 0
  within Accelerator:
    let a = x.view(Read)

    negatives.reduce for n in grid.sites(when packed: Packed else: Dense):
      return a[n] < 0.0
    odd.reduce for n in grid.sites(when packed: Packed else: Dense):
      return if grid.coordinate(n, 0, UnsetParity) mod 2 == 1: 1 else: 0

  within Host:
    let
      b = y.view(Read)
      d = z.view(Read)
      e = w.view(Read)
      f = s.view(Read)
      g = c.view(Read)
      h = q.view(Read)
      i = ordered.view(Read)
      j = scaled.view(Read)
      k = magnitude.view(Read)
      m = banded.view(Read)

    for n in grid.sites(Dense):
      let
        v = grid.valueAt(n)
        t = grid.coordinate(n, 0, UnsetParity)
      assert b[n] == makeReal[D](if v < 0.0: -v elif v > 30.0: 30.0 else: v)
      assert d[n] == makeReal[D](if t == 0 or t == 15: 1.0
                             elif t >= 1 and t <= 3: 2.0
                             elif t == 4 or t == 5: 5.0
                             elif v > 0.0: 3.0 else: 4.0)
      assert e[n] == makeReal[D](
        if v < -10.0: 2.0*v elif v > 10.0: 8.0 else: 7.0
      )
      assert f[n] == makeReal[D](if v < -10.0: -1.0
                             elif v > 10.0: (if t mod 2 == 0: 2.0 else: 1.0)
                             else: 0.0)
      assert g[n] == (if v <= 0: makeComplex[D](0.0, 1.0)
                      else: makeComplex[D](1.0, 0.0))
      assert h[n] == makeReal[D](
        if t mod 2 == 0 and not (v > 10): 1.0 else: 2.5
      )
      let third = if t mod 2 == 0: -3.0*v + 1.0 else: -3.0*v
      assert i[n] == makeReal[D](if v < 0.0: third else: v)
      assert j[n] == makeReal[D](if v < 0.0: -2.0*v + third else: v)
      assert k[n] == makeReal[D](abs(v))
      assert m[n] == makeReal[D](if v < 0.0: -1.0 elif v < 10.0: 0.0
                             elif v < 30.0: 1.0 else: 2.0)
  assert negatives == 60, $negatives
  assert odd == 64, $odd

proc twice(f: Field[Real[D]]; calls: var int): Field[Real[D]] =
  inc calls
  result = 2.0*f

proc testFields(grid: Lattice[RemixLanes]) =
  ## Whole fields, whose expressions are one loop over sites
  var
    x = grid.newField(Real[D])
    y = grid.newField(Real[D])
    z = grid.newField(Real[D])
    w = grid.newField(Real[D])
    s = grid.newField(Real[D])
    u = grid.newField(Real[D])
    t = grid.newField(Real[D])
    r = grid.newField(Real[D])
    m = grid.newField(bool)
    flipped = grid.newField(Real[D])
    doubled = grid.newField(Real[D])
    tripled = grid.newField(Real[D])
    ordered = grid.newField(Real[D])
    scaled = grid.newField(Real[D])
    signs = grid.newField(Real[D])
    calls = 0
  grid.start(x)
  let
    negative = x < 0.0
    coordinates = grid.coordinate(1)

  within Accelerator:
    y = if negative: -x else: x
    z = if x < 0.0: -x elif x > 30.0: makeReal[D](30) else: twice(x, calls)
    w = case grid.coordinate(0)
      of 0, 15: 2.0*x
      of 1..3: 3.0*x
      else: x
    u = x
    if x < -10.0:
      s = makeReal[D](-1)
      u = 2.0*x
    elif x > 10.0:
      s = makeReal[D](1)
    else:
      s = makeReal[D](0)

    # The phases of staggered fermions
    if (grid.coordinate(0) + grid.coordinate(1)) mod 2 == 1: t = -x
    else: t = x

    # Choices between numbers, and the comparisons Nim derives
    r = if x < 0.0: makeReal[D](-1) else: makeReal[D](1)
    m = (x >= 1.0 and x != 2.0) or 0.0 > x

    # Lets in branches, which are fields of their own
    flipped = x
    doubled = x
    if x < 0.0:
      let opposite = -x
      flipped = opposite
      doubled = 2.0*opposite
    tripled = case grid.coordinate(0)
      of 0..<4:
        let three = 3.0*x
        three
      else: x

    # The statements of a branch run in order, and read what it assigns.
    ordered = x
    if x < 0.0:
      ordered = -x
      scaled = 2.0*ordered
      ordered += scaled
    else:
      scaled = x

    # A case of a field of bools needs no else.
    signs = case x < 0.0
      of true: makeReal[D](-1)
      of false: makeReal[D](1)
  assert calls == 1

  within Host:
    let
      a = x.view(Read)
      b = y.view(Read)
      c = z.view(Read)
      d = w.view(Read)
      e = s.view(Read)
      f = u.view(Read)
      g = t.view(Read)
      k = negative.view(Read)
      l = coordinates.view(Read)
      o = r.view(Read)
      q = m.view(Read)
      fv = flipped.view(Read)
      dv = doubled.view(Read)
      tv = tripled.view(Read)
      ov = ordered.view(Read)
      sv = scaled.view(Read)
      gv = signs.view(Read)

    for n in grid.sites(Dense):
      let
        v = toDouble(a[n])
        x0 = grid.coordinate(n, 0, UnsetParity)
        x1 = grid.coordinate(n, 1, UnsetParity)
      assert k[n] == (v < 0.0)
      assert l[n] == x1
      assert b[n] == makeReal[D](abs(v))
      assert c[n] == makeReal[D](if v < 0.0: -v elif v > 30.0: 30.0 else: 2.0*v)
      assert d[n] == makeReal[D](if x0 == 0 or x0 == 15: 2.0*v
                             elif x0 >= 1 and x0 <= 3: 3.0*v else: v)
      assert e[n] == makeReal[D](
        if v < -10.0: -1.0 elif v > 10.0: 1.0 else: 0.0
      )
      assert f[n] == makeReal[D](if v < -10.0: 2.0*v else: v)
      assert g[n] == makeReal[D](if (x0 + x1) mod 2 == 1: -v else: v)
      assert o[n] == makeReal[D](if v < 0.0: -1.0 else: 1.0)
      assert q[n] == ((v >= 1.0 and v != 2.0) or 0.0 > v)
      assert fv[n] == makeReal[D](abs(v))
      assert dv[n] == makeReal[D](if v < 0.0: -2.0*v else: v)
      assert tv[n] == makeReal[D](if x0 < 4: 3.0*v else: v)
      assert ov[n] == makeReal[D](if v < 0.0: -3.0*v else: v)
      assert sv[n] == makeReal[D](if v < 0.0: -2.0*v else: v)
      assert gv[n] == makeReal[D](if v < 0.0: -1.0 else: 1.0)

proc testOrdinary(grid: Lattice[RemixLanes]; size: Size) =
  ## Ifs and cases of single values are ordinary, so their branches may do
  ## anything, and a case of an enum needs no else.
  var
    x = grid.newField(Real[D])
    count = 0
  grid.start(x)

  within Host:
    let a = x.view(Read)

    case size
    of Small: count = 1
    of Large:
      for i in 0..<3: inc count
    for n in grid.sites(Dense):
      if a[n] < makeReal[D](-100): inc count
    case count
    of 0: count = -1
    elif count == 3: count = 30
    else: discard
  assert count == (if size == Small: 1 else: 30), $count

remix.init()
block:
  let grid = newLattice([16, 8])

  testKernels[true](grid)
  testKernels[false](grid)
  testFields(grid)
  testOrdinary(grid, Small)
  testOrdinary(grid, Large)
remix.finalize()
