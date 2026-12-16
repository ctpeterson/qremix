#[
file: tests/field/treduceloops.nim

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

## Check loops that return the sum, the smallest or the largest of what their
## sites return.

import qremix

import std/assertions
import std/math

const Near = axialStencil(4)

type
  Colour = Vector[Complex[D], 3]
  Link = Matrix[Complex[D], 3]

# What the loops should find
type Facts = object
  sum, squares, least, greatest: float64
  positive: int

proc make[T](
  l: Lattice[RemixLanes];
  site: typedesc[T];
  packed: bool
): Field[T] {.untyped.} =
  if packed: l.newField(T) else: l.newField(T, layout = Lexicographic)

func number(site: int): float64 = float64(site*37 mod 101) - 50.0

proc fill(x: var Field[Real[D]]) =
  let l = x.lattice

  within Accelerator:
    var v = x.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      v[n] = makeReal[D](number(l.globalLinear(n, UnsetParity)))

proc fill(x: var Field[Colour]) =
  let l = x.lattice

  within Accelerator:
    var v = x.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)

      for c in 0..<3:
        v[n][c] = makeComplex[D](number(site + c), number(2*site + 3*c))

proc same(a, b: float64; scale = 1.0): bool =
  abs(a - b) <= 1e-13*max(scale, max(abs(a), abs(b)))

# The facts from a plain loop over every site
proc facts(l: Lattice[RemixLanes]): Facts =
  result = Facts(least: 1e9, greatest: -1e9)
  for site in 0..<l.globalSites:
    let x = number(site)

    result.sum = result.sum + x
    result.squares = result.squares + x*x
    result.least = min(result.least, x)
    result.greatest = max(result.greatest, x)
    if x > 0: inc result.positive

proc energy(x: Field[Real[D]]): float64 =
  ## A loop's result can be that of a procedure.
  let l = x.lattice

  within Accelerator:
    let v = x.view(Read)

    result.reduce for n in l.sites(Dense): return v[n]*v[n]
  result = 0.5*result

proc sumOver[T](x: Field[T]; kind: typedesc[T]): float64 {.untyped.} =
  ## Loops in generic procedures
  let l = x.lattice

  within Accelerator:
    let v = x.view(Read)

    result.reduce for n in l.sites(Dense):
      when T is Real[D]: return v[n]
      else: return v[n][0].re

template check(l, kind: untyped) {.untyped.} =
  let f = facts(l)
  var x = l.newField(Real[D])

  fill(x)
  within Accelerator:
    let v = x.view(Read)
    var squares = 0.0

    var total = -1.0
    total.reduce for n in l.sites(kind): return v[n]
    assert same(total, f.sum, sqrt(f.squares))

    squares.reduce for n in l.sites(kind):
      let y = v[n]
      return y*y
    assert same(squares, f.squares)
    var partial: float64
    partial.reduce for n in l.sites(kind): return norm2(v[n])
    squares += partial
    assert same(squares, 2.0*f.squares)

    var
      least = 0.0
      greatest = 0.0
    least.reduce(min) for n in l.sites(kind): return v[n]
    greatest.reduce(max) for n in l.sites(kind):
      return v[n]
    assert least == f.least and greatest == f.greatest

    var sites: int
    sites.reduce for n in l.sites(kind): return 1
    assert sites == l.globalSites

    var counts = default((float64, float64, int))
    counts.reduce for n in l.sites(kind):
      let y = v[n]
      return (y, y*y, 2)
    let (a, b, c) = counts
    assert same(a, f.sum, sqrt(f.squares)) and same(b, f.squares)
    assert c == 2*l.globalSites

proc testNumbers(l: Lattice[RemixLanes]) =
  check(l, Packed)
  check(l, Dense)

  # After the expansions of check, which declare their own x and f
  let f = facts(l)
  var x = l.newField(Real[D])

  fill(x)
  assert same(energy(x), 0.5*f.squares)
  assert same(sumOver(x, Real[D]), f.sum, sqrt(f.squares))

  # Sites return at different places, or not at all.
  within Accelerator:
    let v = x.view(Read)

    var positive: int
    positive.reduce for n in l.sites(Dense):
      if v[n].value > 0: return 1
      return 0
    assert positive == f.positive
    var missing: int
    missing.reduce for n in l.sites(Dense):
      let y = v[n]
      if y.value > 0:
        let count = 1
        return count
    assert missing == f.positive

  # The host and the device agree.
  var
    hosts = default(array[2, float64])
    devices = default(array[2, float64])

  within Host:
    let v = x.view(Read)

    hosts[0].reduce for n in l.sites(Packed):
      let y = v[n]
      return exp(0.1*y)
    hosts[1].reduce for n in l.sites(Dense): return exp(0.1*v[n].value)
  within Accelerator:
    let v = x.view(Read)

    devices[0].reduce for n in l.sites(Packed):
      let y = v[n]
      return exp(0.1*y)
    devices[1].reduce for n in l.sites(Dense): return exp(0.1*v[n].value)
  assert same(hosts[0], devices[0]) and same(hosts[1], devices[1])
  assert same(hosts[0], hosts[1])

proc testTensors(l: Lattice[RemixLanes]; packed: bool) =
  var
    x = l.make(Colour, packed)
    u = l.make(Link, packed)

  fill(x)
  within Accelerator:
    let v = x.view(Read)
    var w = u.view(WriteDiscard)

    parallel for n in l.sites(Dense): w[n] = outerProduct(v[n], v[n])

  let
    norm = norm2(x)
    product = innerProduct(x, x)
    total = sum(x)
    links = sum(u)

  template compute(kind: untyped) {.untyped.} =
    within Accelerator:
      let
        v = x.view(Read)
        w = u.view(Read)
      var a: float64
      a.reduce for n in l.sites(kind): return norm2(v[n])
      assert same(a, norm)
      var z: Complex[D]
      z.reduce for n in l.sites(kind):
        let y = v[n]
        return dot(y, y)
      assert same(z.re, product.re) and abs(z.im) < 1e-6
      var t: Colour
      t.reduce for n in l.sites(kind): return v[n]
      for c in 0..<3:
        assert same(t[c].re, total[c].re, 1e3)
        assert same(t[c].im, total[c].im, 1e3)
      var m: Link
      m.reduce for n in l.sites(kind): return w[n]
      for i in 0..<3:
        for j in 0..<3: assert same(m[i, j].re, links[i, j].re, 1e5)
      var pair = default((Link, float64))
      pair.reduce for n in l.sites(kind): return (w[n], 1.0)
      let (k, s) = pair
      assert same(k[1, 2].re, links[1, 2].re, 1e5)
      assert s == float64(l.globalSites)

  if packed: compute(Packed)
  compute(Dense)

proc testWrites(l: Lattice[RemixLanes]) =
  ## Sites can write to views, and return what they wrote.
  var
    x = l.newField(Colour)
    y = l.newField(Colour)

  fill(x)
  fill(y)
  let before = norm2(x)

  within Accelerator:
    let w = y.view(Read)
    var v = x.view(Write)

    var after: float64
    after.reduce for n in l.sites(Packed):
      v[n] -= 0.5*w[n]
      return norm2(v[n])
    assert same(after, 0.25*before)
  assert same(norm2(x), 0.25*before)

proc testStencil(l: Lattice[RemixLanes]) =
  ## Interior sites and those on the boundary are added together.
  let
    near = l.newStencil(Near)
    expected = facts(l)
  var
    x = l.newField(Real[D])
    answers = default(array[4, float64])
    shifted = 0.0

  template compute(kind: untyped): untyped {.untyped.} =
    block:
      var answer = 0.0
      within Accelerator:
        let
          v = x.view(Read)
          s = near.view(Read)
        answer.reduce for n in l.sites(kind):
          var sum = v[n -> s.forward[0]]
          for mu in 1..<4: sum = sum + v[n -> s.forward[mu]]
          return sum*sum
      answer

  fill(x)
  sequester Halo(near):
    exchange(x)
    answers[0] = compute(Packed)
    answers[1] = compute(Dense)
  sequester Halo(near):
    sequester Async:
      exchange(x)
      answers[2] = compute(Packed)
    sequester Async:
      exchange(x)
      answers[3] = compute(Dense)
  for i in 1..<4: assert same(answers[0], answers[i])

  # A shift by one site changes no sum.
  sequester Halo(near), Async:
    exchange(x)
    within Accelerator:
      let
        v = x.view(Read)
        s = near.view(Read)
      shifted.reduce for n in l.sites(Packed):
        return norm2(v[n -> s.forward[3]])
  assert same(shifted, expected.squares)

proc testParity(l: Lattice[RemixLanes]) =
  let half = l.newCheckerboardLattice()
  var squares = 0.0

  for parity in [Even, Odd]:
    var x = half.newField(Real[D])

    x.setParity(parity)
    within Accelerator:
      var v = x.view(WriteDiscard)

      parallel for n in half.sites(Dense):
        v[n] = makeReal[D](number(half.globalLinear(n, parity)))
    within Accelerator:
      let v = x.view(Read)
      var partial: float64
      partial.reduce for n in half.sites(Packed): return norm2(v[n])
      squares += partial
  assert same(squares, facts(l).squares)

remix.init()
for extents in [[4, 4, 4, 8], [8, 8, 8, 8], [8, 8, 8, 16]]:
  let l = newLattice(extents)
  testNumbers(l)
  testTensors(l, true)
  testTensors(l, false)
  testWrites(l)
  testStencil(l)
  testParity(l)
remix.finalize()
