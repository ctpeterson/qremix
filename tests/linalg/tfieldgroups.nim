#[
file: tests/linalg/tfieldgroups.nim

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

## The doors of qremix/linalg/fields for the Cayley map, powers, geodesics
## and dexp on gauge fields of SU(3) and U(3) and their algebras: each smooth
## door differentiated through functors, forward and reverse, against central
## differences, and the round trips cay⁻¹(cay(p)) = p, (u^(1/2))² = u,
## dcay⁻¹(dcay(y)) = y for a general y and dexp⁻¹(dexp(w)) = w for w of
## the algebra, as dexp⁻¹ at p of an algebra maps into it, on every link,
## in the packed layout and in the lexicographic one.

import std/math
import qremix
import qremix/linalg/fields
import qremix/linalg/exponentials
import fieldchecks

type
  Algebras = Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4]
  Groups = Vector[SpecialUnitaryMatrix[D, 3], 4]
  Unitaries = Vector[UnitaryMatrix[D, 3], 4]
  Generals = Vector[Matrix[Complex[D], 3], 4]

proc throughCayley(
  p: Field[Algebras];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(cayley(p), c)

proc throughCayleyInverse(
  u: Field[Unitaries];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(cayleyInverse(u), c)

proc throughPower(
  u: Field[Groups]; c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(power(u, 0.3), c)

proc throughGeodesic(
  u: Field[Groups];
  v {.fixed.}: Field[Groups];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  ## The geodesic from u to a fixed v, at t = 0.7
  result = probe(geodesic(u, v, 0.7), c)

proc throughGeodesicEnd(
  v: Field[Groups];
  u {.fixed.}: Field[Groups];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  ## The geodesic from a fixed u to v, at t = 0.7
  result = probe(geodesic(u, v, 0.7), c)

proc roundTrips(
  p: Field[Algebras];
  y: Field[Generals];
  w: Field[Algebras];
  u: Field[Groups];
  layout: string
) =
  ## The round trips of the doors
  let
    back = cayleyInverse(cayley(p))
    half = power(u, 0.5)
    whole = power(half, 2.0)
    dc = dcayInverse(p, dcay(p, y))
    de = dexpInverse(p, dexp(p, w))
    tolerance = 100.0*roundoff(Complex[D])
  let errors = [distance(back, p), distance(whole, u), distance(dc, y),
                distance(de, w)]
  expect(errors[0] <= tolerance, layout & " cay⁻¹(cay(p)): " & $errors[0])
  expect(errors[1] <= tolerance, layout & " (u^(1/2))²: " & $errors[1])
  expect(errors[2] <= tolerance, layout & " dcay⁻¹(dcay(y)): " & $errors[2])
  expect(errors[3] <= tolerance, layout & " dexp⁻¹(dexp(w)): " & $errors[3])
  print layout, ": cay⁻¹(cay(p)) ", errors[0], ", (u^(1/2))² ", errors[1],
    ", dcay⁻¹(dcay(y)) ", errors[2], ", dexp⁻¹(dexp(w)) ", errors[3],
    "; tolerance ", tolerance

proc derivatives(l: Lattice[RemixLanes]) =
  let
    h = 1e-5
    tolerance = 1e-8
    c = l.generals(Matrix[Complex[D], 3], 3)
  block:
    var p = l.algebras(SpecialUnitaryMatrix[D, 3], 0)
    let
      dp = l.algebras(SpecialUnitaryMatrix[D, 3], 1)
      dx = generalOf(dp)
      plus = shiftedBy(p, dx, h)
      minus = shiftedBy(p, dx, -h)
    checkAlong("cayley", throughCayley, p, dx, plus, minus, c, pairs, h,
               tolerance)
  block:
    let p = l.algebras(UnitaryMatrix[D, 3], 0)
    var u = cayley(p)
    let
      y = l.algebras(UnitaryMatrix[D, 3], 1)
      du = towards(u, y)
      plus = movedBy(u, y, h)
      minus = movedBy(u, y, -h)
    checkAlong("cayleyInverse", throughCayleyInverse, u, du, plus, minus, c,
               pairs, h, tolerance)
  var u = l.groups(SpecialUnitaryMatrix[D, 3], 2, 1.0)
  let
    y = l.algebras(SpecialUnitaryMatrix[D, 3], 4)
    du = towards(u, y)
    plus = movedBy(u, y, h)
    minus = movedBy(u, y, -h)
  checkAlong("power", throughPower, u, du, plus, minus, c, pairs, h,
             tolerance)
  let other = l.groups(SpecialUnitaryMatrix[D, 3], 5, 1.0)
  checkAlongWith("geodesic, from", throughGeodesic, u, other, du, plus, minus,
                 c, pairs, h, tolerance)
  checkAlongWith("geodesic, to", throughGeodesicEnd, u, other, du, plus,
                 minus, c, pairs, h, tolerance)

proc sites(l: Lattice[RemixLanes]) =
  ## The doors on fields of one matrix at every site, against those on links
  var
    ps = l.newField(SpecialUnitaryAlgebraMatrix[D, 3])
    us = l.newField(SpecialUnitaryMatrix[D, 3])
  let
    p = l.algebras(SpecialUnitaryMatrix[D, 3], 0)
    u = l.groups(SpecialUnitaryMatrix[D, 3], 2, 1.0)
  within Accelerator:
    let
      a = p.view(Read)
      b = u.view(Read)
    var
      x = ps.view(WriteDiscard)
      w = us.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      x[n] = a[n][1]
      w[n] = b[n][1]
  let
    c = cayley(ps)
    q = power(us, 0.3)
    linkC = cayley(p)
    linkQ = power(u, 0.3)
  var worst = 0.0
  within Accelerator:
    let
      a = c.view(Read)
      b = q.view(Read)
      e = linkC.view(Read)
      f = linkQ.view(Read)
    worst = reduce for n in l.sites(Packed):
      return norm2(general(a[n]) - general(e[n][1])) +
        norm2(general(b[n]) - general(f[n][1]))
  worst = sqrt(worst)
  expect(worst <= 1e-12, "sites against links: " & $worst)
  print "sites against links: ", worst

proc run() =
  let l = newLattice([4, 4, 4, 4])
  let
    p = l.algebras(SpecialUnitaryMatrix[D, 3], 0)
    y = l.generals(Matrix[Complex[D], 3], 1)
    w = l.algebras(SpecialUnitaryMatrix[D, 3], 6)
    u = l.groups(SpecialUnitaryMatrix[D, 3], 2, 1.0)
  roundTrips(p, y, w, u, "packed")
  roundTrips(lexicographic(p), lexicographic(y), lexicographic(w),
             lexicographic(u), "lexicographic")
  derivatives(l)
  sites(l)
  require(failures() == 0, "tfieldgroups: some checks failed")
  print "tfieldgroups: the doors agree with their derivatives"

remix.init()
run()
remix.finalize()
