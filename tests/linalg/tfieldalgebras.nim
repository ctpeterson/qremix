#[
file: tests/linalg/tfieldalgebras.nim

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

## The doors of qremix/linalg/fields for algebras and representations on
## gauge fields of SU(3) and su(3): projections onto the algebra,
## coordinates and back, the adjoint action and the two-index symmetric
## representation, each differentiated through functors, forward and
## reverse, against central differences; the round trip from coordinates;
## and Haar and Gaussian fields, which are the same in the packed and the
## lexicographic layouts, in SU(3) to rounding, with E|tr u|² = 1 and
## coordinates of mean 0 and variance 1 to within six standard errors.

import std/math
import qremix
import qremix/linalg/fields
import qremix/linalg/exponentials
import qremix/linalg/inverses
import fieldchecks

type
  Algebras = Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4]
  Groups = Vector[SpecialUnitaryMatrix[D, 3], 4]
  Generals = Vector[Matrix[Complex[D], 3], 4]
  Coordinates = Vector[Vector[Real[D], 8], 4]
  Adjoints = Vector[Matrix[Real[D], 8], 4]
  Symmetrics = Vector[Matrix[Complex[D], 6], 4]
  Symmetric = SpecialUnitaryMatrix[D, 6, TwoIndexSymmetric]

proc throughProjection(
  g: Field[Generals];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(lieAlgebraProjection(g, SpecialUnitaryMatrix[D, 3]), c)

proc throughGroupProjection(
  u: Field[Groups];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(lieAlgebraProjection(u), c)

proc throughCoordinates(
  p: Field[Algebras];
  c {.fixed.}: Field[Coordinates]
): float64 {.smooth.} =
  result = probeVectors(coordinatesOf(p, Dimension[8], Real[D]), c)

proc throughFromCoordinates(
  v: Field[Coordinates];
  c {.fixed.}: Field[Generals]
): float64 {.smooth.} =
  result = probe(fromCoordinates(SpecialUnitaryMatrix[D, 3], v), c)

proc throughAdjoint(
  u: Field[Groups]; c {.fixed.}: Field[Adjoints]
): float64 {.smooth.} =
  result = probe(adjointActionOf(u, Dimension[8], Real[D]), c)

proc throughSymmetric(
  u: Field[Groups];
  c {.fixed.}: Field[Symmetrics]
): float64 {.smooth.} =
  result = probe(representation(u, Symmetric), c)

proc realMatrices(l: Lattice[RemixLanes]; which: int): Field[Adjoints] =
  ## Real 8 by 8 matrices on every link
  result = l.newField(Adjoints)
  within Host:
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var v = default(Adjoints)
      for k in 0..<4: v[k] = direction(Matrix[Real[D], 8], 4*site + k, which)
      w[n] = v

proc derivatives(l: Lattice[RemixLanes]) =
  let
    h = 1e-5
    tolerance = 1e-8
    c = l.generals(Matrix[Complex[D], 3], 3)
  block:
    var g = l.generals(Matrix[Complex[D], 3], 0)
    let
      dg = l.generals(Matrix[Complex[D], 3], 1)
      plus = shiftedBy(g, dg, h)
      minus = shiftedBy(g, dg, -h)
    checkAlong("lieAlgebraProjection to su(3)", throughProjection, g, dg,
               plus, minus, c, pairs, h, tolerance)
  var u = l.groups(SpecialUnitaryMatrix[D, 3], 2, 1.0)
  let
    y = l.algebras(SpecialUnitaryMatrix[D, 3], 4)
    du = towards(u, y)
    plus = movedBy(u, y, h)
    minus = movedBy(u, y, -h)
  checkAlong("lieAlgebraProjection of SU(3)", throughGroupProjection, u, du,
             plus, minus, c, pairs, h, tolerance)
  block:
    let a = l.realMatrices(5)
    checkAlong("adjointAction", throughAdjoint, u, du, plus, minus, a, pairs,
               h, tolerance)
  block:
    let s = l.generals(Matrix[Complex[D], 6], 6)
    checkAlong("representation, two-index symmetric", throughSymmetric, u,
               du, plus, minus, s, pairs, h, tolerance)
  block:
    var p = l.algebras(SpecialUnitaryMatrix[D, 3], 0)
    let
      dp = l.algebras(SpecialUnitaryMatrix[D, 3], 1)
      dx = generalOf(dp)
      pp = shiftedBy(p, dx, h)
      pm = shiftedBy(p, dx, -h)
      e = coordinates(l.algebras(SpecialUnitaryMatrix[D, 3], 7))
    checkAlong("coordinates", throughCoordinates, p, dx, pp, pm, e,
               pairs, h, tolerance)
  block:
    var v = coordinates(l.algebras(SpecialUnitaryMatrix[D, 3], 0))
    let
      dv = coordinates(l.algebras(SpecialUnitaryMatrix[D, 3], 1))
      vp = shiftedVectors(v, dv, h)
      vm = shiftedVectors(v, dv, -h)
    checkAlong("fromCoordinates", throughFromCoordinates, v, dv, vp, vm, c,
               pairsOfVectors, h, tolerance)

proc roundTrip(l: Lattice[RemixLanes]) =
  let
    p = l.algebras(SpecialUnitaryMatrix[D, 3], 0)
    back = fromCoordinates(SpecialUnitaryMatrix[D, 3], coordinates(p))
    error = distance(back, p)
    tolerance = 100.0*roundoff(Complex[D])
  expect(error <= tolerance, "fromCoordinates(coordinates(p)): " & $error)
  print "fromCoordinates(coordinates(p)) - p: ", error, "; tolerance ",
    tolerance

proc randomFields(l: Lattice[RemixLanes]) =
  var
    first = l.newRNGField(Philox4x64, 4711'u64)
    second = l.newRNGField(Philox4x64, 4711'u64)
    u = l.newField(Groups)
    w = l.newField(Groups, layout = Lexicographic)
    p = l.newField(Algebras)
  haar(first, u)
  haar(second, w)
  gaussianAlgebra(first, p)
  let
    layouts = distance(w, u)
    c = coordinates(p)
  var sites, unitarity, traces, sums, squares = 0.0
  within Host:
    let
      a = u.view(Read)
      b = c.view(Read)
    sites = reduce for n in l.sites(Dense):
      return 4.0
    unitarity = reduce for n in l.sites(Dense):
      var s = 0.0
      for k in 0..<4:
        let
          x = general(a[n][k])
          d = determinant(x)
        s += gap(adj(x)*x, identity(typeof(x))) + (d.re - 1.0)*(d.re - 1.0) +
          d.im*d.im
      return s
    traces = reduce for n in l.sites(Dense):
      var s = 0.0
      for k in 0..<4:
        let t = trace(general(a[n][k]))
        s += t.re*t.re + t.im*t.im
      return s
    sums = reduce for n in l.sites(Dense):
      var s = 0.0
      for k in 0..<4:
        for j in 0..<8: s += b[n][k][j].value
      return s
    squares = reduce for n in l.sites(Dense):
      var s = 0.0
      for k in 0..<4:
        for j in 0..<8: s += b[n][k][j].value*b[n][k][j].value
      return s
  let
    samples = 8.0*sites
    average = sums/samples
    variance = squares/samples - average*average
    trace2 = traces/sites
  expect(layouts == 0.0, "haar, packed against lexicographic: " & $layouts)
  expect(sqrt(unitarity/sites) <= 1e-14, "haar in SU(3): " & $unitarity)
  expect(abs(trace2 - 1.0) <= 6.0/sqrt(sites),
         "haar, E|tr u|²: " & $trace2)
  expect(abs(average) <= 6.0/sqrt(samples),
         "gaussianAlgebra, mean: " & $average)
  expect(abs(variance - 1.0) <= 6.0*sqrt(2.0/samples),
         "gaussianAlgebra, variance: " & $variance)
  print "haar: layouts differ by ", layouts, ", from SU(3) by ",
    sqrt(unitarity/sites), ", E|tr u|² ", trace2, " of ", sites,
    " links; gaussianAlgebra: mean ", average, ", variance ", variance,
    " of ", samples, " coordinates"

proc run() =
  let l = newLattice([4, 4, 4, 8])
  roundTrip(l)
  derivatives(l)
  randomFields(l)
  require(failures() == 0, "tfieldalgebras: some checks failed")
  print "tfieldalgebras: the doors agree with their derivatives"

remix.init()
run()
remix.finalize()
