#[
file: tests/linalg/trandomelements.nim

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

## Random group and algebra elements, and deviations. A Haar element is in
## its group, and the map from Gaussian numbers to it commutes with the
## group acting on the left, which makes its distribution invariant; samples
## have the moments of Haar measure, E tr u = 0 and E |tr u|² = 1, and
## Gaussian algebra elements have independent standard normal coordinates.
## Deviations are zero to rounding for elements and not for matrices that
## break a condition of the group or algebra, among them orthogonal matrices
## of the size of an adjoint representation that are not in its image. At
## one site, in double, single and half precision.

import std/math
import qremix
import qremix/rng
import qremix/rng/sitevalues
import qremix/linalg/scalars
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import qremix/linalg/representations
import qremix/linalg/random
import qremix/linalg/deviation
import algebracases

func gaussianMatrix[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  seed: int
): Matrix[T, N] {.untyped.} =
  ## Fixed numbers that stand for standard normal ones
  var s = siteStream(Philox4x64, 77, uint64(seed))
  result = default(Matrix[T, N])
  gaussian(result, s)

proc checkHaar[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  name: string;
  samples: int
) {.untyped.} =
  const n = fundamentalSize(TaggedMatrix[T, N, G])
  let
    tol = tolerance(T)
    z = gaussianMatrix(Matrix[T, n], 3)
    u = haarFromGaussian(z, TaggedMatrix[T, N, G])
  expect(toDouble(deviation(u)) <= 100.0*sqrt(tol), name & ": in the group")

proc checkFundamental[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  name: string;
  samples: int;
  moments: bool
) {.untyped.} =
  let
    tol = tolerance(T)
    v = randomGroup(TaggedMatrix[T, N, G], 5)
  var
    mean = 0.0
    square = 0.0
  for i in 0..<samples:
    let
      z = gaussianMatrix(TaggedMatrix[T, N, G], i)
      u = haarFromGaussian(z, TaggedMatrix[T, N, G])
      w = haarFromGaussian(general(v)*z, TaggedMatrix[T, N, G])
    if i < 8:
      expect(toDouble(deviation(u)) <= 100.0*sqrt(tol),
             name & ": in the group")
      expect(near(w, general(v)*general(u)), name & ": invariant")
    let t = trace(u)
    mean += toDouble(realComponent(t))
    square += toDouble(norm2(t))
  if moments:
    let
      s = float64(samples)
      e = 5.0/sqrt(s)
    expect(abs(mean/s) <= e, name & ": E tr u = 0")
    expect(abs(square/s - 1.0) <= 3.0*e, name & ": E |tr u|² = 1")

proc checkAlgebra[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  name: string;
  samples: int
) {.untyped.} =
  const d = algebraDimension(TaggedMatrix[T, N, G])
  var
    mean = default(array[d, float64])
    second = default(array[d, array[d, float64]])
  for i in 0..<samples:
    var s = siteStream(Philox4x64, 91, uint64(i))
    let
      x = gaussianAlgebra(s, TaggedMatrix[T, N, G])
      c = coordinates(x)
    if i < 4:
      expect(toDouble(deviation(x)) <= 100.0*sqrt(tolerance(T)),
             name & ": in the algebra")
    for a in 0..<d:
      mean[a] += toDouble(c.data[a])
      for b in 0..<d:
        second[a][b] += toDouble(c.data[a])*toDouble(c.data[b])
  let
    s = float64(samples)
    e = 5.0/sqrt(s)
  var worst = 0.0
  for a in 0..<d:
    worst = max(worst, abs(mean[a]/s))
    for b in 0..<d:
      let expected = if a == b: 1.0 else: 0.0
      worst = max(worst, abs(second[a][b]/s - expected)/3.0)
  expect(worst <= e, name & ": standard normal coordinates")

func complexified[P, N: static[int]; G](
  m: TaggedMatrix[Real[P], N, G]
): Matrix[Complex[P], N] {.untyped.} =
  ## m as a General matrix of complex numbers
  result = default(Matrix[Complex[P], N])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = makeComplex[P](toDouble(m.data[i][j]))

func flipped[T; N: static[int]](
  m: typedesc[Matrix[T, N]];
  first, step: int
): Matrix[T, N] {.untyped.} =
  ## The diagonal matrix with -1 at first, first + step, ... and 1 elsewhere
  result = identity(Matrix[T, N])
  for a in 0..<N:
    if a >= first and (a - first) mod step == 0:
      result.data[a][a] = constant(T, -1.0)

proc checkAdjointDeviations[P: static[int]]() {.untyped.} =
  ## Ad(u) is in the image of each group, and orthogonal matrices that are
  ## automorphisms of the Lie algebra, or are not, but not Ad(u), are not
  type
    Su3 = SpecialUnitaryMatrix[P, 3]
    Ad3 = SpecialUnitaryMatrixIn[P, 8, Adjoint]
    U3 = UnitaryMatrix[P, 3]
    AdU3 = UnitaryMatrixIn[P, 9, Adjoint]
    So3 = SpecialOrthogonalMatrix[P, 3]
    AdSo3 = SpecialOrthogonalMatrixIn[P, 3, Adjoint]
    So4 = SpecialOrthogonalMatrix[P, 4]
    O4 = OrthogonalMatrix[P, 4]
    AdSo4 = SpecialOrthogonalMatrixIn[P, 6, Adjoint]
    AdO4 = OrthogonalMatrixIn[P, 6, Adjoint]
    Sp4 = SymplecticMatrix[P, 4]
    AdSp4 = SymplecticMatrixIn[P, 10, Adjoint]
  let
    name = "adjoint deviation " & $P
    tol = 100.0*sqrt(tolerance(Complex[P]))
    u = representation(randomGroup(Su3, 11), Ad3)
    w = representation(randomGroup(U3, 12), AdU3)
    o = representation(randomGroup(So3, 13), AdSo3)
    s = representation(randomGroup(So4, 14), AdSo4)
    reflection = trusted(O4, general(randomGroup(So4, 15))*
                             flipped(Matrix[Real[P], 4], 0, 4))
    r = representation(reflection, AdO4)
    p = representation(randomGroup(Sp4, 16), AdSp4)
  expect(toDouble(deviation(u)) <= tol, name & ": SU(3)")
  expect(toDouble(deviation(representation(randomGroup(
    SpecialUnitaryMatrix[P, 2], 17), SpecialUnitaryMatrixIn[P, 3, Adjoint]))) <=
    tol, name & ": SU(2)")
  expect(toDouble(deviation(w)) <= tol, name & ": U(3)")
  expect(toDouble(deviation(o)) <= tol, name & ": SO(3)")
  expect(toDouble(deviation(s)) <= tol, name & ": SO(4)")
  expect(toDouble(deviation(r)) <= tol, name & ": O(4)")
  expect(toDouble(deviation(p)) <= tol, name & ": Sp(4)")
  expect(toDouble(deviation(trusted(Ad3, general(u)*
    flipped(Matrix[Complex[P], 8], 1, 2)*
    flipped(Matrix[Complex[P], 8], 6, 2)))) > 1e-3,
    name & ": complex conjugation is not Ad(u) of SU(3)")
  expect(toDouble(deviation(trusted(Ad3, complexified(randomGroup(
    SpecialOrthogonalMatrix[P, 8], 18))))) > 1e-3,
    name & ": SO(8) is not Ad of SU(3)")
  expect(toDouble(deviation(trusted(AdU3, general(w)*
    flipped(Matrix[Complex[P], 9], 8, 9)))) > 1e-3,
    name & ": Ad(u) of U(3) fixes the center")
  expect(toDouble(deviation(trusted(AdSo3, -1.0*general(o)))) > 1e-3,
         name & ": -Ad(u) is not Ad of SO(3)")
  expect(toDouble(deviation(trusted(AdSo4, general(r)))) > 1e-3,
         name & ": a reflection is not in SO(4)")
  expect(toDouble(deviation(trusted(AdSp4, general(p)*
    flipped(Matrix[Complex[P], 10], 0, 10)))) > 1e-3,
    name & ": a reflection is not Ad of Sp(4)")

proc checkDeviations[P: static[int]]() {.untyped.} =
  type
    Su3 = SpecialUnitaryMatrix[P, 3]
    U3 = UnitaryMatrix[P, 3]
    Sp4 = SymplecticMatrix[P, 4]
    So3 = SpecialOrthogonalMatrix[P, 3]
  let
    name = "deviation " & $P
    tol = sqrt(tolerance(Complex[P]))
    u = randomGroup(Su3, 1)
    w = randomGroup(U3, 2)
    x = lieAlgebraProjection(randomGeneral(Su3, 3), Su3)
    o = randomGroup(So3, 4)
  expect(toDouble(deviation(u)) <= 100.0*tol, name & ": SU(3) element")
  expect(toDouble(deviation(w)) <= 100.0*tol, name & ": U(3) element")
  expect(toDouble(deviation(o)) <= 100.0*tol, name & ": SO(3) element")
  expect(toDouble(deviation(x)) <= 100.0*tol, name & ": su(3) element")
  expect(toDouble(deviation(representation(u, SpecialUnitaryMatrixIn[P, 8,
    Adjoint]))) <= 100.0*tol, name & ": SU(3) adjoint element")
  expect(toDouble(deviation(trusted(Su3, general(w)))) > 1e-3,
         name & ": U(3) is not SU(3)")
  expect(toDouble(deviation(trusted(Su3, 1.01*general(u)))) > 1e-3,
         name & ": a multiple is not unitary")
  expect(toDouble(deviation(trusted(Sp4, general(randomGroup(
    UnitaryMatrix[P, 4], 5))))) > 1e-3, name & ": U(4) is not Sp(4)")
  expect(toDouble(deviation(trusted(SpecialUnitaryAlgebraMatrix[P, 3],
    general(x) + makeComplex[P](0.1, 0.0)))) > 1e-3,
    name & ": a real diagonal is not in su(3)")

proc checkPrecisions[P: static[int]](samples: int) {.untyped.} =
  let p = " " & $P
  checkFundamental(SpecialUnitaryMatrix[P, 2], "SU(2)" & p, samples, true)
  checkFundamental(SpecialUnitaryMatrix[P, 3], "SU(3)" & p, samples, true)
  checkFundamental(SpecialUnitaryMatrix[P, 4], "SU(4)" & p, samples, true)
  checkFundamental(UnitaryMatrix[P, 1], "U(1)" & p, samples, true)
  checkFundamental(UnitaryMatrix[P, 3], "U(3)" & p, samples, true)
  checkFundamental(OrthogonalMatrix[P, 3], "O(3)" & p, samples, true)
  checkFundamental(SpecialOrthogonalMatrix[P, 3], "SO(3)" & p, samples, true)
  checkFundamental(SpecialOrthogonalMatrix[P, 4], "SO(4)" & p, samples, true)
  checkFundamental(SymplecticMatrix[P, 4], "Sp(4)" & p, samples, true)
  checkFundamental(SymplecticMatrix[P, 6], "Sp(6)" & p, samples, true)
  checkHaar(SpecialUnitaryMatrixIn[P, 8, Adjoint], "SU(3) adjoint" & p, 1)
  checkHaar(SymplecticMatrixIn[P, 5, TwoIndexAntisymmetric],
            "Sp(4) antisymmetric" & p, 1)
  checkAlgebra(SpecialUnitaryMatrix[P, 3], "su(3)" & p, samples)
  checkAlgebra(SymplecticMatrix[P, 4], "sp(4)" & p, samples)
  checkAlgebra(SpecialOrthogonalMatrix[P, 3], "so(3)" & p, samples)
  checkDeviations[P]()
  checkAdjointDeviations[P]()

remix.init()
checkPrecisions[D](4000)
checkPrecisions[S](1000)
checkPrecisions[H](400)
finish("random")
remix.finalize()
