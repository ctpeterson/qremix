#[
file: tests/linalg/talgebraflops.nim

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

## The operation counts of the algebra modules: values counted by hand from
## the kernels, for small groups, and a count for every function of every
## group and representation, positive where the function computes.

import qremix
import qremix/linalg/algebraprojections
import qremix/linalg/representations
import qremix/linalg/adjoint
import qremix/linalg/subgroups
import qremix/linalg/compressed
import qremix/linalg/random
import qremix/linalg/deviation
import algebracases

proc checkCounts[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  name: string
) {.untyped.} =
  ## Every count of a group type m, of its algebra and of its fundamental
  ## representation is positive
  type A = TaggedMatrix[T, N, Algebra[G]]
  let counts = [
    coordinatesFlops(A), coordinatesTangentFlops(A),
    coordinatesCotangentFlops(A), fromCoordinatesFlops(m),
    fromCoordinatesTangentFlops(m), fromCoordinatesCotangentFlops(m),
    lieAlgebraProjectionFlops(m), lieAlgebraProjectionFlops(A),
    lieAlgebraProjectionFlops(Matrix[T, N], m),
    lieAlgebraProjectionTangentFlops(m),
    lieAlgebraProjectionCotangentFlops(Matrix[T, N], m),
    haarFlops(m), haarFromGaussianFlops(m), gaussianAlgebraFlops(m),
    deviationFlops(m), deviationFlops(A)]
  for i in 0..<counts.len:
    expect(counts[i] > 0, name & ": count " & $i & " is " & $counts[i])

proc run() =
  type
    C = Complex[D]
    Su2 = SpecialUnitaryMatrix[D, 2]
    Su3 = SpecialUnitaryMatrix[D, 3]
    A3 = SpecialUnitaryAlgebraMatrix[D, 3]
    So3 = SpecialOrthogonalMatrix[D, 3]
    Sp4 = SymplecticMatrix[D, 4]
    U1 = UnitaryMatrix[D, 1]
  # By hand: SU(3) projection, 6 entries of a complex subtract and a real
  # scale and the trace (2n); coordinates, 3 pairs of 2 and 2 Cartans of 4
  expect(lieAlgebraProjectionFlops(Su3) == 30, "SU(3) projection")
  expect(coordinatesFlops(A3) == 14, "su(3) coordinates")
  expect(fromCoordinatesFlops(Su3) == 14, "su(3) fromCoordinates")
  expect(lieAlgebraProjectionFlops(So3) == 12, "SO(3) projection")
  expect(coordinatesFlops(SpecialOrthogonalAlgebraMatrix[D, 3]) == 3,
         "so(3) coordinates")
  expect(lieAlgebraProjectionFlops(Sp4) == 96, "Sp(4) projection")
  expect(fromCoordinatesFlops(Sp4) == 10, "sp(4) fromCoordinates")
  expect(lieAlgebraProjectionFlops(U1) == 4, "U(1) projection")
  # Ad of SU(2), by representationkernels.nim: the pair column (two
  # products and 4 adds for the pair, a product, and 14 for the Cartan
  # row), the Cartan column (a product and 14), the 4 moduli (3 each) and
  # its Cartan row (13)
  expect(adjointActionFlops(Su2) == 36 + 20 + 12 + 13, "SU(2) Ad")
  expect(adjointActionFlops(Su3) == 246 + 102 + 27 + 45, "SU(3) Ad")
  # ad of su(3): its coordinates (14) and the structure constants (52)
  expect(adjointActionFlops(A3) == 14 + 52, "su(3) ad")
  # Ad of SO(3): 3 by 3 minors, 2 multiplies and an add each
  expect(adjointActionFlops(So3) == 27, "SO(3) Ad")
  # The symmetric representation of SU(3): 9 permanents of 2 complex
  # multiplies and an add, 18 entries of a multiply and a scale, and 9
  # squares
  expect(representationFlops(Su3, SpecialUnitaryMatrixIn[D, 6,
           TwoIndexSymmetric]) == 126 + 144 + 54, "SU(3) symmetric")
  expect(representationFlops(Su3, Su3) == 0, "SU(3) fundamental")
  # Haar: SU(2) two moduli, a square root, an inverse and two scales;
  # Sp(4) two columns of the quaternionic Gram-Schmidt
  expect(haarFlops(Su2) == 13, "SU(2) Haar")
  expect(haarFlops(Sp4) == 306, "Sp(4) Haar")
  # Deviation of SU(3): u†u (198), less one (18), squares (36), the
  # determinant (64) less one and squared (6), the square root
  expect(deviationFlops(Su3) == 323, "SU(3) deviation")
  expect(deviationFlops(A3) == 85, "su(3) deviation")
  # Deviation of Ad of SU(3): r†r less one, squared (4352), the imaginary
  # parts (128), 20 extensions Φ of 414 each and 9 matrix units of 524
  # each (12996), the square root
  expect(deviationFlops(SpecialUnitaryMatrixIn[D, 8, Adjoint]) == 17477,
         "SU(3) adjoint deviation")
  expect(deviationFlops(SpecialOrthogonalMatrixIn[D, 6, Adjoint]) >
         deviationFlops(OrthogonalMatrixIn[D, 6, Adjoint]),
         "SO(4) adjoint deviation has the determinant")
  expect(overrelaxationFlops(Su2) == 34, "overrelaxation")
  expect(reconstructedFlops(Vector[Real[D], 8]) > reconstructedFlops(
    Vector[C, 6]), "reconstruction from 8")
  const atCompileTime = adjointActionFlops(Su3)
  expect(atCompileTime == 420, "a constant")

  checkCounts(Su2, "SU(2)")
  checkCounts(Su3, "SU(3)")
  checkCounts(SpecialUnitaryMatrix[S, 4], "SU(4) single")
  checkCounts(UnitaryMatrix[D, 3], "U(3)")
  checkCounts(So3, "SO(3)")
  checkCounts(OrthogonalMatrix[D, 4], "O(4)")
  checkCounts(Sp4, "Sp(4)")
  checkCounts(SymplecticMatrix[D, 6], "Sp(6)")
  checkCounts(SpecialUnitaryMatrixIn[D, 8, Adjoint], "SU(3) adjoint")
  checkCounts(SpecialUnitaryMatrixIn[D, 6, TwoIndexSymmetric],
              "SU(3) symmetric")
  checkCounts(SymplecticMatrixIn[D, 5, TwoIndexAntisymmetric],
              "Sp(4) antisymmetric")
  checkCounts(SpecialOrthogonalMatrixIn[D, 3, Adjoint], "SO(3) adjoint")
  for (name, count) in [
      ("Ad tangent", adjointActionTangentFlops(Su3)),
      ("Ad cotangent", adjointActionCotangentFlops(Su3)),
      ("ad", adjointActionFlops(A3)),
      ("ad tangent", adjointActionTangentFlops(A3)),
      ("ad cotangent", adjointActionCotangentFlops(A3)),
      ("adjoint", representationFlops(Su3, SpecialUnitaryMatrixIn[D, 8,
                                                                Adjoint])),
      ("adjoint tangent", representationTangentFlops(Su3,
        SpecialUnitaryMatrixIn[D, 8, Adjoint])),
      ("adjoint cotangent", representationCotangentFlops(Su3,
        SpecialUnitaryMatrixIn[D, 8, Adjoint])),
      ("antisymmetric", representationFlops(A3, SpecialUnitaryMatrixIn[D, 3,
        TwoIndexAntisymmetric])),
      ("antisymmetric tangent", representationTangentFlops(A3,
        SpecialUnitaryMatrixIn[D, 3, TwoIndexAntisymmetric])),
      ("antisymmetric cotangent", representationCotangentFlops(A3,
        SpecialUnitaryMatrixIn[D, 3, TwoIndexAntisymmetric])),
      ("symmetric tangent", representationTangentFlops(Su3,
        SpecialUnitaryMatrixIn[D, 6, TwoIndexSymmetric])),
      ("symmetric cotangent", representationCotangentFlops(Su3,
        SpecialUnitaryMatrixIn[D, 6, TwoIndexSymmetric]))]:
    expect(count > 0, "SU(3) " & name & " is " & $count)

remix.init()
run()
finish("algebra flops")
remix.finalize()
