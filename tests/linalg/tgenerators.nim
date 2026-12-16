#[
file: tests/linalg/tgenerators.nim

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

## Generators, structure constants, coordinates and projections onto the
## algebras (generatorchecks.nim), for every group and representation and
## sizes from 1 to 15, at one site in double precision.
## tgeneratorsprecision.nim checks single and half precision.

import qremix
from qremix/linalg/algebrakernels import times
import generatorchecks

proc checkPrecisions[P: static[int]]() =
  let p = $P
  checkAlgebra(SpecialUnitaryMatrix[P, 2], "SU(2) " & p)
  checkAlgebra(SpecialUnitaryMatrix[P, 3], "SU(3) " & p)
  checkAlgebra(SpecialUnitaryMatrix[P, 4], "SU(4) " & p)
  checkAlgebra(SpecialUnitaryMatrix[P, 6], "SU(6) " & p)
  checkAlgebra(UnitaryMatrix[P, 1], "U(1) " & p)
  checkAlgebra(UnitaryMatrix[P, 3], "U(3) " & p)
  checkAlgebra(SpecialOrthogonalMatrix[P, 2], "SO(2) " & p)
  checkAlgebra(SpecialOrthogonalMatrix[P, 3], "SO(3) " & p)
  checkAlgebra(OrthogonalMatrix[P, 4], "O(4) " & p)
  checkAlgebra(SymplecticMatrix[P, 2], "Sp(2) " & p)
  checkAlgebra(SymplecticMatrix[P, 4], "Sp(4) " & p)
  checkAlgebra(SymplecticMatrix[P, 6], "Sp(6) " & p)
  checkAlgebra(SpecialUnitaryMatrixIn[P, 8, Adjoint], "SU(3) adjoint " & p)
  checkAlgebra(SpecialUnitaryMatrixIn[P, 15, Adjoint], "SU(4) adjoint " & p)
  checkAlgebra(UnitaryMatrixIn[P, 4, Adjoint], "U(2) adjoint " & p)
  checkAlgebra(SpecialOrthogonalMatrixIn[P, 3, Adjoint], "SO(3) adjoint " & p)
  checkAlgebra(SpecialOrthogonalMatrixIn[P, 6, Adjoint], "SO(4) adjoint " & p)
  checkAlgebra(SymplecticMatrixIn[P, 10, Adjoint], "Sp(4) adjoint " & p)
  checkAlgebra(SpecialUnitaryMatrixIn[P, 3, TwoIndexSymmetric],
               "SU(2) symmetric " & p)
  checkAlgebra(SpecialUnitaryMatrixIn[P, 6, TwoIndexSymmetric],
               "SU(3) symmetric " & p)
  checkAlgebra(SpecialUnitaryMatrixIn[P, 6, TwoIndexAntisymmetric],
               "SU(4) antisymmetric " & p)
  checkAlgebra(UnitaryMatrixIn[P, 3, TwoIndexAntisymmetric],
               "U(3) antisymmetric " & p)
  checkAlgebra(UnitaryMatrixIn[P, 6, TwoIndexSymmetric],
               "U(3) symmetric " & p)
  checkAlgebra(SpecialOrthogonalMatrixIn[P, 5, TwoIndexSymmetric],
               "SO(3) symmetric " & p)
  checkAlgebra(OrthogonalMatrixIn[P, 6, TwoIndexAntisymmetric],
               "O(4) antisymmetric " & p)
  checkAlgebra(SymplecticMatrixIn[P, 5, TwoIndexAntisymmetric],
               "Sp(4) antisymmetric " & p)
  checkAlgebra(SymplecticMatrixIn[P, 14, TwoIndexAntisymmetric],
               "Sp(6) antisymmetric " & p)
  checkAlgebra(SymplecticMatrixIn[P, 10, TwoIndexSymmetric],
               "Sp(4) symmetric " & p)

remix.init()
# Multiplication by i needs the complex branch of the generic kernel.
let rotated = times(makeComplex[D](1.0, 2.0), 0.0, 1.0)
require(rotated.re == -2.0 and rotated.im == 1.0,
        "generators: i times (1 + 2i) must be -2 + i")
checkPrecisions[D]()
finish("generators")
remix.finalize()
