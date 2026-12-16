#[
file: tests/linalg/trepresentations.nim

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

## The representations of group and algebra elements, and the adjoint
## actions on coordinates (representationchecks.nim), for every group and
## representation, at one site in double precision.
## trepresentationsprecision.nim checks single and half precision.

import qremix
import representationchecks

proc checkPrecisions[P: static[int]]() {.untyped.} =
  let p = " " & $P
  type
    Su2 = SpecialUnitaryMatrix[P, 2]
    Su3 = SpecialUnitaryMatrix[P, 3]
    Su4 = SpecialUnitaryMatrix[P, 4]
    U3 = UnitaryMatrix[P, 3]
    So3 = SpecialOrthogonalMatrix[P, 3]
    O4 = OrthogonalMatrix[P, 4]
    Sp4 = SymplecticMatrix[P, 4]
    Sp6 = SymplecticMatrix[P, 6]
  checkRepresentation(Su3, Su3, "SU(3) fundamental" & p)
  checkRepresentation(Su2, SpecialUnitaryMatrixIn[P, 3, Adjoint],
                      "SU(2) adjoint" & p)
  checkRepresentation(Su3, SpecialUnitaryMatrixIn[P, 8, Adjoint],
                      "SU(3) adjoint" & p)
  checkRepresentation(Su4, SpecialUnitaryMatrixIn[P, 15, Adjoint],
                      "SU(4) adjoint" & p)
  checkRepresentation(Su3, SpecialUnitaryMatrixIn[P, 6, TwoIndexSymmetric],
                      "SU(3) symmetric" & p)
  checkRepresentation(Su4, SpecialUnitaryMatrixIn[P, 6, TwoIndexAntisymmetric],
                      "SU(4) antisymmetric" & p)
  checkRepresentation(U3, UnitaryMatrixIn[P, 9, Adjoint], "U(3) adjoint" & p)
  checkRepresentation(U3, UnitaryMatrixIn[P, 6, TwoIndexSymmetric],
                      "U(3) symmetric" & p)
  checkRepresentation(So3, SpecialOrthogonalMatrixIn[P, 3, Adjoint],
                      "SO(3) adjoint" & p)
  checkRepresentation(So3, SpecialOrthogonalMatrixIn[P, 5, TwoIndexSymmetric],
                      "SO(3) symmetric" & p)
  checkRepresentation(O4, OrthogonalMatrixIn[P, 6, TwoIndexAntisymmetric],
                      "O(4) antisymmetric" & p)
  checkRepresentation(O4, OrthogonalMatrixIn[P, 9, TwoIndexSymmetric],
                      "O(4) symmetric" & p)
  checkRepresentation(Sp4, SymplecticMatrixIn[P, 10, Adjoint],
                      "Sp(4) adjoint" & p)
  checkRepresentation(Sp4, SymplecticMatrixIn[P, 5, TwoIndexAntisymmetric],
                      "Sp(4) antisymmetric" & p)
  checkRepresentation(Sp6, SymplecticMatrixIn[P, 14, TwoIndexAntisymmetric],
                      "Sp(6) antisymmetric" & p)
  checkRepresentation(Sp4, SymplecticMatrixIn[P, 10, TwoIndexSymmetric],
                      "Sp(4) symmetric" & p)
  checkAdjoint(Su2, "SU(2)" & p)
  checkAdjoint(Su3, "SU(3)" & p)
  checkAdjoint(SpecialUnitaryMatrix[P, 6], "SU(6)" & p)
  checkAdjoint(U3, "U(3)" & p)
  checkAdjoint(So3, "SO(3)" & p)
  checkAdjoint(O4, "O(4)" & p)
  checkAdjoint(Sp4, "Sp(4)" & p)

remix.init()
checkPrecisions[D]()
finish("representations")
remix.finalize()
