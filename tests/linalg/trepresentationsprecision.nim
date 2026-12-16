#[
file: tests/linalg/trepresentationsprecision.nim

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

## The checks of representationchecks.nim in single and half precision: a
## representation of each group and each representation, the traceless and
## Ω-traceless bases of SO(n) and Sp(2n) among them, and the adjoint
## actions of a unitary, an orthogonal and a symplectic group, whose kernels
## differ. trepresentations.nim checks every case in double precision.

import qremix
import representationchecks

proc checkPrecisions[P: static[int]]() {.untyped.} =
  let p = " " & $P
  type
    Su3 = SpecialUnitaryMatrix[P, 3]
    So3 = SpecialOrthogonalMatrix[P, 3]
    Sp4 = SymplecticMatrix[P, 4]
  checkRepresentation(Su3, SpecialUnitaryMatrixIn[P, 8, Adjoint],
                      "SU(3) adjoint" & p)
  checkRepresentation(Su3, SpecialUnitaryMatrixIn[P, 6, TwoIndexSymmetric],
                      "SU(3) symmetric" & p)
  checkRepresentation(SpecialUnitaryMatrix[P, 4],
                      SpecialUnitaryMatrixIn[P, 6, TwoIndexAntisymmetric],
                      "SU(4) antisymmetric" & p)
  checkRepresentation(UnitaryMatrix[P, 3], UnitaryMatrixIn[P, 9, Adjoint],
                      "U(3) adjoint" & p)
  checkRepresentation(So3, SpecialOrthogonalMatrixIn[P, 5, TwoIndexSymmetric],
                      "SO(3) symmetric" & p)
  checkRepresentation(OrthogonalMatrix[P, 4],
                      OrthogonalMatrixIn[P, 6, TwoIndexAntisymmetric],
                      "O(4) antisymmetric" & p)
  checkRepresentation(Sp4, SymplecticMatrixIn[P, 5, TwoIndexAntisymmetric],
                      "Sp(4) antisymmetric" & p)
  checkAdjoint(Su3, "SU(3)" & p)
  checkAdjoint(So3, "SO(3)" & p)
  checkAdjoint(Sp4, "Sp(4)" & p)

remix.init()
checkPrecisions[S]()
checkPrecisions[H]()
finish("representations, single and half")
remix.finalize()
