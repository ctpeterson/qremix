#[
file: tests/linalg/tgeneratorsprecision.nim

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

## The checks of generatorchecks.nim in single and half precision, for a
## matrix of each group in its fundamental representation and of each other
## representation, the traceless and Ω-traceless bases of the two-index
## representations of SO(n) and Sp(2n) among them. tgenerators.nim checks
## every group and representation in double precision.

import qremix
import generatorchecks

proc checkPrecisions[P: static[int]]() {.untyped.} =
  let p = $P
  checkAlgebra(SpecialUnitaryMatrix[P, 3], "SU(3) " & p)
  checkAlgebra(UnitaryMatrix[P, 3], "U(3) " & p)
  checkAlgebra(SpecialOrthogonalMatrix[P, 3], "SO(3) " & p)
  checkAlgebra(OrthogonalMatrix[P, 4], "O(4) " & p)
  checkAlgebra(SymplecticMatrix[P, 4], "Sp(4) " & p)
  checkAlgebra(SpecialUnitaryMatrixIn[P, 8, Adjoint], "SU(3) adjoint " & p)
  checkAlgebra(SpecialUnitaryMatrixIn[P, 6, TwoIndexSymmetric],
               "SU(3) symmetric " & p)
  checkAlgebra(SpecialUnitaryMatrixIn[P, 6, TwoIndexAntisymmetric],
               "SU(4) antisymmetric " & p)
  checkAlgebra(SpecialOrthogonalMatrixIn[P, 5, TwoIndexSymmetric],
               "SO(3) symmetric " & p)
  checkAlgebra(SymplecticMatrixIn[P, 5, TwoIndexAntisymmetric],
               "Sp(4) antisymmetric " & p)

remix.init()
checkPrecisions[S]()
checkPrecisions[H]()
finish("generators, single and half")
remix.finalize()
