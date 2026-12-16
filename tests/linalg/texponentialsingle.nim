#[
file: tests/linalg/texponentialsingle.nim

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

## The exponentials of exponentials.nim in single precision, for every group
## of QrEmiX in the sizes up to 4, which take the closed forms, and general
## complex and real matrices of size 1 to 4, against
## references in 34 digits (exponentialcases.nim, written by
## exponentialcases.py). Each is computed in a packed loop by the method of its
## algebra and by the general method, and in a dense loop one site at a time;
## all must agree with the reference to a few hundred roundings per unit of
## norm. See exponentialchecks.nim.

import qremix
import exponentialcases
import exponentialchecks

proc run() =
  let l = newLattice([4, 4, 4, 4])
  checkValues(l, SpecialUnitaryAlgebraMatrix[S, 2], Su2, "su(2) S", 100.0)
  checkValues(l, SpecialUnitaryAlgebraMatrix[S, 3], Su3, "su(3) S", 100.0)
  checkValues(l, SpecialUnitaryAlgebraMatrix[S, 4], Su4, "su(4) S", 100.0)
  checkValues(l, UnitaryAlgebraMatrix[S, 1], U1, "u(1) S", 100.0)
  checkValues(l, UnitaryAlgebraMatrix[S, 2], U2, "u(2) S", 100.0)
  checkValues(l, UnitaryAlgebraMatrix[S, 3], U3, "u(3) S", 100.0)
  checkValues(l, UnitaryAlgebraMatrix[S, 4], U4, "u(4) S", 100.0)
  checkValues(l, SpecialOrthogonalAlgebraMatrix[S, 2], So2, "so(2) S", 100.0)
  checkValues(l, SpecialOrthogonalAlgebraMatrix[S, 3], So3, "so(3) S", 100.0)
  checkValues(l, SpecialOrthogonalAlgebraMatrix[S, 4], So4, "so(4) S", 100.0)
  checkValues(l, OrthogonalAlgebraMatrix[S, 3], So3, "o(3) S", 100.0)
  checkValues(l, SymplecticAlgebraMatrix[S, 2], Sp2, "sp(2) S", 100.0)
  checkValues(l, SymplecticAlgebraMatrix[S, 4], Sp4, "sp(4) S", 100.0)
  checkValues(
    l, SpecialSymplecticAlgebraMatrix[S, 4], Sp4,
    "special sp(4) S", 100.0
  )
  checkValues(
    l, SpecialUnitaryAlgebraMatrixIn[S, 3, Adjoint], Su2adjoint3,
    "adjoint su(2) S", 100.0
  )
  checkValues(l, Matrix[Complex[S], 1], General1, "general 1 S", 100.0)
  checkValues(l, Matrix[Complex[S], 2], General2, "general 2 S", 100.0)
  checkValues(l, Matrix[Complex[S], 3], General3, "general 3 S", 100.0)
  checkValues(l, Matrix[Complex[S], 4], General4, "general 4 S", 100.0)
  checkValues(l, Matrix[Real[S], 3], Real3, "real 3 S", 100.0)
  checkValues(l, Matrix[Real[S], 4], Real4, "real 4 S", 100.0)
  require(failures() == 0, "texponentialsingle: some checks failed")
  print "texponentialsingle: every exponential agrees with its reference"

remix.init()
run()
remix.finalize()
