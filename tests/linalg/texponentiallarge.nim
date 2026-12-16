#[
file: tests/linalg/texponentiallarge.nim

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

## The exponentials of exponentials.nim for matrices of size 8, which take
## the general method, in double and single precision, and for groups in
## half precision, which compute in double, against
## references in 34 digits (exponentialcases.nim, written by
## exponentialcases.py). Each is computed in a packed loop by the method of its
## algebra and by the general method, and in a dense loop one site at a time;
## all must agree with the reference to a few hundred roundings per unit of
## norm. Every algebra of size 8 takes the general method, so its packed loop
## computes that once. A build in which the general method stops below 8 × 8
## (see largestGeneralExp) has only the cases in half precision. See
## exponentialchecks.nim.

import qremix
import qremix/linalg/exponentials
import exponentialcases
import exponentialchecks

proc run() =
  let l = newLattice([4, 4, 4, 4])
  when 8 <= largestGeneralExp:
    checkValues(l, SpecialUnitaryAlgebraMatrix[D, 8], Su8,
                "su(8) D", 100.0, Once)
    checkValues(l, UnitaryAlgebraMatrix[D, 8], U8, "u(8) D", 100.0, Once)
    checkValues(l, SpecialOrthogonalAlgebraMatrix[D, 8], So8,
                "so(8) D", 100.0, Once)
    checkValues(l, SymplecticAlgebraMatrix[D, 8], Sp8, "sp(8) D", 100.0, Once)
    checkValues(
      l, SpecialUnitaryAlgebraMatrixIn[D, 8, Adjoint], Su3adjoint8,
      "adjoint su(3) D", 100.0, Once
    )
    checkValues(l, Matrix[Complex[D], 8], General8, "general 8 D", 100.0, Once)
    checkValues(l, SpecialUnitaryAlgebraMatrix[S, 8], Su8,
                "su(8) S", 100.0, Once)
    checkValues(l, UnitaryAlgebraMatrix[S, 8], U8, "u(8) S", 100.0, Once)
    checkValues(l, SpecialOrthogonalAlgebraMatrix[S, 8], So8,
                "so(8) S", 100.0, Once)
    checkValues(l, SymplecticAlgebraMatrix[S, 8], Sp8, "sp(8) S", 100.0, Once)
    checkValues(
      l, SpecialUnitaryAlgebraMatrixIn[S, 8, Adjoint], Su3adjoint8,
      "adjoint su(3) S", 100.0, Once
    )
    checkValues(l, Matrix[Complex[S], 8], General8, "general 8 S", 100.0, Once)
  else:
    print "texponentiallarge: no 8 × 8 cases, as the general method stops ",
      "at ", largestGeneralExp, " × ", largestGeneralExp, " in this build"
  checkValues(l, SpecialUnitaryAlgebraMatrix[H, 2], Su2, "su(2) H", 100.0)
  checkValues(l, SpecialUnitaryAlgebraMatrix[H, 3], Su3, "su(3) H", 100.0)
  checkValues(l, UnitaryAlgebraMatrix[H, 3], U3, "u(3) H", 100.0)
  checkValues(l, SpecialOrthogonalAlgebraMatrix[H, 3], So3, "so(3) H", 100.0)
  checkValues(l, SymplecticAlgebraMatrix[H, 4], Sp4, "sp(4) H", 100.0)
  checkValues(l, SpecialUnitaryAlgebraMatrix[H, 4], Su4, "su(4) H", 100.0)
  require(failures() == 0, "texponentiallarge: some checks failed")
  print "texponentiallarge: every exponential agrees with its reference"

remix.init()
run()
remix.finalize()
