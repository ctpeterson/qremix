#[
file: tests/linalg/texponentialtangents.nim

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

## The tangents and cotangents of exponentials.nim at the cases of
## exponentialcases.nim, along directions from a hash of the site, in packed
## loops: each tangent against the exponential of the block matrix
## [[x, e], [0, x]], whose upper right block it is, and each cotangent
## against the tangent by Re tr(σ† T(x, e)) = Re tr(C(x, σ)† e). In double
## precision for every group of size up to 4, which take their own
## tangents where they have closed forms, and in single precision for the
## closed forms. A build in which the general method stops below 8 × 8 (see
## largestGeneralExp) has no 4 × 4 cases. See exponentialchecks.nim.

import qremix
import qremix/linalg/exponentials
import exponentialcases
import exponentialchecks

proc run() =
  let l = newLattice([4, 4, 4, 4])
  type
    Two = Matrix[Complex[D], 2]
    Four = Matrix[Complex[D], 4]
    Six = Matrix[Complex[D], 6]
    Eight = Matrix[Complex[D], 8]
  checkTangents(
    l, SpecialUnitaryAlgebraMatrix[D, 2], Four, Su2,
    "su(2) D", 100.0
  )
  checkTangents(
    l, SpecialUnitaryAlgebraMatrix[D, 3], Six, Su3,
    "su(3) D", 100.0
  )
  when 8 <= largestGeneralExp:
    checkTangents(
      l, SpecialUnitaryAlgebraMatrix[D, 4], Eight, Su4,
      "su(4) D", 100.0
    )
  checkTangents(l, UnitaryAlgebraMatrix[D, 1], Two, U1, "u(1) D", 100.0)
  checkTangents(l, UnitaryAlgebraMatrix[D, 2], Four, U2, "u(2) D", 100.0)
  checkTangents(l, UnitaryAlgebraMatrix[D, 3], Six, U3, "u(3) D", 100.0)
  checkTangents(
    l, SpecialOrthogonalAlgebraMatrix[D, 3], Six, So3,
    "so(3) D", 100.0
  )
  when 8 <= largestGeneralExp:
    checkTangents(
      l, SpecialOrthogonalAlgebraMatrix[D, 4], Eight, So4,
      "so(4) D", 100.0
    )
  checkTangents(l, SymplecticAlgebraMatrix[D, 2], Four, Sp2, "sp(2) D", 100.0)
  when 8 <= largestGeneralExp:
    checkTangents(l, SymplecticAlgebraMatrix[D, 4], Eight, Sp4, "sp(4) D",
                  100.0)
  checkTangents(l, Matrix[Complex[D], 3], Six, General3, "general 3 D", 100.0)
  when 8 <= largestGeneralExp:
    checkTangents(l, Matrix[Real[D], 4], Eight, Real4, "real 4 D", 100.0)
  else:
    print "texponentialtangents: no 4 × 4 cases, as their references, ",
      "exponentials of 8 × 8 blocks, would need the general method above ",
      largestGeneralExp, " × ", largestGeneralExp, " in this build"
  checkTangents(
    l, SpecialUnitaryAlgebraMatrix[S, 2], Four, Su2,
    "su(2) S", 100.0
  )
  checkTangents(
    l, SpecialUnitaryAlgebraMatrix[S, 3], Six, Su3,
    "su(3) S", 100.0
  )
  checkTangents(l, UnitaryAlgebraMatrix[S, 3], Six, U3, "u(3) S", 100.0)
  checkTangents(l, Matrix[Complex[S], 3], Six, General3, "general 3 S", 100.0)
  require(failures() == 0, "texponentialtangents: some checks failed")
  print "texponentialtangents: every tangent and cotangent agrees"

remix.init()
run()
remix.finalize()
