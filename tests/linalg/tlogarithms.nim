#[
file: tests/linalg/tlogarithms.nim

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

## The logarithms of logarithms.nim in double precision against references in
## 34 digits (exponentialcases.nim): of the exponentials of the algebra cases
## for groups, and of the cases themselves for general matrices, with their
## tangents through exp and their cotangents by the adjoint identity, in
## packed and dense loops. Derivatives are checked to 2000 roundings for
## groups, as the square roots lose accuracy near eigenvalues -1, and to 10⁶
## for general matrices, whose cases include non-normal ones of norm 100.
## See exponentialchecks.nim.

import qremix
import exponentialcases
import exponentialchecks

proc run() =
  let l = newLattice([4, 4, 4, 4])
  checkLogs(l, SpecialUnitaryMatrix[D, 2], Su2, "SU(2) D", 100.0, 2000.0)
  checkLogs(l, SpecialUnitaryMatrix[D, 3], Su3, "SU(3) D", 100.0, 2000.0)
  checkLogs(l, SpecialUnitaryMatrix[D, 4], Su4, "SU(4) D", 100.0, 2000.0)
  checkLogs(l, UnitaryMatrix[D, 1], U1, "U(1) D", 100.0, 2000.0)
  checkLogs(l, UnitaryMatrix[D, 3], U3, "U(3) D", 100.0, 2000.0)
  checkLogs(l, SpecialOrthogonalMatrix[D, 2], So2, "SO(2) D", 100.0, 2000.0)
  checkLogs(l, SpecialOrthogonalMatrix[D, 3], So3, "SO(3) D", 100.0, 2000.0)
  checkLogs(l, SpecialOrthogonalMatrix[D, 4], So4, "SO(4) D", 100.0, 2000.0)
  checkLogs(l, SymplecticMatrix[D, 4], Sp4, "Sp(4) D", 100.0, 2000.0)
  checkLogs(l, Matrix[Complex[D], 2], General2, "general 2 D", 100.0, 1e6)
  checkLogs(l, Matrix[Complex[D], 3], General3, "general 3 D", 100.0, 1e6)
  checkLogs(l, Matrix[Real[D], 3], Real3, "real 3 D", 100.0, 1e6)
  require(failures() == 0, "tlogarithms: some checks failed")
  print "tlogarithms: every logarithm agrees with its reference"

remix.init()
run()
remix.finalize()
