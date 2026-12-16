#[
file: tests/linalg/texponentialflops.nim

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

## The operation counts of exponentials.nim, logarithms.nim,
## expderivatives.nim, cayley.nim and powers.nim for several types: each
## compiles and is positive, each derivative counts at least as much as its
## function, and the counts grow with the steps that depend on the matrix.

import qremix
import qremix/linalg/exponentials
import qremix/linalg/logarithms
import qremix/linalg/expderivatives
import qremix/linalg/cayley
import qremix/linalg/powers
import exponentialchecks

proc checkGroup[E; N: static[int]; G](
  m: typedesc[TaggedMatrix[E, N, G]];
  name: string
) {.untyped.} =
  type
    U = TaggedMatrix[E, N, G]
    X = TaggedMatrix[E, N, Algebra[G]]
  let
    counts = [
      expFlops(X), expTangentFlops(X), expCotangentFlops(X),
      logFlops(U), logTangentFlops(U), logCotangentFlops(U),
      logFlops(U, 3, 6), logTangentFlops(U, 3, 6, true),
      powerFlops(U), powerTangentFlops(U), powerCotangentFlops(U),
      geodesicFlops(U), geodesicTangentFlops(U), geodesicCotangentFlops(U),
      cayleyFlops(X), cayleyTangentFlops(X), cayleyCotangentFlops(X),
      cayleyInverseFlops(U), cayleyInverseTangentFlops(U),
      cayleyInverseCotangentFlops(U), dcayFlops(X), dcayInverseFlops(X),
      dexpFlops(X), dexpInverseFlops(X), dexpCoordinatesFlops(X),
      dexpInverseCoordinatesFlops(X), expSecondTangentFlops(X)
    ]
    names = [
      "exp", "expTangent", "expCotangent", "log", "logTangent",
      "logCotangent", "log with 3 roots of 6 steps",
      "logTangent with 3 roots of 6 steps, moved", "power", "powerTangent",
      "powerCotangent", "geodesic", "geodesicTangent", "geodesicCotangent",
      "cayley", "cayleyTangent", "cayleyCotangent", "cayleyInverse",
      "cayleyInverseTangent", "cayleyInverseCotangent", "dcay",
      "dcayInverse", "dexp", "dexpInverse", "dexpCoordinates",
      "dexpInverseCoordinates", "expSecondTangent"
    ]
  for k in 0..<counts.len:
    expect(counts[k] > 0, name & " " & names[k] & ": " & $counts[k])
  expect(counts[4] >= counts[3], name & ": logTangent below log")
  expect(N == 2 or counts[6] > counts[3],
         name & ": log not growing with its roots")
  expect(counts[7] > counts[4], name & ": logTangent not growing")
  expect(counts[9] >= counts[8], name & ": powerTangent below power")
  expect(counts[12] >= counts[11], name & ": geodesicTangent below geodesic")
  expect(counts[23] >= counts[22] div 4, name & ": dexpInverse too small")
  expect(expFlops(Matrix[E, N], 4) > expFlops(Matrix[E, N]),
         name & ": exp not growing with its squarings")
  var line = name & ":"
  for k in 0..<counts.len: line &= " " & names[k] & " " & $counts[k] & ","
  print line

proc checkJacobian[E; N: static[int]; G](
  m: typedesc[TaggedMatrix[E, N, G]];
  name: string
) {.untyped.} =
  let
    value = expProjectionLogJacobianFlops(m)
    tangent = expProjectionLogJacobianTangentFlops(m)
    cotangent = expProjectionLogJacobianCotangentFlops(m)
  expect(value > 0 and tangent > value and cotangent > value,
         name & " log-Jacobian counts " & $value & ", " & $tangent & ", " &
         $cotangent)
  print name, ": expProjectionLogJacobian ", value, ", tangent ", tangent,
    ", cotangent ", cotangent

proc run() =
  checkGroup(SpecialUnitaryMatrix[D, 2], "SU(2) D")
  checkGroup(SpecialUnitaryMatrix[D, 3], "SU(3) D")
  checkGroup(SpecialUnitaryMatrix[S, 3], "SU(3) S")
  checkGroup(SpecialUnitaryMatrix[D, 4], "SU(4) D")
  checkGroup(UnitaryMatrix[D, 3], "U(3) D")
  checkGroup(SpecialOrthogonalMatrix[D, 3], "SO(3) D")
  checkGroup(SymplecticMatrix[D, 4], "Sp(4) D")
  checkJacobian(SpecialUnitaryMatrix[D, 3], "SU(3) D")
  checkJacobian(SpecialUnitaryMatrix[D, 2], "SU(2) D")
  checkJacobian(SpecialUnitaryMatrix[D, 5], "SU(5) D")
  checkJacobian(SpecialUnitaryMatrix[D, 8], "SU(8) D")
  print "general 3 D: exp ", expFlops(Matrix[Complex[D], 3]), ", log ",
    logFlops(Matrix[Complex[D], 3]), ", power ",
    powerFlops(Matrix[Complex[D], 3]), ", cayley ",
    cayleyFlops(Matrix[Complex[D], 3])
  require(failures() == 0, "texponentialflops: some checks failed")
  print "texponentialflops: every count compiles and is consistent"

remix.init()
run()
remix.finalize()
