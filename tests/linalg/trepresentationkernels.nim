#[
file: tests/linalg/trepresentationkernels.nim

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

## The kernels of representationkernels.nim against the general kernels of
## representationmaps.nim, which read the sparse bases: Ad, its derivative
## and ad of U(n), SU(n), O(n) and SO(n), and the two-index maps of U(n) and
## SU(n), of general matrices, so that the two are the same functions and
## not only the same on the group. At one site, in double precision for
## every size and in single and half precision for SU(3).

import qremix
import qremix/linalg/scalars
import qremix/linalg/algebrabases
import qremix/linalg/representationmaps
import qremix/linalg/representationkernels
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import algebracases

proc compareAdjoint[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  name: string
) {.untyped.} =
  const k = algebraDimension(TaggedMatrix[T, N, G])
  type R = typeof(realComponent(default(T)))
  let
    u = randomGeneral(TaggedMatrix[T, N, G], 1)
    du = randomGeneral(TaggedMatrix[T, N, G], 2)
    x = randomGeneral(TaggedMatrix[T, N, G], 3)
  var
    a = default(Matrix[R, k])
    b = default(Matrix[R, k])
    c = default(Matrix[T, k])
    d = default(Matrix[T, k])
  adjointGroupSparseInto(a, G, u)
  adjointStructuredInto(b, G, GroupProduct, u, u)
  expect(near(a, b), name & ": Ad")
  adjointGroupSparseInto(c, G, u)
  adjointStructuredInto(d, G, GroupProduct, u, u)
  expect(near(c, d), name & ": Ad, complex")
  adjointGroupTangentSparseInto(a, G, u, du)
  adjointStructuredInto(b, G, TangentProduct, u, du)
  expect(near(a, b), name & ": Ad tangent")
  for antihermitian in [true, false]:
    adjointAlgebraSparseInto(a, G, x, antihermitian)
    adjointAlgebraStructuredInto(b, G, x, antihermitian)
    expect(near(a, b), name & ": ad " & $antihermitian)
    adjointAlgebraSparseInto(c, G, x, antihermitian)
    adjointAlgebraStructuredInto(d, G, x, antihermitian)
    expect(near(c, d), name & ": ad, complex " & $antihermitian)
  when groupKind(G) == SpecialUnitaryGroup and N <= 3:
    # On the algebra, as the structure constants see only its coordinates
    let y = lieAlgebraProjection(x, TaggedMatrix[T, N, G])
    for antihermitian in [true, false]:
      let z = if antihermitian: general(y) else: general(x)
      adjointAlgebraSparseInto(a, G, z, antihermitian)
      adjointAlgebraSmallInto(b, G, z, antihermitian)
      expect(near(a, b), name & ": ad by f " & $antihermitian)
      adjointAlgebraSparseInto(c, G, z, antihermitian)
      adjointAlgebraSmallInto(d, G, z, antihermitian)
      expect(near(c, d), name & ": ad by f, complex " & $antihermitian)

proc compareTwoIndex[T; N: static[int]; G; H](
  m: typedesc[TaggedMatrix[T, N, G]];
  tag: typedesc[H];
  name: string
) {.untyped.} =
  const k = representationSize(groupKind(G), representationKind(H), N)
  let
    u = randomGeneral(TaggedMatrix[T, N, G], 4)
    du = randomGeneral(TaggedMatrix[T, N, G], 5)
    x = randomGeneral(TaggedMatrix[T, N, G], 6)
  var
    a = default(Matrix[T, k])
    b = default(Matrix[T, k])
  twoIndexGroupSparseInto(a, H, u)
  twoIndexStructuredInto(b, H, GroupProduct, u, u)
  expect(near(a, b), name & ": group")
  twoIndexGroupTangentSparseInto(a, H, u, du)
  twoIndexStructuredInto(b, H, TangentProduct, u, du)
  expect(near(a, b), name & ": tangent")
  twoIndexAlgebraSparseInto(a, H, x)
  twoIndexAlgebraStructuredInto(b, H, x)
  expect(near(a, b), name & ": algebra")

proc compareUnitary[T; N: static[int]; G; A, B](
  m: typedesc[TaggedMatrix[T, N, G]];
  symmetric: typedesc[A];
  antisymmetric: typedesc[B];
  name: string
) {.untyped.} =
  compareAdjoint(m, name)
  compareTwoIndex(m, A, name & " symmetric")
  compareTwoIndex(m, B, name & " antisymmetric")

proc run() =
  type
    SuS = SpecialUnitary[TwoIndexSymmetric]
    SuA = SpecialUnitary[TwoIndexAntisymmetric]
    US = Unitary[TwoIndexSymmetric]
    UA = Unitary[TwoIndexAntisymmetric]
  compareUnitary(SpecialUnitaryMatrix[D, 2], SuS, SuA, "SU(2)")
  compareUnitary(SpecialUnitaryMatrix[D, 3], SuS, SuA, "SU(3)")
  compareUnitary(SpecialUnitaryMatrix[D, 4], SuS, SuA, "SU(4)")
  compareUnitary(SpecialUnitaryMatrix[D, 5], SuS, SuA, "SU(5)")
  compareAdjoint(UnitaryMatrix[D, 1], "U(1)")
  compareTwoIndex(UnitaryMatrix[D, 1], US, "U(1) symmetric")
  compareUnitary(UnitaryMatrix[D, 2], US, UA, "U(2)")
  compareUnitary(UnitaryMatrix[D, 3], US, UA, "U(3)")
  compareAdjoint(SpecialOrthogonalMatrix[D, 2], "SO(2)")
  compareAdjoint(SpecialOrthogonalMatrix[D, 3], "SO(3)")
  compareAdjoint(SpecialOrthogonalMatrix[D, 4], "SO(4)")
  compareAdjoint(OrthogonalMatrix[D, 5], "O(5)")
  compareUnitary(SpecialUnitaryMatrix[S, 3], SuS, SuA, "SU(3) single")
  compareUnitary(SpecialUnitaryMatrix[H, 3], SuS, SuA, "SU(3) half")
  compareAdjoint(SpecialOrthogonalMatrix[S, 3], "SO(3) single")

remix.init()
run()
finish("representation kernels")
remix.finalize()
