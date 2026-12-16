#[
file: tests/linalg/tsubgroups.nim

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

## SU(2) subgroups and compressed SU(3), with no exponential. An embedded
## element of SU(2) is in the group, and applySubgroup is the product with
## it; the extracted part sees the action of every element of the subgroup,
## and overrelaxation keeps that action, is in SU(2), and undoes itself.
## Compressed matrices come back from 12 numbers exactly and from 8 to
## rounding, the unit matrix included. At one site, in double, single and
## half precision.

import std/math
import qremix
import qremix/linalg/scalars
import qremix/linalg/subgroups
import qremix/linalg/compressed
import qremix/linalg/deviation
import algebracases

func retrace[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): float64 {.untyped.} =
  ## Re tr(a b)
  toDouble(realComponent(trace(general(a)*general(b))))

proc checkSubgroups[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  name: string
) {.untyped.} =
  type Su2 = TaggedMatrix[T, 2, SpecialUnitary[Fundamental]]
  let
    w = randomGeneral(TaggedMatrix[T, N, G], 1)
    u = randomGroup(TaggedMatrix[T, N, G], 2)
    tol = tolerance(T)
  for k in 0..<subgroupCount(TaggedMatrix[T, N, G]):
    let
      a = randomGroup(Su2, 10 + k)
      b = randomGroup(Su2, 20 + k)
      ea = embedSubgroup(a, k, TaggedMatrix[T, N, G])
      eb = embedSubgroup(b, k, TaggedMatrix[T, N, G])
      q = extractSubgroup(w, k, TaggedMatrix[T, N, G])
      label = name & " subgroup " & $k
    expect(toDouble(deviation(ea)) <= 10.0*sqrt(tol), label & ": embedded")
    expect(near(applySubgroup(a, k, u), general(ea)*general(u)),
           label & ": applied")
    let
      left = retrace(ea, w) - retrace(eb, w)
      right = retrace(a, q) - retrace(b, q)
    expect(near(left, right, left, tol), label & ": extracted")
    expect(near(q.data[1][0], -conj(q.data[0][1]), 1.0, tol) and
           near(q.data[1][1], conj(q.data[0][0]), 1.0, tol),
           label & ": in the span of SU(2)")
    let
      r = overrelaxation(q)
      v = applySubgroup(r, k, trusted(TaggedMatrix[T, N, G], general(identity(
        Matrix[T, N]))))
      moved = general(embedSubgroup(r, k, TaggedMatrix[T, N, G]))*w
      back = extractSubgroup(moved, k, TaggedMatrix[T, N, G])
      undone = overrelaxation(back)
    expect(toDouble(deviation(r)) <= 10.0*sqrt(tol), label & ": SU(2)")
    expect(near(retrace(r, q), retrace(identity(Su2), q), retrace(r, q), tol),
           label & ": overrelaxation keeps the action")
    expect(near(general(undone)*general(r), identity(Matrix[T, 2])),
           label & ": overrelaxation undoes itself")
    expect(near(v, embedSubgroup(r, k, TaggedMatrix[T, N, G])),
           label & ": applied to the unit")
  let zero = overrelaxation(default(Matrix[T, 2]))
  expect(near(zero, identity(Matrix[T, 2])), name & ": unit for zero")

proc checkCompressed[P: static[int]]() {.untyped.} =
  type
    Su3 = SpecialUnitaryMatrix[P, 3]
    C = Complex[P]
    R = Real[P]
  let name = "SU(3) " & $P
  for seed in 0..<4:
    let
      u = randomGroup(Su3, seed)
      twelve = compressed(u, Vector[C, 6])
      eight = compressed(u, Vector[R, 8])
      a = reconstructed(twelve, Su3)
      b = reconstructed(eight, Su3)
    expect(near(a, u), name & ": 12 numbers")
    expect(near(b, u), name & ": 8 numbers")
  let one = identity(Su3)
  expect(near(reconstructed(compressed(one, Vector[R, 8]), Su3), one),
         name & ": the unit from 8 numbers")
  expect(near(reconstructed(compressed(one, Vector[C, 6]), Su3), one),
         name & ": the unit from 12 numbers")

proc checkPrecisions[P: static[int]]() {.untyped.} =
  let p = " " & $P
  checkSubgroups(SpecialUnitaryMatrix[P, 2], "SU(2)" & p)
  checkSubgroups(SpecialUnitaryMatrix[P, 3], "SU(3)" & p)
  checkSubgroups(SpecialUnitaryMatrix[P, 4], "SU(4)" & p)
  checkSubgroups(UnitaryMatrix[P, 3], "U(3)" & p)
  checkSubgroups(SymplecticMatrix[P, 4], "Sp(4)" & p)
  checkSubgroups(SymplecticMatrix[P, 6], "Sp(6)" & p)
  checkCompressed[P]()

remix.init()
checkPrecisions[D]()
checkPrecisions[S]()
checkPrecisions[H]()
finish("subgroups")
remix.finalize()
