#[
file: tests/linalg/talgebrafields.nim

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

## The site functions of the algebra modules in field loops: each is
## evaluated in Packed and in Dense loops on the accelerator, on SIMD words
## and single sites of a CPU or on the threads of a GPU, and compared on the
## host with the same function of single site values, in double, single
## and half precision. The maps that still read the sparse tables of
## algebrabases.nim run together in one large kernel for each group, as they
## would in an application's kernel.

import std/math
import qremix
import qremix/linalg/scalars
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import qremix/linalg/representations
import qremix/linalg/adjoint
import qremix/linalg/subgroups
import qremix/linalg/compressed
import qremix/linalg/random
import qremix/linalg/deviation
import algebracases

type
  CoordinatesCheck = object
  FromCoordinatesCheck = object
  ProjectionCheck = object
  AdjointCheck = object
  AdjointCotangentCheck = object
  SymmetricCheck = object
  SymmetricTangentCheck = object
  AlgebraAdjointCheck = object
  SubgroupCheck = object
  CompressedCheck = object
  HaarCheck = object
  DeviationCheck = object
  SparseSu3Check = object
  SparseSp4Check = object
  SparseO4Check = object
  AdjointDeviationCheck = object
  SymplecticDeviationCheck = object

# Each check is a site function of one site value x

template apply(c: typedesc[CoordinatesCheck]; x: untyped): untyped =
  coordinates(lieAlgebraProjection(x))

template apply(c: typedesc[ProjectionCheck]; x: untyped): untyped =
  general(lieAlgebraProjection(general(x), typeof(x)))

template apply(c: typedesc[FromCoordinatesCheck]; x: untyped): untyped =
  general(fromCoordinates(SpecialUnitaryMatrix[D, 3], x))

template apply(c: typedesc[AdjointCheck]; x: untyped): untyped =
  adjointAction(x)

template apply(c: typedesc[AdjointCotangentCheck]; x: untyped): untyped =
  adjointActionCotangent(x, adjointAction(x))

template apply(c: typedesc[SymmetricCheck]; x: untyped): untyped =
  general(representation(x, SpecialUnitaryMatrixIn[D, 6, TwoIndexSymmetric]))

template apply(c: typedesc[SymmetricTangentCheck]; x: untyped): untyped =
  representationTangent(x, general(x)*general(x),
                        SpecialUnitaryMatrixIn[D, 6, TwoIndexSymmetric])

template apply(c: typedesc[AlgebraAdjointCheck]; x: untyped): untyped =
  general(representation(lieAlgebraProjection(x),
                         SpecialUnitaryMatrixIn[D, 8, Adjoint]))

func overrelaxed[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): Matrix[T, N] {.
  untyped
, acceleratorInline.} =
  var u = x
  for k in 0..<subgroupCount(TaggedMatrix[T, N, G]):
    u = applySubgroup(overrelaxation(extractSubgroup(u, k)), k, u)
  general(u)

template apply(c: typedesc[SubgroupCheck]; x: untyped): untyped =
  overrelaxed(x)

template apply(c: typedesc[CompressedCheck]; x: untyped): untyped =
  general(reconstructed(compressed(x, Vector[Real[D], 8]), typeof(x)))

template apply(c: typedesc[HaarCheck]; x: untyped): untyped =
  general(haarFromGaussian(general(x), SymplecticMatrix[D, 4])) +
    general(haarFromGaussian(general(x), SpecialUnitaryMatrix[D, 4]))

template apply(c: typedesc[DeviationCheck]; x: untyped): untyped =
  deviation(x)

func sparseMaps[T; N: static[int]; G; H](
  w: TaggedMatrix[T, N, G];
  target: typedesc[H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangents of Ad and ad, and the two-index map of target with its
  ## tangent and cotangent, of w and of its projection onto the algebra, in
  ## one site function
  let
    z = lieAlgebraProjection(general(w), TaggedMatrix[T, N, G])
    a = adjointAction(w) + adjointActionTangent(w, general(w)*general(w))
    q = general(representation(w, H)) + representationTangent(w, general(w), H)
    r = general(representation(z, H))

  adjointActionCotangent(w, a) + adjointActionCotangent(z, adjointAction(z)) +
    representationCotangent(w, q, H) + representationCotangent(z, r, H)

template apply(c: typedesc[SparseSu3Check]; x: untyped): untyped =
  sparseMaps(x, SpecialUnitaryMatrixIn[D, 6, TwoIndexSymmetric])

template apply(c: typedesc[SparseSp4Check]; x: untyped): untyped =
  sparseMaps(x, SymplecticMatrixIn[D, 5, TwoIndexAntisymmetric])

template apply(c: typedesc[SparseO4Check]; x: untyped): untyped =
  sparseMaps(x, OrthogonalMatrixIn[D, 9, TwoIndexSymmetric])

template apply(c: typedesc[AdjointDeviationCheck]; x: untyped): untyped =
  deviation(representation(x, SpecialUnitaryMatrixIn[D, 8, Adjoint]))

template apply(c: typedesc[SymplecticDeviationCheck]; x: untyped): untyped =
  deviation(representation(x, SymplecticMatrixIn[D, 10, Adjoint]))

# Differences in double precision

func difference2[P: static[int]](a, b: Real[P]): float64 =
  let d = toDouble(a) - toDouble(b)
  d*d

func difference2[P: static[int]](a, b: Complex[P]): float64 =
  toDouble(norm2(a - b))

func difference2[T; N: static[int]](a, b: Vector[T, N]): float64 {.untyped.} =
  result = 0.0
  for i in 0..<N: result += difference2(a.data[i], b.data[i])

func difference2[T; N: static[int]; G](
  a, b: TaggedMatrix[T, N, G]
): float64 {.untyped.} =
  result = 0.0
  for i in 0..<N:
    for j in 0..<N: result += difference2(a.data[i][j], b.data[i][j])

proc checkSites[M, R, F](
  l: Lattice[RemixLanes];
  input: Field[M];
  check: typedesc[F];
  output: typedesc[R];
  name: string;
  tolerance: float64
) {.untyped.} =
  ## Evaluate apply(F, x) in Packed and Dense loops on the accelerator, and
  ## compare each site with apply(F, x) on the host
  var
    packed = l.newField(R)
    dense = l.newField(R)
    worst = 0.0

  within Accelerator:
    let a = input.view(Read)
    var b = packed.view(WriteDiscard)

    parallel for n in l.sites(Packed): b[n] = apply(F, a[n])
  within Accelerator:
    let a = input.view(Read)
    var b = dense.view(WriteDiscard)

    parallel for n in l.sites(Dense): b[n] = apply(F, a[n])
  within Host:
    let
      a = input.view(Read)
      b = packed.view(Read)
      c = dense.view(Read)

    worst.reduce(max) for n in l.sites(Dense):
      let
        x: M = a[n]
        expected: R = apply(F, x)
        p: R = b[n]
        d: R = c[n]
      return max(difference2(p, expected), difference2(d, expected))
  expect(worst <= tolerance, name & ": " & $worst)

proc fillGroup[T; N: static[int]; G](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[T, N, G]]
): Field[TaggedMatrix[T, N, G]] {.untyped.} =
  var x = l.newField(TaggedMatrix[T, N, G])
  within Host:
    var v = x.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      v[n] = randomGroup(TaggedMatrix[T, N, G], l.globalLinear(n, UnsetParity))
  x

proc fillCoordinates[R; K: static[int]](
  l: Lattice[RemixLanes];
  m: typedesc[Vector[R, K]]
): Field[Vector[R, K]] {.untyped.} =
  var x = l.newField(Vector[R, K])
  within Host:
    var v = x.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      v[n] = randomVector(Vector[R, K], l.globalLinear(n, UnsetParity))
  x

proc checkPrecision[P: static[int]](l: Lattice[RemixLanes]) {.untyped.} =
  type
    C = Complex[P]
    R = Real[P]
    Su3 = SpecialUnitaryMatrix[P, 3]
  let
    p = " " & $P
    tol = tolerance(C)
    u = fillGroup(l, Su3)
    v = fillCoordinates(l, Vector[R, 8])
  checkSites(l, u, CoordinatesCheck, Vector[R, 8], "coordinates" & p, tol)
  checkSites(l, u, ProjectionCheck, Matrix[C, 3], "projection" & p, tol)
  checkSites(l, v, FromCoordinatesCheck, Matrix[C, 3],
             "fromCoordinates" & p, tol)
  checkSites(l, u, AdjointCheck, Matrix[R, 8], "adjointAction" & p, tol)
  checkSites(l, u, AdjointCotangentCheck, Matrix[C, 3],
             "adjointActionCotangent" & p, 100.0*tol)
  checkSites(l, u, SymmetricCheck, Matrix[C, 6], "symmetric" & p, tol)
  checkSites(l, u, SymmetricTangentCheck, Matrix[C, 6],
             "symmetric tangent" & p, 10.0*tol)
  checkSites(l, u, AlgebraAdjointCheck, Matrix[C, 8], "ad" & p, tol)
  checkSites(l, u, SubgroupCheck, Matrix[C, 3], "subgroups" & p, 10.0*tol)
  checkSites(l, u, CompressedCheck, Matrix[C, 3], "compressed" & p, tol)
  checkSites(l, fillGroup(l, SymplecticMatrix[P, 4]), HaarCheck,
             Matrix[C, 4], "haar, Sp(4) and SU(4)" & p, 10.0*tol)
  checkSites(l, u, DeviationCheck, R, "deviation" & p, tol)
  checkSites(l, u, AdjointDeviationCheck, R, "adjoint deviation" & p, tol)

proc checkSparseMaps(l: Lattice[RemixLanes]) =
  ## The maps that read the sparse tables, in one kernel for each group
  let tol = 100.0*tolerance(Complex[D])

  checkSites(l, fillGroup(l, SpecialUnitaryMatrix[D, 3]), SparseSu3Check,
             Matrix[Complex[D], 3], "sparse maps, SU(3)", tol)
  checkSites(l, fillGroup(l, SymplecticMatrix[D, 4]), SparseSp4Check,
             Matrix[Complex[D], 4], "sparse maps, Sp(4)", tol)
  checkSites(l, fillGroup(l, OrthogonalMatrix[D, 4]), SparseO4Check,
             Matrix[Real[D], 4], "sparse maps, O(4)", tol)
  checkSites(l, fillGroup(l, SymplecticMatrix[D, 4]),
             SymplecticDeviationCheck, Real[D], "Sp(4) adjoint deviation", tol)

remix.init()
let l = newLattice([4, 4, 4, 8])
checkSparseMaps(l)
checkPrecision[D](l)
checkPrecision[S](l)
checkPrecision[H](l)
finish("algebra fields")
remix.finalize()
