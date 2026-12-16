#[
file: src/qremix/linalg/algebraprojections.nim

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

## Projections onto the Lie algebras, and coordinates in the basis of the
## generators, in the normalization of generators.nim, for every group and
## representation.
##
## ```nim
## let
##   p = lieAlgebraProjection(u)            # u of SU(3): QEX's projectTAH
##   q = lieAlgebraProjection(staple, UnitaryMatrix[D, 3])
##   x = coordinates(p)                     # 8 real numbers
##   r = fromCoordinates(SpecialUnitaryMatrix[D, 3], x)
## ```
##
## The projection is orthogonal under Re tr(a† b): the antisymmetric part of
## a real matrix for O(n) and SO(n), the antihermitian part for U(n), less
## its trace for SU(n), and for Sp(2n) also the part that Ω xᵀ Ω leaves as it
## is. In another representation it is the projection onto the span of the
## images of the generators. The coordinates of a matrix are those of its
## projection, x^a = 2 Re tr(t_a† m) in the fundamental representation, and
## are the same in every representation. Each projection and map is linear,
## and its tangent is itself; the cotangents are the adjoints under
## Re tr(a† b) and, for vectors, Σ_a a_a b_a, and are general matrices.
##
## The SU(n) projection is the "traceless antihermitian" part of Grid's `Ta`
## and QEX's `projectTAH`; that of Sp(2n) is Grid's `SpTa`
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/scalars
import qremix/linalg/algebrabases
import qremix/linalg/algebrakernels
import qremix/linalg/representationmaps
import qremix/linalg/representations
import qremix/linalg/generators
import qremix/linalg/algebraflops

export algebraflops

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func inverseNormalization(
  group: GroupKind;
  kind: RepresentationKind;
  n, a: int
): float64 {.acceleratorInline.} =
  ## 1/κ_a, or 0 for a generator that the representation maps to zero
  let kappa = normalizationOf(group, kind, n, isCentral(group, n, a))

  if kappa == 0.0: 0.0 else: 1.0/kappa

func fundamentalCoordinatesInto[T; N: static[int]; G; R; K: static[int]](
  x: var Vector[R, K];
  m: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## x^a, the coordinates of the projection of m: dρ*(m), which is in the
  ## fundamental representation, has (dρ(t_a), m) = (t_a, dρ*(m)), and
  ## (dρ(t_a), dρ(t_a)) = κ_a/2
  const
    group = groupKind(G)
    kind = representationKind(G)
    n = fundamentalSize(TaggedMatrix[T, N, G])

  when kind == FundamentalRepresentation: coordinatesInto(x, G, m, false)
  else:
    var y = default(Matrix[T, n])

    representAlgebraCotangentInto(y, G, m)
    coordinatesInto(x, G, y, false)
    for a in 0..<K:
      x.data[a] = scaled(inverseNormalization(group, kind, n, a), x.data[a])

func algebraProjectionInto[T; N: static[int]; G, H, I](
  p: var TaggedMatrix[T, N, I];
  tag: typedesc[H];
  m: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## p, the projection of m onto the algebra of the group tag H
  const
    group = groupKind(H)
    kind = representationKind(H)
    n = fundamentalSize(TaggedMatrix[T, N, H])

  when kind == FundamentalRepresentation: projectionInto(p, H, m)
  else:
    type R = typeof(realComponent(default(T)))
    const k = algebraDimensionOf(group, n)
    var
      x = default(Vector[R, k])
      t = default(Matrix[T, n])

    fundamentalCoordinatesInto(x, trusted(TaggedMatrix[T, N, H], m))
    combinationInto(t, H, x)
    representAlgebraInto(p, H, t, true)

func coordinatesOf*[T; N: static[int]; G; K: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[G]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Vector[R, K] {.untyped, acceleratorInline.} =
  ## The coordinates of x. `coordinates` computes the size and the type.
  fundamentalCoordinatesInto(result, trusted(TaggedMatrix[T, N, G], x))

template coordinates*[T; N: static[int]; G](
  x: TaggedMatrix[T, N, Algebra[G]]
): untyped {.untyped.} =
  ## The coordinates x^a of an algebra element x = Σ_a x^a t_a, in any
  ## representation, as a `Vector` of real numbers of x's precision and
  ## lanes, of the size of the algebra: 2 Re tr(t_a† x) in the fundamental
  ## representation. For a matrix near the algebra, those of its projection.
  const dimension = algebraDimension(TaggedMatrix[T, N, G])
  coordinatesOf(
    x, Dimension[tensorExtent(dimension)], typeof(realComponent(x.data[0][0]))
  )

template coordinatesTangent*[T; N: static[int]; G, H](
  x: TaggedMatrix[T, N, Algebra[G]];
  dx: TaggedMatrix[T, N, H]
): untyped {.untyped.} =
  ## The coordinates of the projection of dx, a general matrix: the tangent
  ## of coordinates, which is linear
  const dimension = algebraDimension(TaggedMatrix[T, N, G])
  coordinatesOf(trusted(TaggedMatrix[T, N, Algebra[G]], dx),
    Dimension[tensorExtent(dimension)],
                typeof(realComponent(dx.data[0][0])))

func coordinatesCotangent*[T; N: static[int]; G; R; K: static[int]](
  x: TaggedMatrix[T, N, Algebra[G]];
  sigma: Vector[R, K]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The general matrix c with Re tr(c† dx) = Σ_a σ_a coordinatesTangent(x,
  ## dx)_a: Σ_a (2σ_a/κ_a) t'_a for the generators t'_a of x's
  ## representation
  const
    group = groupKind(G)
    kind = representationKind(G)
    n = fundamentalSize(TaggedMatrix[T, N, G])
  var
    w = default(Vector[R, K])
    t = default(Matrix[T, n])

  for a in 0..<K:
    w.data[a] =
      scaled(2.0*inverseNormalization(group, kind, n, a), sigma.data[a])
  combinationInto(t, G, w)
  representAlgebraInto(result, G, t, true)

func fromCoordinatesInto[T; N: static[int]; G; R; K: static[int]](
  r: var TaggedMatrix[T, N, Algebra[G]];
  v: Vector[R, K]
) {.untyped, acceleratorInline.} =
  const
    group = groupKind(G)
    kind = representationKind(G)
    n = fundamentalSize(TaggedMatrix[T, N, G])

  when K != algebraDimensionOf(group, n):
    {.error: "the coordinates are not of this algebra".}
  when kind == FundamentalRepresentation: combinationInto(r, G, v)
  else:
    var t = default(Matrix[T, n])

    combinationInto(t, G, v)
    representAlgebraInto(r, G, t, true)

func fromCoordinatesOf*[U; N: static[int]; G: LieGroup; R; K: static[int]; E](
  target: typedesc[TaggedMatrix[U, N, G]];
  v: Vector[R, K];
  element: typedesc[E]
): TaggedMatrix[E, N, Algebra[G]] {.untyped, acceleratorInline.} =
  ## fromCoordinates, with numbers of type E. `fromCoordinates` computes E.
  fromCoordinatesInto(result, v)

func fromCoordinatesOf*[U; N: static[int]; G; R; K: static[int]; E](
  target: typedesc[TaggedMatrix[U, N, Algebra[G]]];
  v: Vector[R, K];
  element: typedesc[E]
): TaggedMatrix[E, N, Algebra[G]] {.untyped, acceleratorInline.} =
  fromCoordinatesInto(result, v)

{.pop.}

template elementLike(tag: typedesc; x: untyped): untyped {.untyped.} =
  ## A number of the kind of the matrices of tag, of x's precision and lanes
  (when isReal(groupKind(tag)): x else: complexified(x))

template fromCoordinates*[U; N: static[int]; G; R; K: static[int]](
  target: typedesc[TaggedMatrix[U, N, G]];
  v: Vector[R, K]
): untyped {.untyped.} =
  ## Σ_a v_a t_a, the element of the algebra of target's group, in target's
  ## representation, with the coordinates v. target may name the group or
  ## its algebra, as `fromCoordinates(SpecialUnitaryMatrix[D, 3], v)`; only
  ## its size and tag are taken. The numbers have v's precision and lanes:
  ## a packed v, of the lanes of a SIMD word, gives a packed matrix.
  fromCoordinatesOf(target, v, typeof(elementLike(G, v.data[0])))

{.push noinit.}

func fromCoordinatesCotangentInto[T; N: static[int]; G, H; R; K: static[int]](
  c: var Vector[R, K];
  tag: typedesc[H];
  sigma: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## c_a = Re tr(t'_a† σ) = (t_a, dρ*(σ)), half the fundamental coordinates
  ## of dρ*(σ)
  const
    group = groupKind(H)
    kind = representationKind(H)
    n = fundamentalSize(TaggedMatrix[T, N, H])

  when kind == FundamentalRepresentation: coordinatesInto(c, H, sigma, false)
  else:
    var y = default(Matrix[T, n])

    representAlgebraCotangentInto(y, H, sigma)
    coordinatesInto(c, H, y, false)
  for a in 0..<K: c.data[a] = scaled(0.5, c.data[a])

func fromCoordinatesCotangent*[
  U;
  N: static[int];
  G: LieGroup;
  R;
  K: static[int];
  T;
  H
](
  target: typedesc[TaggedMatrix[U, N, G]];
  v: Vector[R, K];
  sigma: TaggedMatrix[T, N, H]
): Vector[R, K] {.untyped, acceleratorInline.} =
  ## The vector c with Σ_a c_a dv_a = Re tr(σ† fromCoordinatesTangent(target,
  ## v, dv)) for all dv: c_a = Re tr(t'_a† σ) for the generators t'_a of
  ## target's representation
  fromCoordinatesCotangentInto(result, G, sigma)

func fromCoordinatesCotangent*[
  U;
  N: static[int];
  G;
  R;
  K: static[int];
  T;
  H
](
  target: typedesc[TaggedMatrix[U, N, Algebra[G]]];
  v: Vector[R, K];
  sigma: TaggedMatrix[T, N, H]
): Vector[R, K] {.untyped, acceleratorInline.} =
  fromCoordinatesCotangentInto(result, G, sigma)

func lieAlgebraProjection*[T; N: static[int]; G: LieGroup](
  m: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  ## The projection of m onto the algebra of its own group, in its own
  ## representation: for u of SU(n), the traceless antihermitian part of u.
  ## A general matrix takes the form with a target.
  algebraProjectionInto(result, G, m)

func lieAlgebraProjection*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, Algebra[G]]
): TaggedMatrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  ## For an algebra element, its projection again, which removes rounding
  ## that left the algebra
  algebraProjectionInto(result, G, m)

func lieAlgebraProjection*[T; N: static[int]; E; U; G: LieGroup](
  m: TaggedMatrix[T, N, E];
  target: typedesc[TaggedMatrix[U, N, G]]
): TaggedMatrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  ## The projection of m, of any set, onto the algebra of target's group in
  ## target's representation. target may name the group or its algebra, as
  ## `lieAlgebraProjection(staple, UnitaryMatrix[D, 3])`; only its size and
  ## tag are taken.
  algebraProjectionInto(result, G, m)

func lieAlgebraProjection*[T; N: static[int]; E; U; G](
  m: TaggedMatrix[T, N, E];
  target: typedesc[TaggedMatrix[U, N, Algebra[G]]]
): TaggedMatrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  algebraProjectionInto(result, G, m)

{.pop.}

template fromCoordinatesTangent*[U; N: static[int]; G; R; K: static[int]](
  target: typedesc[TaggedMatrix[U, N, G]];
  v, dv: Vector[R, K]
): untyped {.untyped.} =
  ## fromCoordinates(target, dv), as the map is linear
  general(fromCoordinates(target, dv))

template lieAlgebraProjectionTangent*[T, E; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[E, N, H]
): untyped {.untyped.} =
  ## The projection of dm, a general matrix, as the map is linear
  general(lieAlgebraProjection(dm, typeof(m)))

template lieAlgebraProjectionTangent*[T, E; N: static[int]; G, H; U; I](
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[E, N, H];
  target: typedesc[TaggedMatrix[U, N, I]]
): untyped {.untyped.} =
  general(lieAlgebraProjection(dm, target))

template lieAlgebraProjectionCotangent*[T, E; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[E, N, H]
): untyped {.untyped.} =
  ## The projection of σ, as an orthogonal projection is its own adjoint
  ## under Re tr(a† b)
  general(lieAlgebraProjection(sigma, typeof(m)))

template lieAlgebraProjectionCotangent*[T, E; N: static[int]; G, H; U; I](
  m: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[E, N, H];
  target: typedesc[TaggedMatrix[U, N, I]]
): untyped {.untyped.} =
  general(lieAlgebraProjection(sigma, target))

# Operation counts, as algebraflops.nim counts them, for one site of the
# type m of the argument and, where the call takes one, target

template coordinatesFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of coordinates, and of
  ## coordinatesTangent, of a site of type m
  const n = fundamentalSize(TaggedMatrix[T, N, G])
  fundamentalCoordinatesCount(Dimension[n], G, isComplexType(T))

template coordinatesCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  const
    n = fundamentalSize(TaggedMatrix[T, N, G])
    group = groupKind(G)
  algebraDimensionOf(group, n) + combinationCount(group, n) +
    representAlgebraCount(Dimension[n], G, true, isComplexType(T))

template fromCoordinatesFlops*[T; N: static[int]; G](
  target: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of fromCoordinates(target, v), and of
  ## its tangent and gaussianAlgebra(r, target) after the draws
  const n = fundamentalSize(TaggedMatrix[T, N, G])
  combinationCount(groupKind(G), n) +
    representAlgebraCount(Dimension[n], G, true, isComplexType(T))

template fromCoordinatesCotangentFlops*[T; N: static[int]; G](
  target: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  const
    n = fundamentalSize(TaggedMatrix[T, N, G])
    group = groupKind(G)
  coordinatesCount(group, n, false, isComplexType(T)) +
    representAlgebraCotangentCount(Dimension[n], G, isComplexType(T)) +
    algebraDimensionOf(group, n)

template lieAlgebraProjectionFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of lieAlgebraProjection of a site of
  ## type m, of a group or algebra, onto its own algebra, and of its tangent
  ## and cotangent
  const n = fundamentalSize(TaggedMatrix[T, N, G])
  algebraProjectionCount(Dimension[n], G, isComplexType(T))

template lieAlgebraProjectionFlops*[T; N: static[int]; G; U; H](
  m: typedesc[TaggedMatrix[T, N, G]];
  target: typedesc[TaggedMatrix[U, N, H]]
): int {.untyped.} =
  ## The same, onto the algebra of target, for a site of type m
  const n = fundamentalSize(TaggedMatrix[U, N, H])
  algebraProjectionCount(Dimension[n], H, isComplexType(T))

template coordinatesTangentFlops*(m: typedesc): int {.untyped.} =
  coordinatesFlops(m)

template fromCoordinatesTangentFlops*(target: typedesc): int {.untyped.} =
  fromCoordinatesFlops(target)

template lieAlgebraProjectionTangentFlops*(m: typedesc): int {.untyped.} =
  lieAlgebraProjectionFlops(m)

template lieAlgebraProjectionTangentFlops*(
  m, target: typedesc
): int {.untyped.} =
  lieAlgebraProjectionFlops(m, target)

template lieAlgebraProjectionCotangentFlops*(m: typedesc): int {.untyped.} =
  lieAlgebraProjectionFlops(m)

template lieAlgebraProjectionCotangentFlops*(
  m, target: typedesc
): int {.untyped.} =
  lieAlgebraProjectionFlops(m, target)
