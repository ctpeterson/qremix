#[
file: src/qremix/linalg/adjoint.nim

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

## The adjoint actions on the coordinates of an algebra: for a group element
## u, the real matrix Ad(u) with coordinates(u x u†) = Ad(u) coordinates(x),
## and for an algebra element x, the real matrix ad(x) with
## coordinates([x, y]) = ad(x) coordinates(y), in the basis and
## normalization of generators.nim.
##
## ```nim
## let
##   a = adjointAction(u)        # Matrix[Real[D], 8] for u of SU(3)
##   b = adjointAction(x)        # Matrix[Real[D], 8] for x of su(3)
##   y = a*coordinates(x)        # coordinates(u*x*adj(u))
## ```
##
## Ad(u)_ab = 2 Re tr(t_a† u t_b u†) and ad(x)_ab = 2 Re tr(t_a† [x, t_b]) =
## Σ_c f_cba x^c (Hall, "Lie Groups, Lie Algebras, and Representations",
## 2nd ed., Springer 2015, chapter 3), in the basis of Grid's generators,
## for every group; for SU(n) they are the matrices that QEX's `SUAd` and
## `suad` (src/maths/groupOps.nim) compute. Ad(u) is orthogonal,
## and ad(x) antisymmetric. They are the matrices of the adjoint
## representation of representations.nim, as real numbers rather than numbers
## of u's kind, for products with real coordinates.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/scalars
import qremix/linalg/algebrabases
import qremix/linalg/representationmaps
import qremix/linalg/algebraflops

export algebraflops
import qremix/linalg/representations
import qremix/linalg/generators

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

template requireFundamental(tag: typedesc) {.untyped.} =
  when representationKind(tag) != FundamentalRepresentation:
    {.error: "the adjoint action takes a matrix of a fundamental group".}

func adjointActionOf*[T; N: static[int]; G: LieGroup; K: static[int]; R](
  u: TaggedMatrix[T, N, G];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Matrix[R, K] {.untyped, acceleratorInline.} =
  ## Ad(u). `adjointAction` computes the size and the type.
  requireFundamental(G)
  adjointGroupInto(result, G, u)

func adjointActionOf*[T; N: static[int]; G; K: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[G]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Matrix[R, K] {.untyped, acceleratorInline.} =
  ## ad(x). `adjointAction` computes the size and the type.
  requireFundamental(G)
  adjointAlgebraInto(result, G, x, true)

func adjointActionTangentOf*[
  T;
  N: static[int];
  G: LieGroup;
  E;
  K: static[int];
  R
](
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, E];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Matrix[R, K] {.untyped, acceleratorInline.} =
  requireFundamental(G)
  adjointGroupTangentInto(result, G, u, du)

func adjointActionTangentOf*[T; N: static[int]; G, E; K: static[int]; R](
  x: TaggedMatrix[T, N, Algebra[G]];
  dx: TaggedMatrix[T, N, E];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Matrix[R, K] {.untyped, acceleratorInline.} =
  requireFundamental(G)
  adjointAlgebraInto(result, G, dx, false)

{.pop.}

template adjointAction*[T; N: static[int]; G](
  u: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## Ad(u) for a group element u, or ad(u) for an algebra element u, of a
  ## fundamental representation: a real d by d General matrix, d the
  ## dimension of the algebra, of the real numbers of u's precision and
  ## lanes
  const dimension = algebraDimension(TaggedMatrix[T, N, G])
  adjointActionOf(
    u, Dimension[tensorExtent(dimension)], typeof(realComponent(u.data[0][0]))
  )

template adjointActionTangent*[T; N: static[int]; G, E](
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, E]
): untyped {.untyped.} =
  ## The derivative of adjointAction(u) along du, a general matrix: of Ad,
  ## 2 Re tr(t_a† (du t_b u† + u t_b du†)), and of ad, which is linear,
  ## ad(du) of the coordinates of the projection of [du, t_b]
  const dimension = algebraDimension(TaggedMatrix[T, N, G])
  adjointActionTangentOf(u, du, Dimension[tensorExtent(dimension)],
                         typeof(realComponent(u.data[0][0])))

{.push noinit.}

func adjointActionCotangent*[T; N: static[int]; G: LieGroup; R; K: static[int]](
  u: TaggedMatrix[T, N, G];
  sigma: Matrix[R, K]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The general matrix c with Re tr(c† du) = Σ_ab σ_ab
  ## adjointActionTangent(u, du)_ab for all du:
  ## c = -4 Σ_ab σ_ab t_a u t_b
  requireFundamental(G)
  adjointGroupCotangentInto(result, G, u, sigma)

func adjointActionCotangent*[T; N: static[int]; G; R; K: static[int]](
  x: TaggedMatrix[T, N, Algebra[G]];
  sigma: Matrix[R, K]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The adjoint of the linear map dx → ad(dx): 2 Σ_ab σ_ab [t_b, t_a]
  requireFundamental(G)
  adjointAlgebraCotangentInto(result, G, sigma)

{.pop.}

# Operation counts, as algebraflops.nim counts them, for one site of type m

template adjointActionFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of adjointAction of a site of type m
  when G is LieGroup: adjointGroupCount(Dimension[N], G, isComplexType(T))
  else: adjointAlgebraCount(Dimension[N], G, true, isComplexType(T))

template adjointActionTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when G is LieGroup:
    adjointGroupTangentCount(Dimension[N], G, isComplexType(T))
  else: adjointAlgebraCount(Dimension[N], G, false, isComplexType(T))

template adjointActionCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when G is LieGroup:
    adjointGroupCotangentCount(Dimension[N], G, isComplexType(T))
  else: adjointAlgebraCotangentCount(Dimension[N], G, isComplexType(T))
