#[
file: src/qremix/linalg/representations.nim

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

## Representations of the groups and their algebras: the size of the defining
## matrices of a group from the type of any of its matrices, and the maps that
## take a matrix of the fundamental representation to the adjoint and the
## two-index ones, for group and algebra elements, with their tangents and
## cotangents.
##
## ```nim
## let
##   n = fundamentalSize(SpecialUnitaryMatrixIn[D, 8, Adjoint])  # 3
##   a = representation(u, SpecialUnitaryMatrixIn[D, 8, Adjoint])
##   s = representation(x,
##     SpecialUnitaryAlgebraMatrixIn[D, 6, TwoIndexSymmetric])
## ```
##
## The adjoint representation acts on the algebra in the basis of its
## generators (generators.nim): Ad(u)_ab = 2 Re tr(t_a† u t_b u†), which is
## real, and for an algebra element ad(x)_ab = 2 Re tr(t_a† [x, t_b]). The
## two-index representations act on symmetric or antisymmetric matrices
## S → u S uᵀ, in the orthonormal bases of Grid's `GaugeGroupTwoIndex.h`:
## (e_ij ± e_ji)/√2 for i > j, then the diagonal. The symmetric matrices of an
## orthogonal group are traceless, and the antisymmetric ones of a symplectic
## group are Ω-traceless, as the representations are then irreducible. These
## follow Grid (https://github.com/paboyle/Grid), `SUnAdjoint.h` and
## `GaugeGroupTwoIndex.h`, written here from the mathematics, with sparse
## bases so that every map costs O(n⁴) for matrices of size n; see
## ATTRIBUTION.md. The representation theory is that of Georgi, "Lie Algebras
## in Particle Physics" (2nd ed., 1999): the adjoint representation in
## chapter 2, "Lie Groups", and the two-index representations as tensors in
## chapter 10, "Tensor Methods".

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/scalars
import qremix/linalg/algebrabases
import qremix/linalg/algebrakernels
import qremix/linalg/representationmaps
import qremix/linalg/algebraflops

export algebraflops

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

template fundamentalSize*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## The size n of the defining matrices of the group of M, a matrix of any
  ## group or algebra in any representation: N for the fundamental one, and
  ## for example 3 for `SpecialUnitaryMatrixIn[D, 8, Adjoint]`. A constant,
  ## which the compiler folds: `const n = fundamentalSize(M)`. It is 0 for a
  ## size that no matrix of that representation has, for n up to 64, and
  ## the functions of these modules do not compile for such matrices.
  fundamentalSizeOf(groupKind(G), representationKind(G), N)

template representationSizeOf*[T; N: static[int]; G; R](
  m: typedesc[TaggedMatrix[T, N, G]];
  representation: typedesc[R]
): int {.untyped.} =
  ## The size of the matrices of the group of m in representation R, as
  ## `representationSizeOf(SpecialUnitaryMatrix[D, 3], Adjoint)`, 8
  representationSize(groupKind(G), representationKind(R),
                     fundamentalSize(TaggedMatrix[T, N, G]))

{.push noinit.}

func representation*[
  T;
  N: static[int];
  G: LieGroup;
  U;
  K: static[int];
  H: LieGroup
](
  u: TaggedMatrix[T, N, G];
  target: typedesc[TaggedMatrix[U, K, H]]
): TaggedMatrix[T, K, H] {.untyped, acceleratorInline.} =
  ## The matrix of the group element u, of a fundamental representation, in
  ## the representation of target, of the same group: Ad(u) in the basis of
  ## the generators, or S → u S uᵀ in the basis of the two-index space. Only
  ## the size and the tag of target are taken, so that packed u works too.
  const ok = representationKind(G) == FundamentalRepresentation and
    isRepresentationOf(groupKind(H), representationKind(H), K, groupKind(G), N)

  when not ok: {.error: "target is not a representation of u's group".}
  representGroupInto(result, H, u)

func representationOfAlgebra[T; N: static[int]; G; K: static[int]; H](
  r: var TaggedMatrix[T, K, Algebra[H]];
  x: TaggedMatrix[T, N, Algebra[G]];
  antihermitian: bool
) {.untyped, acceleratorInline.} =
  const ok = representationKind(G) == FundamentalRepresentation and
    isRepresentationOf(groupKind(H), representationKind(H), K, groupKind(G), N)

  when not ok: {.error: "target is not a representation of x's group".}
  representAlgebraInto(r, H, x, antihermitian)

func representation*[T; N: static[int]; G; U; K: static[int]; H](
  x: TaggedMatrix[T, N, Algebra[G]];
  target: typedesc[TaggedMatrix[U, K, Algebra[H]]]
): TaggedMatrix[T, K, Algebra[H]] {.untyped, acceleratorInline.} =
  ## The matrix of the algebra element x in the representation of target:
  ## ad(x), or S → x S + S xᵀ. It is linear in x, and a homomorphism of Lie
  ## algebras. target may name the group, as
  ## `representation(x, SpecialUnitaryMatrixIn[D, 8, Adjoint])`.
  representationOfAlgebra(result, x, true)

func representation*[T; N: static[int]; G; U; K: static[int]; H: LieGroup](
  x: TaggedMatrix[T, N, Algebra[G]];
  target: typedesc[TaggedMatrix[U, K, H]]
): TaggedMatrix[T, K, Algebra[H]] {.untyped, acceleratorInline.} =
  representationOfAlgebra(result, x, true)

func representationTangent*[
  T;
  N: static[int];
  G: LieGroup;
  E;
  U;
  K: static[int];
  H: LieGroup
](
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, E];
  target: typedesc[TaggedMatrix[U, K, H]]
): Matrix[T, K] {.untyped, acceleratorInline.} =
  ## The derivative of representation(u, target) along du, a general matrix
  const ok = representationKind(G) == FundamentalRepresentation and
    isRepresentationOf(groupKind(H), representationKind(H), K, groupKind(G), N)

  when not ok: {.error: "target is not a representation of u's group".}
  representGroupTangentInto(result, H, u, du)

func representationCotangent*[
  T;
  N: static[int];
  G: LieGroup;
  E;
  U;
  K: static[int];
  H: LieGroup
](
  u: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, K, E];
  target: typedesc[TaggedMatrix[U, K, H]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of representation(u, target): the general matrix c with
  ## Re tr(c† du) = Re tr(σ† representationTangent(u, du, target)) for all du
  const ok = representationKind(G) == FundamentalRepresentation and
    isRepresentationOf(groupKind(H), representationKind(H), K, groupKind(G), N)

  when not ok: {.error: "target is not a representation of u's group".}
  representGroupCotangentInto(result, H, u, sigma)

func representationTangentOfAlgebra[
  T;
  N: static[int];
  G, E;
  K: static[int];
  H
](
  r: var Matrix[T, K];
  dx: TaggedMatrix[T, N, E];
  source: typedesc[G];
  tag: typedesc[H]
) {.untyped, acceleratorInline.} =
  const ok = representationKind(G) == FundamentalRepresentation and
    isRepresentationOf(groupKind(H), representationKind(H), K, groupKind(G), N)

  when not ok: {.error: "target is not a representation of x's group".}
  var p = default(Matrix[T, N])

  projectionInto(p, G, dx)
  representAlgebraInto(r, H, p, true)

func representationCotangentOfAlgebra[
  T;
  N: static[int];
  E;
  K: static[int];
  G, H
](
  c: var Matrix[T, N];
  sigma: TaggedMatrix[T, K, E];
  source: typedesc[G];
  tag: typedesc[H]
) {.untyped, acceleratorInline.} =
  const ok = representationKind(G) == FundamentalRepresentation and
    isRepresentationOf(groupKind(H), representationKind(H), K, groupKind(G), N)

  when not ok: {.error: "target is not a representation of x's group".}
  var y = default(Matrix[T, N])

  representAlgebraCotangentInto(y, H, sigma)
  projectionInto(c, G, y)

func representationTangent*[T; N: static[int]; G, E; U; K: static[int]; H](
  x: TaggedMatrix[T, N, Algebra[G]];
  dx: TaggedMatrix[T, N, E];
  target: typedesc[TaggedMatrix[U, K, Algebra[H]]]
): Matrix[T, K] {.untyped, acceleratorInline.} =
  ## representation(p, target) for p the projection of dx, a general
  ## matrix, onto the algebra: the map is linear
  representationTangentOfAlgebra(result, dx, G, H)

func representationTangent*[
  T;
  N: static[int];
  G, E;
  U;
  K: static[int];
  H: LieGroup
](
  x: TaggedMatrix[T, N, Algebra[G]];
  dx: TaggedMatrix[T, N, E];
  target: typedesc[TaggedMatrix[U, K, H]]
): Matrix[T, K] {.untyped, acceleratorInline.} =
  representationTangentOfAlgebra(result, dx, G, H)

func representationCotangent*[T; N: static[int]; G, E; U; K: static[int]; H](
  x: TaggedMatrix[T, N, Algebra[G]];
  sigma: TaggedMatrix[T, K, E];
  target: typedesc[TaggedMatrix[U, K, Algebra[H]]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The adjoint of representationTangent under Re tr(a† b): the
  ## projection onto the algebra of the adjoint of the map
  representationCotangentOfAlgebra(result, sigma, G, H)

func representationCotangent*[
  T;
  N: static[int];
  G, E;
  U;
  K: static[int];
  H: LieGroup
](
  x: TaggedMatrix[T, N, Algebra[G]];
  sigma: TaggedMatrix[T, K, E];
  target: typedesc[TaggedMatrix[U, K, H]]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  representationCotangentOfAlgebra(result, sigma, G, H)

{.pop.}

# Operation counts, as algebraflops.nim counts them, for one site of type m
# and the target of the call

template representationFlops*[T; N: static[int]; G; U; K: static[int]; H](
  m: typedesc[TaggedMatrix[T, N, G]];
  target: typedesc[TaggedMatrix[U, K, H]]
): int {.untyped.} =
  ## Real floating-point operations of representation(x, target) for x of
  ## type m, a group or an algebra element
  when G is LieGroup:
    representGroupCount(Dimension[N], H, isComplexType(T))
  else: representAlgebraCount(Dimension[N], H, true, isComplexType(T))

template representationTangentFlops*[
  T;
  N: static[int];
  G;
  U;
  K: static[int];
  H
](
  m: typedesc[TaggedMatrix[T, N, G]];
  target: typedesc[TaggedMatrix[U, K, H]]
): int {.untyped.} =
  when G is LieGroup:
    representGroupTangentCount(Dimension[N], H, isComplexType(T))
  else:
    projectionCount(groupKind(G), N, isComplexType(T)) +
      representAlgebraCount(Dimension[N], H, true, isComplexType(T))

template representationCotangentFlops*[
  T;
  N: static[int];
  G;
  U;
  K: static[int];
  H
](
  m: typedesc[TaggedMatrix[T, N, G]];
  target: typedesc[TaggedMatrix[U, K, H]]
): int {.untyped.} =
  when G is LieGroup:
    representGroupCotangentCount(Dimension[N], H, isComplexType(T))
  else:
    projectionCount(groupKind(G), N, isComplexType(T)) +
      representAlgebraCotangentCount(Dimension[N], H, isComplexType(T))
