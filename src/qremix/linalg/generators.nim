#[
file: src/qremix/linalg/generators.nim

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

## The generators of the Lie algebras, and the normalization that every
## algebra computation of QrEmiX shares.
##
## **Normalization.** The generators t_a of the algebra of a group, in its
## fundamental representation, are matrices of the algebra (antisymmetric,
## antihermitian, traceless for SU(n)) with
##
##     2 Re tr(t_a† t_b) = -2 tr(t_a t_b) = δ_ab.
##
## They are Grid's Hermitian generators T_a, with tr(T_a T_b) = δ_ab/2, times
## i: t_a = i T_a, in Grid's order (`SUn.impl.h` and `Sp2n.impl.h` of
## https://github.com/paboyle/Grid). The coordinates of an algebra element
## x = Σ_a x^a t_a are
##
##     x^a = 2 Re tr(t_a† x) = -2 tr(t_a x),
##
## Grid's `projectOnAlgebra` and `FundamentalLieAlgebraMatrix` (x = i h_a T_a);
## see ATTRIBUTION.md.
## The invariant inner product and norm of the algebra are
## ⟨x, y⟩ = Σ_a x^a y^a = 2 Re tr(x† y) and |x|² = -2 tr(x²); linalg/norms.nim
## uses them. QEX (src/maths/groupOps.nim) has the same normalization,
## tr(T^a T^b) = -δ^ab/2 and X^a = -2 tr(T^a X), but the generators
## T^a = -i λ_a/2 of Gell-Mann's order for SU(3). Grid's t_a = i T_a follows
## from QEX's by an order and signs: t = (T², -T¹, T⁵, -T⁴, T⁷, -T⁶, -T³, -T⁸)
## with QEX's T^a numbered from 1, so the coordinates of the two differ in
## order and sign, and their norms agree.
##
## In each order the generators that a pair i < j of indices makes come
## first, pairs as Grid's `su2SubGroupIndex` numbers them: (0, 1), (0, 2),
## ..., (1, 2), ...
##
## - SU(n): for each pair, (e_ji - e_ij)/2, then i (e_ij + e_ji)/2; then the
##   diagonal i diag(1, ..., 1, -k, 0, ...)/sqrt(2k(k + 1)), k = 1, ..., n - 1.
## - U(n): those of SU(n), then i/sqrt(2n) times the unit matrix.
## - O(n) and SO(n): (e_ji - e_ij)/2 for each pair, the real generators of
##   SU(n).
## - Sp(2n): Grid's types a, b, c and d, for the pairs of n indices, then w,
##   z and the diagonal, for each index, each times i.
##
## The structure constants f_abc are those of [t_a, t_b] = Σ_c f_abc t_c,
## real and totally antisymmetric. Grid's Hermitian ones, [T_a, T_b] =
## i f'_abc T_c, are f' = -f, and QEX's, of its own basis, have QEX's sign.
##
## In any other representation the generators are the images of these, as
## representations.nim maps them, and coordinates are the same in every
## representation: those of the fundamental element that the matrix
## represents. Their traces there are 2 Re tr(t_a† t_b) = κ δ_ab, with κ the
## index of the representation (n + 2 for the symmetric one of SU(n), 2n for
## the adjoint one, and so on), but for the central generator of U(n), which
## the adjoint representation maps to zero.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/scalars
import qremix/linalg/algebrabases
import qremix/linalg/algebrakernels
import qremix/linalg/representationmaps
import qremix/linalg/representations

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

template algebraDimension*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## The dimension of the Lie algebra of the group of M, which is the number
  ## of its generators and of the coordinates of its algebra elements:
  ## n² - 1 for SU(n) in any representation. A constant, like
  ## fundamentalSize.
  algebraDimensionOf(groupKind(G), fundamentalSize(TaggedMatrix[T, N, G]))

func generatorNormalization*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  a: int
): float64 {.untyped.} =
  ## κ_a = 2 Re tr(t_a† t_a) for the generator a in the representation of M:
  ## 1 in the fundamental one, and 0 for a generator that M's representation
  ## maps to zero
  const
    group = groupKind(G)
    n = fundamentalSize(TaggedMatrix[T, N, G])
  normalizationOf(group, representationKind(G), n, isCentral(group, n, a))

{.push noinit.}

func generatorsOf*[T; N: static[int]; G: LieGroup; K: static[int]](
  m: typedesc[TaggedMatrix[T, N, G]];
  size: typedesc[Dimension[K]]
): array[K, TaggedMatrix[T, N, Algebra[G]]] {.untyped, acceleratorInline.} =
  ## The generators for the matrices of m. `generators` computes the size.
  const n = fundamentalSize(TaggedMatrix[T, N, G])
  type R = typeof(realComponent(default(T)))
  var
    x = default(Vector[R, K])
    t = default(Matrix[T, n])

  for a in 0..<K:
    for b in 0..<K: x.data[b] = default(R)
    x.data[a] = realConstant(T, 1.0)
    combinationInto(t, G, x)
    representAlgebraInto(result[a], G, t, true)

func generatorsOf*[T; N: static[int]; G; K: static[int]](
  m: typedesc[TaggedMatrix[T, N, Algebra[G]]];
  size: typedesc[Dimension[K]]
): array[K, TaggedMatrix[T, N, Algebra[G]]] {.untyped, acceleratorInline.} =
  generatorsOf(TaggedMatrix[T, N, G], Dimension[K])

{.pop.}

template generators*(m: typedesc): untyped {.untyped.} =
  ## The generators t_a of the algebra of the group of M, a matrix type of
  ## any group or algebra and representation, as an array of matrices of the
  ## algebra, in the normalization and order above:
  ## `generators(SpecialUnitaryMatrix[D, 3])` are 8 matrices of
  ## `SpecialUnitaryAlgebraMatrix[D, 3]`. They are pure numbers of the
  ## indices, so a kernel can use them, and a compiler can fold them.
  const dimension = algebraDimension(m)
  generatorsOf(m, Dimension[tensorExtent(dimension)])

func structureConstantsOf*[T; N: static[int]; G; K: static[int]](
  m: typedesc[TaggedMatrix[T, N, G]];
  size: typedesc[Dimension[K]]
): array[K, array[K, array[K, float64]]] {.untyped.} =
  ## The structure constants for the matrices of m: f_abc =
  ## 2 Re tr(t_c† [t_a, t_b]) from the sparse generators.
  ## `structureConstants` computes the size.
  const
    group = groupKind(G)
    n = fundamentalSize(TaggedMatrix[T, N, G])
    width = n + 2
  var x, y, z = default(SparseMatrix[width])

  result = default(array[K, array[K, array[K, float64]]])
  for a in 0..<K:
    putGenerator(x, group, n, a)
    for b in 0..<K:
      putGenerator(y, group, n, b)
      for c in 0..<K:
        var f = 0.0

        putGenerator(z, group, n, c)
        for i in 0..<z.count:
          for j in 0..<x.count:
            for k in 0..<y.count:
              # The entries of x y and of y x where z has one
              let
                p = x.entries[j]
                q = y.entries[k]
                r = z.entries[i]
                xy = p.row == r.row and p.column == q.row and
                     q.column == r.column
                yx = q.row == r.row and q.column == p.row and
                     p.column == r.column
                re = p.re*q.re - p.im*q.im
                im = p.re*q.im + p.im*q.re
                sign = (if xy: 1.0 else: 0.0) - (if yx: 1.0 else: 0.0)
              f += 2.0*sign*(r.re*re + r.im*im)
        result[a][b][c] = f

template structureConstants*(m: typedesc): untyped {.untyped.} =
  ## f_abc of [t_a, t_b] = Σ_c f_abc t_c for the algebra of the group of M,
  ## as `array[d, array[d, array[d, float64]]]` with d = algebraDimension(M),
  ## computed from the generators in O(d³) operations: d³ numbers, to be
  ## computed once rather than in a kernel. They are real and
  ## totally antisymmetric, and the same in every representation. For the
  ## adjoint action of an element on coordinates, adjoint.nim's
  ## adjointAction costs less than a contraction with them.
  const dimension = algebraDimension(m)
  structureConstantsOf(m, Dimension[tensorExtent(dimension)])
