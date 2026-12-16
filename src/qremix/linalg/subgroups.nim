#[
file: src/qremix/linalg/subgroups.nim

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

## SU(2) subgroups, for updates of one subgroup at a time in the manner of
## Cabibbo and Marinari, Phys. Lett. B 119 (1982) 387: the part of a matrix
## that a subgroup sees, an element of SU(2) put in place, and the
## overrelaxation step of a subgroup. Drawing elements from a distribution,
## as a heat bath does, is left to the physics that needs it.
##
## ```nim
## for k in 0..<subgroupCount(SpecialUnitaryMatrix[D, 3]):
##   let q = extractSubgroup(u*staple, k, SpecialUnitaryMatrix[D, 3])
##   u = applySubgroup(overrelaxation(q), k, u)
## ```
##
## The subgroups of SU(n) and U(n) act on two axes i < j, numbered as Grid's
## `su2SubGroupIndex` numbers them (https://github.com/paboyle/Grid, see
## ATTRIBUTION.md): (0, 1), (0, 2), ..., (1, 2), .... Those of Sp(2n) are
## first the SU(2) = Sp(2) of the axes k and k + n, for k < n, then, for
## each pair i < j < n in the same order, the matrices diag(A, Ā) with A of
## SU(2) on the axes i and j; together they generate Sp(2n). U(n) also needs
## its phases, which these subgroups leave alone.
##
## extractSubgroup(w, k) is the orthogonal projection, under Re tr(a† b), of
## the part of w that subgroup k sees onto the real span of SU(2), the
## matrices [[α, β], [-β̄, ᾱ]]: for every a of the subgroup,
## Re tr(embed(a) w) = Re tr(a q) up to a term that does not depend on a.
## It is half of what Grid's `su2Extract` gives. Its determinant
## |α|² + |β|² is real and not negative.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/scalars
import qremix/linalg/algebrabases

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type SubgroupAxes = object
  ## The axes of a subgroup, and whether it also acts, conjugated, on the
  ## axes n further on, as the second kind of subgroup of Sp(2n)
  first, second: int
  doubled: bool

func subgroupAxes(
  group: GroupKind;
  n, k: int
): SubgroupAxes {.acceleratorInline.} =
  if group == SymplecticGroup:
    let h = n div 2
    if k < h: SubgroupAxes(first: k, second: k + h, doubled: false)
    else:
      SubgroupAxes(first: pairRow(h, k - h), second: pairColumn(h, k - h),
                   doubled: true)
  else:
    SubgroupAxes(first: pairRow(n, k), second: pairColumn(n, k),
                 doubled: false)

template subgroupCount*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## The number of SU(2) subgroups of the group of M, matrices of a
  ## fundamental representation of SU(n), U(n) or Sp(2n): n(n - 1)/2, or
  ## n(n + 1)/2 for Sp(2n), and 0 for other groups. A constant.
  subgroupCountOf(groupKind(G), N)

{.push noinit.}

func extractSubgroupOf[T; N: static[int]; G; S](
  w: TaggedMatrix[T, N, G];
  k: int;
  tag: typedesc[S]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  ## The orthogonal projection of the 2 by 2 block of w on axes k onto the
  ## span of SU(2) (Cabibbo and Marinari, Phys. Lett. B 119 (1982) 387)
  const
    group = groupKind(S)
    count = subgroupCountOf(group, N)
  when representationKind(S) != FundamentalRepresentation or count == 0:
    {.error: "subgroups are those of SU(n), U(n) and Sp(2n), fundamental".}
  let
    axes = subgroupAxes(group, N, k)
    i = axes.first
    j = axes.second
  var
    b00 = w.data[i][i]
    b01 = w.data[i][j]
    b10 = w.data[j][i]
    b11 = w.data[j][j]

  when group == SymplecticGroup:
    const h = N div 2
    if axes.doubled:
      b00 = b00 + conj(w.data[i + h][i + h])
      b01 = b01 + conj(w.data[i + h][j + h])
      b10 = b10 + conj(w.data[j + h][i + h])
      b11 = b11 + conj(w.data[j + h][j + h])
  let
    alpha = 0.5*(b00 + conj(b11))
    beta = 0.5*(b01 - conj(b10))
  result.data[0][0] = alpha
  result.data[0][1] = beta
  result.data[1][0] = -conj(beta)
  result.data[1][1] = conj(alpha)

func extractSubgroup*[T; N: static[int]; G; U; H: LieGroup](
  w: TaggedMatrix[T, N, G];
  k: int;
  target: typedesc[TaggedMatrix[U, N, H]]
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  ## q, the projection onto the real span of SU(2) of the part of w that
  ## subgroup k of the group of target sees: for a in that span,
  ## Re tr(embedSubgroup(a, k, target) w) = Re tr(a q) + a constant. w is
  ## typically a link times the sum of its staples. Only the tag of target
  ## is taken.
  extractSubgroupOf(w, k, H)

func extractSubgroup*[T; N: static[int]; G: LieGroup](
  w: TaggedMatrix[T, N, G];
  k: int
): Matrix[T, 2] {.untyped, acceleratorInline.} =
  ## The same for w of the group itself
  extractSubgroupOf(w, k, G)

func embedSubgroup*[T; N: static[int]; G: LieGroup; U; H](
  r: TaggedMatrix[U, 2, H];
  k: int;
  target: typedesc[TaggedMatrix[T, N, G]]
): TaggedMatrix[U, N, G] {.untyped, acceleratorInline.} =
  ## The matrix of target's group that acts as r, of SU(2), in subgroup k:
  ## the unit matrix with r in the rows and columns of the subgroup's axes,
  ## and for the second kind of subgroup of Sp(2n), r̄ in those n further on.
  ## Grid's `su2Insert`.
  const
    group = groupKind(G)
    count = subgroupCountOf(group, N)
  when representationKind(G) != FundamentalRepresentation or count == 0:
    {.error: "subgroups are those of SU(n), U(n) and Sp(2n), fundamental".}
  let
    axes = subgroupAxes(group, N, k)
    i = axes.first
    j = axes.second

  result = identity(TaggedMatrix[U, N, G])
  result.data[i][i] = r.data[0][0]
  result.data[i][j] = r.data[0][1]
  result.data[j][i] = r.data[1][0]
  result.data[j][j] = r.data[1][1]
  when group == SymplecticGroup:
    const h = N div 2
    if axes.doubled:
      result.data[i + h][i + h] = conj(r.data[0][0])
      result.data[i + h][j + h] = conj(r.data[0][1])
      result.data[j + h][i + h] = conj(r.data[1][0])
      result.data[j + h][j + h] = conj(r.data[1][1])

func applySubgroup*[T; N: static[int]; G: LieGroup; H](
  r: TaggedMatrix[T, 2, H];
  k: int;
  u: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## embedSubgroup(r, k, typeof(u))*u, of u's group for r of SU(2),
  ## computed on the rows that change: 4 complex multiply-adds per column
  ## rather than a product of matrices
  const
    group = groupKind(G)
    count = subgroupCountOf(group, N)
  when representationKind(G) != FundamentalRepresentation or count == 0:
    {.error: "subgroups are those of SU(n), U(n) and Sp(2n), fundamental".}
  let
    axes = subgroupAxes(group, N, k)
    i = axes.first
    j = axes.second

  result = u
  for c in 0..<N:
    let
      x = u.data[i][c]
      y = u.data[j][c]
    result.data[i][c] = r.data[0][0]*x + r.data[0][1]*y
    result.data[j][c] = r.data[1][0]*x + r.data[1][1]*y
  when group == SymplecticGroup:
    const h = N div 2
    if axes.doubled:
      for c in 0..<N:
        let
          x = u.data[i + h][c]
          y = u.data[j + h][c]
        result.data[i + h][c] = conj(r.data[0][0])*x + conj(r.data[0][1])*y
        result.data[j + h][c] = conj(r.data[1][0])*x + conj(r.data[1][1])*y

func overrelaxation*[T; G](
  q: TaggedMatrix[T, 2, G]
): TaggedMatrix[T, 2, SpecialUnitary[Fundamental]] {.
  untyped, acceleratorInline
.} =
  ## The overrelaxation step of a subgroup with extracted part q, of the
  ## real span of SU(2): r = (q†)²/det(q), the element of SU(2) that leaves
  ## Re tr(r q) unchanged and is farthest from the unit (Creutz, Phys. Rev.
  ## D 36 (1987) 515; Brown and Woch, Phys. Rev. Lett. 58 (1987) 2394). It
  ## is the unit matrix where q is zero. q need not be normalized.
  let
    alpha = q.data[0][0]
    beta = q.data[0][1]
    b = norm2(beta)
    d = norm2(alpha) + b
    ok = d > 0.0
    scale = inv(remixChoose(ok, d, realConstant(T, 1.0)))
    a = conj(alpha)
    c = (2.0*realComponent(alpha))*scale
    one = constant(T, 1.0)
    zero = default(T)
  result.data[0][0] = remixChoose(ok, (a*a - element(T, b))*scale, one)
  result.data[0][1] = remixChoose(ok, -(c*beta), zero)
  result.data[1][0] = remixChoose(ok, c*conj(beta), zero)
  result.data[1][1] = remixChoose(ok, (alpha*alpha - element(T, b))*scale, one)

{.pop.}

# Operation counts, as the linalg modules count them: real floating-point
# operations per site

template extractSubgroupFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Two complex adds and two real-complex multiplies, and four complex adds
  ## more for the second kind of subgroup of Sp(2n), the most a subgroup of
  ## m's group takes
  when groupKind(G) == SymplecticGroup: 16 else: 8

template embedSubgroupFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Only copies
  0

template applySubgroupFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Four complex multiplies and two complex adds per column, twice for the
  ## second kind of subgroup of Sp(2n)
  when groupKind(G) == SymplecticGroup: 2*N*(4*6 + 2*2) else: N*(4*6 + 2*2)

template overrelaxationFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## |β|² and |α|² (3 each) and their sum, its inverse, 2 Re α times it
  ## (2), two complex squares less |β|² and scaled (10 each), and β and β̄
  ## scaled (2 each)
  3 + 3 + 1 + 1 + 2 + 2*10 + 2*2
