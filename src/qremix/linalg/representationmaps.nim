#[
file: src/qremix/linalg/representationmaps.nim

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

## The maps of representations.nim, which the other linalg modules use too:
## a matrix of the fundamental representation, of a group or an algebra, to
## the adjoint or a two-index representation, their derivatives, and the
## adjoints of those under Re tr(a† b). The general kernels read the sparse
## bases of algebrabases.nim, so that every map costs O(n⁴) for matrices of
## size n; Ad, its derivative and ad of U(n), SU(n), O(n) and SO(n), and
## the two-index maps of U(n) and SU(n), use the kernels of
## representationkernels.nim instead, which compute the same functions with
## no table and fewer operations, and ad of su(2) and su(3) its structure
## constants. The representations follow Grid's
## (https://github.com/paboyle/Grid); see ATTRIBUTION.md. Not meant for
## applications.

import qremix/field/tensors
import qremix/linalg/scalars
import qremix/linalg/algebrabases
import qremix/linalg/algebrakernels
import qremix/linalg/representationkernels

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func columnInto[T; K: static[int]; H; R](
  r: var TaggedMatrix[T, K, H];
  b: int;
  x: Vector[R, K]
) {.untyped, acceleratorInline.} =
  let zero = default(R)

  for a in 0..<K: r.data[a][b] = element(T, x.data[a], zero)

# The adjoint representation

func adjointGroupSparseInto*[T, E; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[E, K, H];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## Column b of Ad(u) holds the coordinates of u t_b u†, which is
  ## antihermitian, so that only its upper triangle is needed: Ad as Hall,
  ## "Lie Groups, Lie Algebras, and Representations", 2nd ed., Springer
  ## 2015, chapter 3, defines it.
  type R = typeof(realComponent(default(T)))
  const group = groupKind(S)
  var t = default(array[K, SparseMatrix[N + 2]])

  for a in 0..<K: putGenerator(t[a], group, N, a)
  var
    w = default(Matrix[T, N])
    x = default(Vector[R, K])

  for b in 0..<K:
    for p in 0..<N:
      for q in p..<N:
        var s = default(T)

        for e in 0..<t[b].count:
          let entry = t[b].entries[e]
          s = s + times(u.data[p][entry.row]*conj(u.data[q][entry.column]),
                        entry.re, entry.im)
        w.data[p][q] = s
    coordinatesInto(x, S, w, true)
    columnInto(r, b, x)

func commutatorInto*[T; N, K: static[int]; G](
  w: var Matrix[T, N];
  x: TaggedMatrix[T, N, G];
  t: SparseMatrix[K]
) {.untyped, acceleratorInline.} =
  ## w = [x, t] for a sparse t
  for p in 0..<N:
    for q in 0..<N: w.data[p][q] = default(T)
  for e in 0..<t.count:
    let
      k = t.entries[e].row
      l = t.entries[e].column
      re = t.entries[e].re
      im = t.entries[e].im
    for p in 0..<N:
      w.data[p][l] = w.data[p][l] + times(x.data[p][k], re, im)
      w.data[k][p] = w.data[k][p] - times(x.data[l][p], re, im)

func adjointAlgebraSparseInto*[T, E; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[E, K, H];
  tag: typedesc[S];
  x: TaggedMatrix[T, N, G];
  antihermitian: bool
) {.untyped, acceleratorInline.} =
  ## Column b of ad(x) holds the coordinates of [x, t_b].
  type R = typeof(realComponent(default(T)))
  const group = groupKind(S)
  var t = default(array[K, SparseMatrix[N + 2]])

  for a in 0..<K: putGenerator(t[a], group, N, a)
  var
    w = default(Matrix[T, N])
    y = default(Vector[R, K])

  for b in 0..<K:
    commutatorInto(w, x, t[b])
    coordinatesInto(y, S, w, antihermitian)
    columnInto(r, b, y)

func adjointAlgebraCotangentInto*[T, E; N, K: static[int]; G; S](
  y: var Matrix[T, N];
  tag: typedesc[S];
  sigma: TaggedMatrix[E, K, G]
) {.untyped, acceleratorInline.} =
  ## y = 2 Σ_ab Re(σ_ab) [t_b, t_a] = 2 Σ_a [z_a, t_a] with
  ## z_a = Σ_b Re(σ_ab) t_b, the adjoint of x → ad(x) under Re tr(a† b)
  type R = typeof(realComponent(default(T)))
  const group = groupKind(S)
  var t = default(array[K, SparseMatrix[N + 2]])

  for a in 0..<K: putGenerator(t[a], group, N, a)
  var
    z = default(Matrix[T, N])
    row = default(Vector[R, K])

  for p in 0..<N:
    for q in 0..<N: y.data[p][q] = default(T)
  for a in 0..<K:
    for b in 0..<K: row.data[b] = scaled(2.0, realComponent(sigma.data[a][b]))
    combinationInto(z, S, row)
    for e in 0..<t[a].count:
      let
        k = t[a].entries[e].row
        l = t[a].entries[e].column
        re = t[a].entries[e].re
        im = t[a].entries[e].im
      for p in 0..<N:
        y.data[p][l] = y.data[p][l] + times(z.data[p][k], re, im)
        y.data[k][p] = y.data[k][p] - times(z.data[l][p], re, im)

func adjointGroupTangentSparseInto*[T, E; N, K: static[int]; G, H, I; S](
  r: var TaggedMatrix[E, K, I];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
) {.untyped, acceleratorInline.} =
  ## Column b holds the coordinates of du t_b u† + u t_b du†, which is
  ## antihermitian.
  type R = typeof(realComponent(default(T)))
  const group = groupKind(S)
  var t = default(array[K, SparseMatrix[N + 2]])

  for a in 0..<K: putGenerator(t[a], group, N, a)
  var
    w = default(Matrix[T, N])
    x = default(Vector[R, K])

  for b in 0..<K:
    for p in 0..<N:
      for q in p..<N:
        var s = default(T)

        for e in 0..<t[b].count:
          let
            k = t[b].entries[e].row
            l = t[b].entries[e].column
            v = du.data[p][k]*conj(u.data[q][l]) +
                u.data[p][k]*conj(du.data[q][l])
          s = s + times(v, t[b].entries[e].re, t[b].entries[e].im)
        w.data[p][q] = s
    coordinatesInto(x, S, w, true)
    columnInto(r, b, x)

func adjointGroupCotangentInto*[T, E; N, K: static[int]; G, H; S](
  c: var Matrix[T, N];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[E, K, H]
) {.untyped, acceleratorInline.} =
  ## c = -4 Σ_ab Re(σ_ab) t_a u t_b, the adjoint of du → dAd(u)[du]
  const group = groupKind(S)
  var t = default(array[K, SparseMatrix[N + 2]])

  for a in 0..<K: putGenerator(t[a], group, N, a)

  for p in 0..<N:
    for q in 0..<N: c.data[p][q] = default(T)
  for a in 0..<K:
    for b in 0..<K:
      let s = scaled(-4.0, realComponent(sigma.data[a][b]))

      for e in 0..<t[a].count:
        let
          p = t[a].entries[e].row
          q = t[a].entries[e].column
        for f in 0..<t[b].count:
          let
            r = t[b].entries[f].row
            l = t[b].entries[f].column
            re = t[a].entries[e].re*t[b].entries[f].re -
                 t[a].entries[e].im*t[b].entries[f].im
            im = t[a].entries[e].re*t[b].entries[f].im +
                 t[a].entries[e].im*t[b].entries[f].re
          c.data[p][l] = c.data[p][l] + times(s*u.data[q][r], re, im)

# The two-index representations. A matrix u S uᵀ, x S + S xᵀ or
# du S uᵀ + u S duᵀ has the symmetry of S, so that a component along e_A
# needs only the entries of e_A on and above the diagonal.

func twoIndexSign(
  representation: RepresentationKind
): float64 {.acceleratorInline.} =
  if representation == SymmetricRepresentation: 1.0 else: -1.0

func componentWeight(entry: BasisEntry): float64 {.acceleratorInline.} =
  ## The weight of an entry of e_A in a component of a matrix with the
  ## symmetry of the basis: 0 below the diagonal, twice its value above
  if entry.row < entry.column: 2.0*entry.re
  elif entry.row == entry.column: entry.re
  else: 0.0

func twoIndexGroupSparseInto*[T; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[T, K, H];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## r_AB = tr(e_A† u e_B uᵀ), the action S → u S uᵀ on the symmetric or
  ## antisymmetric tensors of Georgi, "Lie Algebras in Particle Physics",
  ## 2nd ed., chapter 10
  const
    group = groupKind(S)
    kind = representationKind(S)
  var e = default(array[K, SparseMatrix[N + 2]])

  for a in 0..<K: putBasis(e[a], group, kind, N, a)

  for bb in 0..<K:
    for aa in 0..<K:
      var s = default(T)

      for i in 0..<e[aa].count:
        let weight = componentWeight(e[aa].entries[i])
        if weight != 0.0:
          let
            p = e[aa].entries[i].row
            q = e[aa].entries[i].column
          var w = default(T)

          for j in 0..<e[bb].count:
            let
              k = e[bb].entries[j].row
              l = e[bb].entries[j].column
            w = w + scaled(e[bb].entries[j].re, u.data[p][k]*u.data[q][l])
          s = s + scaled(weight, w)
      r.data[aa][bb] = s

func twoIndexGroupTangentSparseInto*[T; N, K: static[int]; G, H, I; S](
  r: var TaggedMatrix[T, K, I];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
) {.untyped, acceleratorInline.} =
  ## r_AB = tr(e_A† (du e_B uᵀ + u e_B duᵀ))
  const
    group = groupKind(S)
    kind = representationKind(S)
  var e = default(array[K, SparseMatrix[N + 2]])

  for a in 0..<K: putBasis(e[a], group, kind, N, a)

  for bb in 0..<K:
    for aa in 0..<K:
      var s = default(T)

      for i in 0..<e[aa].count:
        let weight = componentWeight(e[aa].entries[i])
        if weight != 0.0:
          let
            p = e[aa].entries[i].row
            q = e[aa].entries[i].column
          var w = default(T)

          for j in 0..<e[bb].count:
            let
              k = e[bb].entries[j].row
              l = e[bb].entries[j].column
              v = du.data[p][k]*u.data[q][l] + u.data[p][k]*du.data[q][l]
            w = w + scaled(e[bb].entries[j].re, v)
          s = s + scaled(weight, w)
      r.data[aa][bb] = s

func twoIndexGroupCotangentInto*[T; N, K: static[int]; G, H; S](
  c: var Matrix[T, N];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, K, H]
) {.untyped, acceleratorInline.} =
  ## c = ±2 Σ_AB σ_AB e_A ū e_B, the adjoint of du → du e uᵀ + u e duᵀ, with
  ## the sign of the symmetry of the basis
  const
    group = groupKind(S)
    kind = representationKind(S)
  var e = default(array[K, SparseMatrix[N + 2]])

  let sign = 2.0*twoIndexSign(kind)

  for a in 0..<K: putBasis(e[a], group, kind, N, a)

  for p in 0..<N:
    for q in 0..<N: c.data[p][q] = default(T)
  for aa in 0..<K:
    for bb in 0..<K:
      let s = scaled(sign, sigma.data[aa][bb])

      for i in 0..<e[aa].count:
        let
          p = e[aa].entries[i].row
          q = e[aa].entries[i].column
        for j in 0..<e[bb].count:
          let
            k = e[bb].entries[j].row
            l = e[bb].entries[j].column
            v = e[aa].entries[i].re*e[bb].entries[j].re
          c.data[p][l] = c.data[p][l] + scaled(v, s*conj(u.data[q][k]))

func twoIndexAlgebraSparseInto*[T; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[T, K, H];
  tag: typedesc[S];
  x: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## r_AB = tr(e_A† (x e_B + e_B xᵀ))
  const
    group = groupKind(S)
    kind = representationKind(S)
  var e = default(array[K, SparseMatrix[N + 2]])

  for a in 0..<K: putBasis(e[a], group, kind, N, a)

  for bb in 0..<K:
    for aa in 0..<K:
      var s = default(T)

      for i in 0..<e[aa].count:
        let weight = componentWeight(e[aa].entries[i])
        if weight != 0.0:
          let
            p = e[aa].entries[i].row
            q = e[aa].entries[i].column
          var w = default(T)

          for j in 0..<e[bb].count:
            let
              k = e[bb].entries[j].row
              l = e[bb].entries[j].column
              c = e[bb].entries[j].re
            if l == q: w = w + scaled(c, x.data[p][k])
            if k == p: w = w + scaled(c, x.data[q][l])
          s = s + scaled(weight, w)
      r.data[aa][bb] = s

func twoIndexAlgebraCotangentInto*[T; N, K: static[int]; G; S](
  y: var Matrix[T, N];
  tag: typedesc[S];
  sigma: TaggedMatrix[T, K, G]
) {.untyped, acceleratorInline.} =
  ## y = ±2 Σ_AB σ_AB e_A e_B, the adjoint of x → x e + e xᵀ
  const
    group = groupKind(S)
    kind = representationKind(S)
  var e = default(array[K, SparseMatrix[N + 2]])

  let sign = 2.0*twoIndexSign(kind)

  for a in 0..<K: putBasis(e[a], group, kind, N, a)

  for p in 0..<N:
    for q in 0..<N: y.data[p][q] = default(T)
  for aa in 0..<K:
    for bb in 0..<K:
      let s = scaled(sign, sigma.data[aa][bb])

      for i in 0..<e[aa].count:
        let
          p = e[aa].entries[i].row
          q = e[aa].entries[i].column
        for j in 0..<e[bb].count:
          if e[bb].entries[j].row == q:
            let
              l = e[bb].entries[j].column
              v = e[aa].entries[i].re*e[bb].entries[j].re
            y.data[p][l] = y.data[p][l] + scaled(v, s)

# The maps above, written out from the structure of the basis for the groups
# whose bases have one (representationkernels.nim), and through the sparse
# tables for the others

func adjointGroupInto*[T, E; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[E, K, H];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## Ad(u)
  when groupKind(S) == SymplecticGroup: adjointGroupSparseInto(r, S, u)
  else: adjointStructuredInto(r, S, GroupProduct, u, u)

func adjointGroupTangentInto*[T, E; N, K: static[int]; G, H, I; S](
  r: var TaggedMatrix[E, K, I];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
) {.untyped, acceleratorInline.} =
  ## The derivative of Ad(u) along du
  when groupKind(S) == SymplecticGroup:
    adjointGroupTangentSparseInto(r, S, u, du)
  else: adjointStructuredInto(r, S, TangentProduct, u, du)

func adjointAlgebraInto*[T, E; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[E, K, H];
  tag: typedesc[S];
  x: TaggedMatrix[T, N, G];
  antihermitian: bool
) {.untyped, acceleratorInline.} =
  ## ad(x)
  const group = groupKind(S)

  when group == SymplecticGroup:
    adjointAlgebraSparseInto(r, S, x, antihermitian)
  elif group == SpecialUnitaryGroup and N <= 3:
    adjointAlgebraSmallInto(r, S, x, antihermitian)
  else: adjointAlgebraStructuredInto(r, S, x, antihermitian)

func twoIndexGroupInto*[T; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[T, K, H];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  const group = groupKind(S)

  when group == UnitaryGroup or group == SpecialUnitaryGroup:
    twoIndexStructuredInto(r, S, GroupProduct, u, u)
  else: twoIndexGroupSparseInto(r, S, u)

func twoIndexGroupTangentInto*[T; N, K: static[int]; G, H, I; S](
  r: var TaggedMatrix[T, K, I];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
) {.untyped, acceleratorInline.} =
  const group = groupKind(S)

  when group == UnitaryGroup or group == SpecialUnitaryGroup:
    twoIndexStructuredInto(r, S, TangentProduct, u, du)
  else: twoIndexGroupTangentSparseInto(r, S, u, du)

func twoIndexAlgebraInto*[T; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[T, K, H];
  tag: typedesc[S];
  x: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  const group = groupKind(S)

  when group == UnitaryGroup or group == SpecialUnitaryGroup:
    twoIndexAlgebraStructuredInto(r, S, x)
  else: twoIndexAlgebraSparseInto(r, S, x)

# One entry for each map, which forks on the representation that tag S names.
# Matrices of size N are fundamental ones; those of size K are of S's
# representation.

func representGroupInto*[T; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[T, K, H];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  const kind = representationKind(S)

  when kind == FundamentalRepresentation:
    r = TaggedMatrix[T, K, H](data: u.data)
  elif kind == AdjointRepresentation: adjointGroupInto(r, S, u)
  else: twoIndexGroupInto(r, S, u)

func representAlgebraInto*[T; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[T, K, H];
  tag: typedesc[S];
  x: TaggedMatrix[T, N, G];
  antihermitian: bool
) {.untyped, acceleratorInline.} =
  const kind = representationKind(S)

  when kind == FundamentalRepresentation:
    r = TaggedMatrix[T, K, H](data: x.data)
  elif kind == AdjointRepresentation:
    adjointAlgebraInto(r, S, x, antihermitian)
  else: twoIndexAlgebraInto(r, S, x)

func representGroupTangentInto*[T; N, K: static[int]; G, H, I; S](
  r: var TaggedMatrix[T, K, I];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
) {.untyped, acceleratorInline.} =
  const kind = representationKind(S)

  when kind == FundamentalRepresentation:
    r = TaggedMatrix[T, K, I](data: du.data)
  elif kind == AdjointRepresentation: adjointGroupTangentInto(r, S, u, du)
  else: twoIndexGroupTangentInto(r, S, u, du)

func representGroupCotangentInto*[T; N, K: static[int]; G, H, I; S](
  c: var TaggedMatrix[T, N, I];
  tag: typedesc[S];
  u: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, K, H]
) {.untyped, acceleratorInline.} =
  const kind = representationKind(S)

  when kind == FundamentalRepresentation:
    c = TaggedMatrix[T, N, I](data: sigma.data)
  elif kind == AdjointRepresentation:
    adjointGroupCotangentInto(c, S, u, sigma)
  else: twoIndexGroupCotangentInto(c, S, u, sigma)

func representAlgebraCotangentInto*[T; N, K: static[int]; G, I; S](
  y: var TaggedMatrix[T, N, I];
  tag: typedesc[S];
  sigma: TaggedMatrix[T, K, G]
) {.untyped, acceleratorInline.} =
  const kind = representationKind(S)

  when kind == FundamentalRepresentation:
    y = TaggedMatrix[T, N, I](data: sigma.data)
  elif kind == AdjointRepresentation: adjointAlgebraCotangentInto(y, S, sigma)
  else: twoIndexAlgebraCotangentInto(y, S, sigma)

{.pop.}
