#[
file: src/qremix/linalg/representationkernels.nim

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

## The adjoint and two-index maps of the unitary and orthogonal groups,
## written out from the structure of their bases rather than read from the
## sparse tables of algebrabases.nim: each loop runs over pairs of indices
## known at compile time, with no table in memory, so that small sizes
## unroll into straight-line code and a GPU thread keeps no array of basis
## entries. They compute the same functions as the general kernels of
## representationmaps.nim, which use them for U(n), SU(n), O(n) and SO(n).
## Not meant for applications.
##
## In the basis of generators.nim, generator 2s of the pair s = (i, j),
## i < j, is (E_ji - E_ij)/2 and generator 2s + 1 is i(E_ij + E_ji)/2 (only
## the first for real groups), and Cartan generator k is
## i diag(1, ..., 1, -k, 0, ..., 0)/sqrt(2k(k + 1)). Column b of Ad(u) holds
## the coordinates of u t_b u†, which for the pair generators are sums and
## differences of B_pq = u_pi conj(u_qj) and B_qp, and for the Cartan ones
## of D^m_pq = u_pm conj(u_qm), as Hall, "Lie Groups, Lie Algebras, and
## Representations", 2nd ed., Springer 2015, chapter 3, defines Ad. The
## two-index maps are permanents and minors of 2 by 2 blocks of u, from the
## tensor products of Georgi, "Lie Algebras in Particle Physics", 2nd ed.,
## chapter 10. The bases and their order are Grid's
## (https://github.com/paboyle/Grid), as algebrabases.nim gives them; see
## ATTRIBUTION.md.

import std/math
import qremix/field/tensors
import qremix/linalg/scalars
import qremix/linalg/algebrabases
import qremix/linalg/algebrakernels

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

type
  GroupProduct* = object
    ## The products u_pk conj(u_ql) of a map of u
  TangentProduct* = object
    ## The products du_pk conj(u_ql) + u_pk conj(du_ql) of its derivative

func product[T; N: static[int]; G, H; P](
  mode: typedesc[P];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H];
  p, k, q, l: int
): T {.untyped, acceleratorInline.} =
  when P is TangentProduct:
    du.data[p][k]*conj(u.data[q][l]) + u.data[p][k]*conj(du.data[q][l])
  else: u.data[p][k]*conj(u.data[q][l])

func plainProduct[T; N: static[int]; G, H; P](
  mode: typedesc[P];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H];
  p, k, q, l: int
): T {.untyped, acceleratorInline.} =
  ## u_pk u_ql, or its derivative, without a conjugate
  when P is TangentProduct:
    du.data[p][k]*u.data[q][l] + u.data[p][k]*du.data[q][l]
  else: u.data[p][k]*u.data[q][l]

func cartanScale(k: int): float64 {.acceleratorInline.} =
  ## sqrt(2/(k(k + 1))): Cartan coordinate k of a matrix m is this times
  ## Σ_{l<k} Im m_ll - k Im m_kk
  sqrt(2.0/float64(k*(k + 1)))

# The adjoint representation of the group

func adjointStructuredInto*[T, E; N, K: static[int]; G, H, I; S, P](
  r: var TaggedMatrix[E, K, I];
  tag: typedesc[S];
  mode: typedesc[P];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
) {.untyped, acceleratorInline.} =
  ## Ad(u) of the group of tag S, U(n), SU(n), O(n) or SO(n), with
  ## GroupProduct, or its derivative along du with TangentProduct: column b
  ## holds the coordinates of u t_b u† (or of du t_b u† + u t_b du†), from
  ## its entries on and above the diagonal
  type R = typeof(realComponent(default(T)))
  const
    group = groupKind(S)
    real = isReal(group)
    pairs = N*(N - 1) div 2
    step = when real: 1 else: 2

  # The columns of the pair generators
  var column = 0

  for i in 0..<N:
    for j in i + 1..<N:
      var row = 0

      for p in 0..<N:
        for q in p + 1..<N:
          let
            x = product(P, u, du, p, i, q, j)
            y = product(P, u, du, q, i, p, j)
          when real: r.data[row][column] = element(E, x - y)
          else:
            r.data[row][column] =
              element(E, realComponent(x) - realComponent(y))
            r.data[row + 1][column] = element(E, -(imagPart(x) + imagPart(y)))
            r.data[row][column + 1] = element(E, imagPart(x) - imagPart(y))
            r.data[row + 1][column + 1] =
              element(E, realComponent(x) + realComponent(y))
          row += step
      when not real:
        # The Cartan rows, from the diagonal of u t u†: -Im B_ll for the
        # first generator of the pair and Re B_ll for the second
        let first = product(P, u, du, 0, i, 0, j)
        var
          even = -imagPart(first)
          odd = realComponent(first)

        for k in 1..<N:
          let
            b = product(P, u, du, k, i, k, j)
            e = -imagPart(b)
            o = realComponent(b)
            c = cartanScale(k)
          r.data[2*pairs + k - 1][column] =
            element(E, c*(even - float64(k)*e))
          r.data[2*pairs + k - 1][column + 1] =
            element(E, c*(odd - float64(k)*o))
          even = even + e
          odd = odd + o
        when group == UnitaryGroup:
          let s = sqrt(2.0/float64(N))
          r.data[N*N - 1][column] = element(E, s*even)
          r.data[N*N - 1][column + 1] = element(E, s*odd)
      column += step

  when not real:
    # The off-diagonal rows of the Cartan columns: u t_k u† = i c G^k with
    # G^k = Σ_{m<k} D^m - k D^k and c = cartanScale(k)/2
    var row = 0

    for p in 0..<N:
      for q in p + 1..<N:
        var prefix = product(P, u, du, p, 0, q, 0)

        for k in 1..<N:
          let
            d = product(P, u, du, p, k, q, k)
            g = prefix - float64(k)*d
            c = cartanScale(k)
          r.data[row][2*pairs + k - 1] = element(E, c*imagPart(g))
          r.data[row + 1][2*pairs + k - 1] = element(E, c*realComponent(g))
          prefix = prefix + d
        when group == UnitaryGroup:
          let s = sqrt(2.0/float64(N))
          r.data[row][N*N - 1] = element(E, s*imagPart(prefix))
          r.data[row + 1][N*N - 1] = element(E, s*realComponent(prefix))
        row += 2

    # Their Cartan rows, from y_l = c Re G^k_ll, with the real parts of
    # D^m_ll
    var diagonal = default(Matrix[R, N])

    for l in 0..<N:
      for m in 0..<N:
        diagonal.data[l][m] = realComponent(product(P, u, du, l, m, l, m))
    for k in 1..<N + (when group == UnitaryGroup: 1 else: 0):
      let
        central = k == N
        half = if central: 1.0/sqrt(2.0*float64(N)) else: 0.5*cartanScale(k)
        column = if central: N*N - 1 else: 2*pairs + k - 1
      var prefix = default(R)

      for l in 0..<N:
        var y = default(R)

        for m in 0..<N:
          if central or m < k: y = y + diagonal.data[l][m]
        if not central: y = y - float64(k)*diagonal.data[l][k]
        y = half*y
        if l > 0:
          r.data[2*pairs + l - 1][column] =
            element(E, cartanScale(l)*(prefix - float64(l)*y))
        prefix = prefix + y
      when group == UnitaryGroup:
        r.data[N*N - 1][column] = element(E, sqrt(2.0/float64(N))*prefix)

# The adjoint representation of the algebra

func commutatorEntry[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G];
  kind, i, j, p, q: int
): T {.untyped, acceleratorInline.} =
  ## Entry (p, q) of [x, t] for the generator t of kind 0, (E_ji - E_ij)/2 of
  ## the pair (i, j), of kind 1, i(E_ij + E_ji)/2, or of kind 2, Cartan
  ## generator i
  var s = default(T)

  when isComplexType(T):
    if kind == 2:
      let k = i
      var d = 0.0

      if q < k: d = d + 1.0
      elif q == k: d = d - float64(k)
      if p < k: d = d - 1.0
      elif p == k: d = d + float64(k)
      if d != 0.0:
        s = timesI((0.5*cartanScale(k)*d)*x.data[p][q])
  if kind < 2:
    let sign = if kind == 0: -1.0 else: 1.0

    if q == j: s = s + sign*x.data[p][i]
    if q == i: s = s + x.data[p][j]
    if p == i: s = s - sign*x.data[j][q]
    if p == j: s = s - x.data[i][q]
    when isComplexType(T):
      if kind == 1: s = timesI(s)
    s = 0.5*s
  s

func adjointAlgebraStructuredInto*[T, E; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[E, K, H];
  tag: typedesc[S];
  x: TaggedMatrix[T, N, G];
  antihermitian: bool
) {.untyped, acceleratorInline.} =
  ## ad(x) of the algebra of tag S, of U(n), SU(n), O(n) or SO(n): column b
  ## holds the coordinates of [x, t_b], from its entries on and above the
  ## diagonal when antihermitian, and of its projection otherwise
  const
    group = groupKind(S)
    real = isReal(group)
    pairs = N*(N - 1) div 2
    step = when real: 1 else: 2
    cartans = when real: 0 else: N - 1

  for b in 0..<K:
    let
      kind =
        if b < step*pairs: (when real: 0 else: b mod 2)
        elif b < step*pairs + cartans: 2
        else: 3
      s = if kind < 2: b div step else: 0
      i = if kind < 2: pairRow(N, s) else: b - step*pairs + 1
      j = if kind < 2: pairColumn(N, s) else: 0
    var row = 0

    if kind == 3:
      for a in 0..<K: r.data[a][b] = element(E, default(typeof(realComponent(
        x.data[0][0]))))
    else:
      for p in 0..<N:
        for q in p + 1..<N:
          let c = commutatorEntry(x, kind, i, j, p, q)
          when real:
            if antihermitian: r.data[row][b] = element(E, -2.0*c)
            else:
              r.data[row][b] =
                element(E, commutatorEntry(x, kind, i, j, q, p) - c)
          else:
            if antihermitian:
              r.data[row][b] = element(E, -2.0*realComponent(c))
              r.data[row + 1][b] = element(E, 2.0*imagPart(c))
            else:
              let e = commutatorEntry(x, kind, i, j, q, p)
              r.data[row][b] = element(E, realComponent(e) - realComponent(c))
              r.data[row + 1][b] = element(E, imagPart(c) + imagPart(e))
          row += step
      when not real:
        var prefix = imagPart(commutatorEntry(x, kind, i, j, 0, 0))

        for l in 1..<N:
          let y = imagPart(commutatorEntry(x, kind, i, j, l, l))
          r.data[2*pairs + l - 1][b] =
            element(E, cartanScale(l)*(prefix - float64(l)*y))
          prefix = prefix + y
        when group == UnitaryGroup:
          r.data[N*N - 1][b] = element(E, sqrt(2.0/float64(N))*prefix)

# The two-index representations of U(n) and SU(n), in the basis of
# algebrabases' putBasis: e_(i,j) = (E_ji ± E_ij)/sqrt(2) for i > j, in the
# order (1, 0), (2, 0), (2, 1), ..., then E_dd for the symmetric one

func twoIndexStructuredInto*[T; N, K: static[int]; G, H, I; S, P](
  r: var TaggedMatrix[T, K, I];
  tag: typedesc[S];
  mode: typedesc[P];
  u: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H]
) {.untyped, acceleratorInline.} =
  ## r_AB = tr(e_A† u e_B uᵀ), or its derivative along du: u_ik u_jl ±
  ## u_il u_jk for A = (i, j) and B = (k, l), sqrt(2) u_id u_jd and
  ## sqrt(2) u_dk u_dl against a diagonal E_dd, and u_dd'²
  const
    symmetric = representationKind(S) == SymmetricRepresentation
    pairs = N*(N - 1) div 2
    sign = when symmetric: 1.0 else: -1.0
    root = 1.4142135623730951
  var a = 0

  for i in 1..<N:
    for j in 0..<i:
      var b = 0

      for k in 1..<N:
        for l in 0..<k:
          r.data[a][b] = plainProduct(P, u, du, i, k, j, l) +
            sign*plainProduct(P, u, du, i, l, j, k)
          inc b
      when symmetric:
        for d in 0..<N:
          r.data[a][pairs + d] = root*plainProduct(P, u, du, i, d, j, d)
      inc a
  when symmetric:
    for e in 0..<N:
      var b = 0

      for k in 1..<N:
        for l in 0..<k:
          r.data[pairs + e][b] = root*plainProduct(P, u, du, e, k, e, l)
          inc b
      for d in 0..<N:
        r.data[pairs + e][pairs + d] = plainProduct(P, u, du, e, d, e, d)

func twoIndexAlgebraStructuredInto*[T; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[T, K, H];
  tag: typedesc[S];
  x: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## r_AB = tr(e_A† (x e_B + e_B xᵀ)): x_jl δ_ik ± x_jk δ_il + x_ik δ_jl ±
  ## x_il δ_jk for A = (i, j) and B = (k, l), and the like for the
  ## diagonal
  const
    symmetric = representationKind(S) == SymmetricRepresentation
    pairs = N*(N - 1) div 2
    sign = when symmetric: 1.0 else: -1.0
    root = 1.4142135623730951
  var a = 0

  for i in 1..<N:
    for j in 0..<i:
      var b = 0

      for k in 1..<N:
        for l in 0..<k:
          var s = default(T)

          if i == k: s = s + x.data[j][l]
          if i == l: s = s + sign*x.data[j][k]
          if j == l: s = s + x.data[i][k]
          if j == k: s = s + sign*x.data[i][l]
          r.data[a][b] = s
          inc b
      when symmetric:
        for d in 0..<N:
          var s = default(T)

          if i == d: s = s + x.data[j][d]
          if j == d: s = s + x.data[i][d]
          r.data[a][pairs + d] = root*s
      inc a
  when symmetric:
    for e in 0..<N:
      var b = 0

      for k in 1..<N:
        for l in 0..<k:
          var s = default(T)

          if e == k: s = s + x.data[e][l]
          if e == l: s = s + x.data[e][k]
          r.data[pairs + e][b] = root*s
          inc b
      for d in 0..<N:
        r.data[pairs + e][pairs + d] =
          if e == d: 2.0*x.data[d][d] else: default(T)

# The adjoint representation of su(2) and su(3), by their structure
# constants

func adjointAlgebraSmallInto*[T, E; N, K: static[int]; G, H; S](
  r: var TaggedMatrix[E, K, H];
  tag: typedesc[S];
  x: TaggedMatrix[T, N, G];
  antihermitian: bool
) {.untyped, acceleratorInline.} =
  ## ad(x) of su(2) or su(3): ad(x)_ab = Σ_c f_cba x^c, with the coordinates
  ## x^c of x (of its projection unless antihermitian) and the structure
  ## constants f of generators.nim written out, [t_c, t_b] = Σ_a f_cba t_a
  ## (Georgi, "Lie Algebras in Particle Physics", 2nd ed., chapter 7, for
  ## su(3), in the basis and signs of generators.nim)
  type R = typeof(realComponent(default(T)))
  const half3 = 0.8660254037844386
  var v = default(Vector[R, K])

  coordinatesInto(v, S, x, antihermitian)
  let zero = default(R)

  when N == 2:
      r.data[0][0] = element(E, zero)
      r.data[0][1] = element(E, v.data[2])
      r.data[0][2] = element(E, -v.data[1])
      r.data[1][0] = element(E, -v.data[2])
      r.data[1][1] = element(E, zero)
      r.data[1][2] = element(E, v.data[0])
      r.data[2][0] = element(E, v.data[1])
      r.data[2][1] = element(E, -v.data[0])
      r.data[2][2] = element(E, zero)
  else:
      r.data[0][0] = element(E, zero)
      r.data[0][1] = element(E, v.data[6])
      r.data[0][2] = element(E, -0.5*v.data[4])
      r.data[0][3] = element(E, -0.5*v.data[5])
      r.data[0][4] = element(E, 0.5*v.data[2])
      r.data[0][5] = element(E, 0.5*v.data[3])
      r.data[0][6] = element(E, -v.data[1])
      r.data[0][7] = element(E, zero)
      r.data[1][0] = element(E, -v.data[6])
      r.data[1][1] = element(E, zero)
      r.data[1][2] = element(E, 0.5*v.data[5])
      r.data[1][3] = element(E, -0.5*v.data[4])
      r.data[1][4] = element(E, 0.5*v.data[3])
      r.data[1][5] = element(E, -0.5*v.data[2])
      r.data[1][6] = element(E, v.data[0])
      r.data[1][7] = element(E, zero)
      r.data[2][0] = element(E, 0.5*v.data[4])
      r.data[2][1] = element(E, -0.5*v.data[5])
      r.data[2][2] = element(E, zero)
      r.data[2][3] = element(E, 0.5*v.data[6] + half3*v.data[7])
      r.data[2][4] = element(E, -0.5*v.data[0])
      r.data[2][5] = element(E, 0.5*v.data[1])
      r.data[2][6] = element(E, -0.5*v.data[3])
      r.data[2][7] = element(E, -half3*v.data[3])
      r.data[3][0] = element(E, 0.5*v.data[5])
      r.data[3][1] = element(E, 0.5*v.data[4])
      r.data[3][2] = element(E, -0.5*v.data[6] - half3*v.data[7])
      r.data[3][3] = element(E, zero)
      r.data[3][4] = element(E, -0.5*v.data[1])
      r.data[3][5] = element(E, -0.5*v.data[0])
      r.data[3][6] = element(E, 0.5*v.data[2])
      r.data[3][7] = element(E, half3*v.data[2])
      r.data[4][0] = element(E, -0.5*v.data[2])
      r.data[4][1] = element(E, -0.5*v.data[3])
      r.data[4][2] = element(E, 0.5*v.data[0])
      r.data[4][3] = element(E, 0.5*v.data[1])
      r.data[4][4] = element(E, zero)
      r.data[4][5] = element(E, -0.5*v.data[6] + half3*v.data[7])
      r.data[4][6] = element(E, 0.5*v.data[5])
      r.data[4][7] = element(E, -half3*v.data[5])
      r.data[5][0] = element(E, -0.5*v.data[3])
      r.data[5][1] = element(E, 0.5*v.data[2])
      r.data[5][2] = element(E, -0.5*v.data[1])
      r.data[5][3] = element(E, 0.5*v.data[0])
      r.data[5][4] = element(E, 0.5*v.data[6] - half3*v.data[7])
      r.data[5][5] = element(E, zero)
      r.data[5][6] = element(E, -0.5*v.data[4])
      r.data[5][7] = element(E, half3*v.data[4])
      r.data[6][0] = element(E, v.data[1])
      r.data[6][1] = element(E, -v.data[0])
      r.data[6][2] = element(E, 0.5*v.data[3])
      r.data[6][3] = element(E, -0.5*v.data[2])
      r.data[6][4] = element(E, -0.5*v.data[5])
      r.data[6][5] = element(E, 0.5*v.data[4])
      r.data[6][6] = element(E, zero)
      r.data[6][7] = element(E, zero)
      r.data[7][0] = element(E, zero)
      r.data[7][1] = element(E, zero)
      r.data[7][2] = element(E, half3*v.data[3])
      r.data[7][3] = element(E, -half3*v.data[2])
      r.data[7][4] = element(E, half3*v.data[5])
      r.data[7][5] = element(E, -half3*v.data[4])
      r.data[7][6] = element(E, zero)
      r.data[7][7] = element(E, zero)

{.pop.}
