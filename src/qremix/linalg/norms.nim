#[
file: src/qremix/linalg/norms.nim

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

## Norms and inner products of site matrices: the matrix norms of every
## matrix, and under their own names, `lieNorm2`, `lieNorm` and
## `lieInnerProduct`, the norm and inner product of each Lie algebra and Lie
## group.
##
## - Every matrix, of a set or not: norm2(a) = Re tr(a† a), the square of
##   the Frobenius norm (tensors' norm2), and innerProduct(a, b) = tr(a† b),
##   complex for complex matrices, whose real part is `redot`. Vectors keep
##   `dot`. These are what the reductions of fields sum, so a field's norm2
##   is the sum of its sites' norm2.
## - An algebra element x = Σ_a x^a t_a: lieInnerProduct(x, y) =
##   Σ_a x^a y^a and lieNorm2(x) = Σ_a (x^a)², in the normalization of the
##   generators t_a (see generators.nim): 2 Re tr(x† y) in the fundamental
##   representation, as Grid and QEX normalize theirs, and through the
##   coordinates in every other representation.
## - A group element u: lieNorm2(u) = d(1, u)², the square of the invariant
##   (geodesic) distance from the identity in the metric of the algebra's
##   inner product, |log u|² for the shortest logarithm in the algebra:
##   2 Σ_i θ_i² over the eigenphases θ_i of u in (-π, π], with those of
##   SU(n) moved by 2π so that they add to zero, as the shortest logarithm
##   in su(n) has them. An orthogonal matrix of determinant -1, which no path
##   joins to the identity, has norm +∞. Defined in the fundamental
##   representation. Groups have no lieInnerProduct.
##
## The other norms treat every matrix as General: maxNorm, the largest
## |a_ij|; oneNorm and infinityNorm, the largest column and row sums of
## |a_ij|; and operatorNorm, the largest singular value.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/inverses
import qremix/linalg/eigensystems
import qremix/linalg/algebrabases
import qremix/linalg/algebraprojections

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

# Inner products

template lieInnerProduct*[T; N: static[int]; G](
  x: TaggedMatrix[T, N, Algebra[G]];
  y: TaggedMatrix[T, N, Algebra[G]]
): untyped {.untyped.} =
  ## ⟨x, y⟩ = Σ_a x^a y^a, the invariant inner product of the algebra in the
  ## normalization of its generators: 2 Re tr(x† y) in the fundamental
  ## representation, and through coordinates in the others. A real number.
  block:
    when representationKind(G) == FundamentalRepresentation:
      2.0*redot(general(x), general(y))
    else:
      dot(coordinates(x), coordinates(y))

func innerProduct*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): T {.untyped, acceleratorInline.} =
  ## tr(a† b), complex for complex matrices: the Hermitian inner product of
  ## matrices, of a set or not
  dot(general(a), general(b))

func innerProduct*[T; N: static[int]](
  a, b: Vector[T, N]
): T {.untyped, acceleratorInline.} =
  ## Σ_i conj(a_i) b_i, tensors' dot
  dot(a, b)

# Norms of algebras and groups

template lieNorm2*[T; N: static[int]; G](
  x: TaggedMatrix[T, N, Algebra[G]]
): untyped {.untyped.} =
  ## ⟨x, x⟩ = Σ_a (x^a)², the squared norm of the algebra element x: 2 Re
  ## tr(x† x) in the fundamental representation
  lieInnerProduct(x, x)

func groupDistance2Into*[T; N: static[int]; G: LieGroup; R](
  u: TaggedMatrix[T, N, G];
  r: var R
) {.untyped, acceleratorInline.} =
  ## r = lieNorm2(u), in double precision
  const group = groupKind(G)

  when representationKind(G) != FundamentalRepresentation:
    {.error: "the norm of a group is defined in its fundamental " &
             "representation".}
  let x = general(widen(u))
  var d = default(typeof(realComponent(x.data[0][0])))

  when N == 1:
    when group == UnitaryGroup:
      let t = atan2(imagPart(x.data[0][0]), realComponent(x.data[0][0]))

      d = 2.0*t*t
    elif group == OrthogonalGroup:
      let zero = realConstant(typeof(d), 0.0)

      d = remixChoose(realComponent(x.data[0][0]) < 0.0, inv(zero), zero)
  elif N == 2 and (group == SpecialUnitaryGroup or
                   group == SymplecticGroup):
    # u = cos θ + i sin θ n·σ, and (u - u†)/2 has norm2 2 sin² θ
    let
      s = sqrt(0.5*norm2((x - adj(x))*0.5))
      c = 0.5*realComponent(trace(x))
      t = atan2(s, c)

    d = 4.0*t*t
  elif N == 2 and group == SpecialOrthogonalGroup:
    let t = atan2(0.5*(x.data[1][0] - x.data[0][1]),
                  0.5*(x.data[0][0] + x.data[1][1]))

    d = 4.0*t*t
  elif N == 3 and group == SpecialOrthogonalGroup:
    # cos θ = (tr u - 1)/2, and (u - uᵀ)/2 has norm2 2 sin² θ
    let
      s = sqrt(0.5*norm2((x - adj(x))*0.5))
      c = 0.5*(trace(x) - 1.0)
      t = atan2(s, c)

    d = 4.0*t*t
  else:
    var theta = default(Vector[typeof(d), N])

    eigenphasesInto(x, theta)
    when group == SpecialUnitaryGroup:
      # Phases that add to 2π m: the m largest go down by 2π, or the -m
      # smallest up, which gives the shortest logarithm in su(N)
      var total = theta.data[0]

      for i in 1..<N: total = total + theta.data[i]

      let
        m = roundToInteger(total*(0.5/3.141592653589793))
        turn = realConstant(typeof(d), 6.283185307179586)
        zero = realConstant(typeof(d), 0.0)

      for i in 0..<N:
        let
          down = realConstant(typeof(d), float64(N - 1 - i)) < m
          up = realConstant(typeof(d), float64(i)) < -m

        theta.data[i] = theta.data[i] - remixChoose(down, turn, zero) +
                        remixChoose(up, turn, zero)
    for i in 0..<N: d = d + theta.data[i]*theta.data[i]
    d = 2.0*d
    when group == OrthogonalGroup:
      d = remixChoose(realComponent(determinantOf(x)) < 0.0,
                      inv(realConstant(typeof(d), 0.0)), d)
  r = convertPrecision(R, d)

template lieNorm2*[T; N: static[int]; G: LieGroup](
  u: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## d(1, u)², the squared invariant distance of the group element u from
  ## the identity: |log u|² in the algebra's norm, 2 Σ θ_i² over the
  ## eigenphases of u (the shortest logarithm in su(n) for SU(n)), +∞ for
  ## an orthogonal matrix of determinant -1. Closed forms for SU(2), Sp(2),
  ## SO(2), SO(3) and U(1); the eigenphases of the shifted QR algorithm
  ## (see eigenphases) otherwise. In double precision.
  block:
    var r = default(typeof(realComponent(u.data[0][0])))

    groupDistance2Into(u, r)
    r

template norm*(x: untyped): untyped {.untyped.} =
  ## sqrt(norm2(x)), for every type that has norm2
  sqrt(norm2(x))

template lieNorm*(x: untyped): untyped {.untyped.} =
  ## sqrt(lieNorm2(x)): the norm of an algebra element, or the invariant
  ## distance of a group element from the identity
  sqrt(lieNorm2(x))

# The norms of General matrices

template maxNorm*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The largest |a_ij|. Like the norms below, computed for a divided by
  ## its largest |re| or |im|, so that no square overflows or underflows.
  block:
    let
      scale = scaleOf(a)
      x = a*inv(scale)
    var s = norm2(x.data[0][0])

    for i in 0..<N:
      for j in 0..<N: s = max(s, norm2(x.data[i][j]))
    sqrt(s)*scale

template oneNorm*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The largest sum of |a_ij| over a column, the operator norm of a on the
  ## 1-norm of vectors
  block:
    let
      scale = scaleOf(a)
      x = a*inv(scale)
    var best = default(typeof(realComponent(x.data[0][0])))

    for j in 0..<N:
      var s = sqrt(norm2(x.data[0][j]))

      for i in 1..<N: s = s + sqrt(norm2(x.data[i][j]))
      best = max(best, s)
    best*scale

template infinityNorm*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The largest sum of |a_ij| over a row, the operator norm of a on the
  ## ∞-norm of vectors
  block:
    let
      scale = scaleOf(a)
      x = a*inv(scale)
    var best = default(typeof(realComponent(x.data[0][0])))

    for i in 0..<N:
      var s = sqrt(norm2(x.data[i][0]))

      for j in 1..<N: s = s + sqrt(norm2(x.data[i][j]))
      best = max(best, s)
    best*scale

template operatorNorm*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## The largest singular value, the operator norm of a on the Euclidean
  ## norm of vectors (1 for a matrix of a group)
  block:
    let s = singularValues(a)

    s.data[0]

{.pop.}

# Operation counts

template innerProductFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of innerProduct of two sites of type m,
  ## and of lieInnerProduct and lieNorm2 of algebra elements, in the
  ## fundamental representation
  N*N*multiplyAddFlops(isComplexType(T)) + 1

template lieNorm2Flops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of lieNorm2 of a site of type m: for a
  ## group element, by its eigenphases (the closed forms take far fewer)
  when G is LieGroup: shiftedQrFlops(N, isComplexType(T)) + 4*N + 4
  else: innerProductFlops(m)

template operatorNormFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  when G is LieGroup: 0
  else: oneSidedJacobiFlops(N, isComplexType(T), false)
