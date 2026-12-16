#[
file: src/qremix/linalg/random.nim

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

## Random group and algebra elements: Haar-distributed elements of every
## group, and Gaussian elements of its algebra, made from Gaussian site
## values, as rng/sitevalues.nim draws them.
##
## ```nim
## var s = siteStream(Philox4x64, seed, globalSite)
## let
##   u = haar(s, SpecialUnitaryMatrix[D, 3])
##   p = gaussianAlgebra(s, SpecialUnitaryMatrix[D, 3])
##   z = gaussianGeneral(s, Matrix[Complex[D], 3])
##   v = haarFromGaussian(z, SpecialUnitaryMatrix[D, 3])
## ```
##
## haar and gaussianAlgebra draw from a stream of one site;
## haarFromGaussian and fromCoordinates take numbers that are already drawn,
## at one site or in the lanes of a SIMD word. A Gaussian algebra element has
## independent standard normal coordinates, density ∝ exp(-|x|²/2) with
## |x|² = -2 tr x², the momenta of a hybrid Monte Carlo update, as Grid's
## `GaussianFundamentalLieAlgebraMatrix` makes them
## (https://github.com/paboyle/Grid; see ATTRIBUTION.md).
##
## A Haar element is the unitary factor q of z = q r, for z of independent
## standard normal entries, with the diagonal of r positive (Mezzadri,
## "How to generate random matrices from the classical compact groups",
## Notices AMS 54 (2007) 592): `gramSchmidt` of factorizations.nim. Then
## SU(n) multiplies the last column of q by det q̄, and SO(n) by det q, which
## keeps the distribution invariant. Sp(2n) orthonormalizes columns k and
## k + n together, the second (-c̄; ā) for the first (a; c), the quaternionic
## form of the same algorithm; SU(2) normalizes one complex pair, a point of
## the sphere S³. Each is invariant under the group acting on the left,
## since the group maps Gaussian columns to Gaussian columns and commutes
## with the orthonormalization.

import qremix/field/tensors
import qremix/field/groups
import qremix/rng/sitevalues
import qremix/linalg/scalars
import qremix/linalg/factorizations
import qremix/linalg/inverses
import qremix/linalg/algebrabases
import qremix/linalg/representationmaps
import qremix/linalg/representations
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import qremix/linalg/algebraflops

export algebraflops

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func symplecticFromGaussian[T; N: static[int]](
  z: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## Columns k and k + n, for k < n = N/2, made orthonormal against those
  ## before them from column k of z: classical Gram-Schmidt, applied twice
  ## (Giraud, Langou and Rozložník, Comput. Math. Appl. 50 (2005) 1069), on
  ## the pairs of columns (a; c), (-c̄; ā) that make Sp(2n)
  const h = N div 2
  let one = realConstant(T, 1.0)
  var q = default(Matrix[T, N])

  for k in 0..<h:
    var v = default(Vector[T, N])

    for i in 0..<N: v.data[i] = z.data[i][k]
    # Twice, as one pass of classical Gram-Schmidt loses orthogonality
    for pass in 0..1:
      for j in 0..<k:
        for partner in 0..1:
          let c = j + partner*h
          var s = default(T)

          for i in 0..<N: s = s + conj(q.data[i][c])*v.data[i]
          for i in 0..<N: v.data[i] = v.data[i] - s*q.data[i][c]
    var size2 = norm2(v.data[0])

    for i in 1..<N: size2 = size2 + norm2(v.data[i])
    let scale = inv(sqrt(remixChoose(size2 > 0.0, size2, one)))

    for i in 0..<h:
      let
        a = scale*v.data[i]
        c = scale*v.data[i + h]
      q.data[i][k] = a
      q.data[i + h][k] = c
      q.data[i][k + h] = -conj(c)
      q.data[i + h][k + h] = conj(a)
  q

func haarFromGaussianOf[T; N: static[int]; E; G](
  z: TaggedMatrix[T, N, E];
  tag: typedesc[G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The Haar element of the group of tag G, in its fundamental
  ## representation, from z
  const group = groupKind(G)

  when group == SpecialUnitaryGroup and N == 2:
    let
      a = z.data[0][0]
      b = z.data[1][0]
      size2 = norm2(a) + norm2(b)
      scale = inv(sqrt(remixChoose(size2 > 0.0, size2,
                                   realConstant(T, 1.0))))
      x = scale*a
      y = scale*b
    result.data[0][0] = x
    result.data[0][1] = -conj(y)
    result.data[1][0] = y
    result.data[1][1] = conj(x)
  elif group == SymplecticGroup:
    let wide = symplecticFromGaussian(general(widen(z)))
    result = convertPrecision(Matrix[T, N], wide)
  else:
    result = gramSchmidt(z)
    when isSpecial(group):
      let d = conj(determinant(result))
      for i in 0..<N: result.data[i][N - 1] = result.data[i][N - 1]*d

func haarFromGaussian*[T; N: static[int]; E; U; K: static[int]; G: LieGroup](
  z: TaggedMatrix[T, N, E];
  target: typedesc[TaggedMatrix[U, K, G]]
): TaggedMatrix[T, K, G] {.untyped, acceleratorInline.} =
  ## The Haar-distributed element of target's group, in target's
  ## representation, made from z, an N by N matrix of independent standard
  ## normal numbers, N = fundamentalSize(target), complex for complex groups
  ## (real and imaginary parts each standard normal) and real for O(n) and
  ## SO(n). It works in the lanes of a word too. SU(2) uses only the first
  ## column of z, and Sp(2n) only the first n. The unitary factor of the QR
  ## decomposition with a positive diagonal, with the determinant fixed for
  ## SU(n) and SO(n), as Mezzadri, Notices AMS 54 (2007) 592, shows to be
  ## Haar-distributed; Sp(2n) by its quaternionic form, and SU(2) by the
  ## normalized first column, a uniform point of the sphere S³.
  const n = fundamentalSize(TaggedMatrix[U, K, G])

  when n != N: {.error: "z is not of the size of target's group".}
  when representationKind(G) == FundamentalRepresentation:
    result = trusted(TaggedMatrix[T, K, G], haarFromGaussianOf(z, G))
  else: representGroupInto(result, G, haarFromGaussianOf(z, G))

{.pop.}

template gaussianGeneral*[R; U; N: static[int]; E](
  r: var R;
  target: typedesc[TaggedMatrix[U, N, E]]
): untyped {.untyped.} =
  ## A matrix of target's type, General, of independent standard normal
  ## numbers drawn from the site stream r
  block:
    var z = default(Matrix[U, N])

    gaussian(z, r)
    z

template haar*[R; U; K: static[int]; G](
  r: var R;
  target: typedesc[TaggedMatrix[U, K, G]]
): untyped {.untyped.} =
  ## A Haar-distributed element of target's group, in target's
  ## representation, from the site stream r: haarFromGaussian of an n by n
  ## matrix of standard normal numbers, n = fundamentalSize(target)
  block:
    const n = fundamentalSize(TaggedMatrix[U, K, G])
    var z = default(Matrix[U, n])

    gaussian(z, r)
    haarFromGaussian(z, TaggedMatrix[U, K, G])

template gaussianAlgebra*[R; U; K: static[int]; G](
  r: var R;
  target: typedesc[TaggedMatrix[U, K, G]]
): untyped {.untyped.} =
  ## An element of the algebra of target's group, in target's
  ## representation, with independent standard normal coordinates drawn
  ## from the site stream r: fromCoordinates of them
  block:
    const d = algebraDimension(TaggedMatrix[U, K, G])
    var v = default(Vector[typeof(realComponent(default(U))), d])

    gaussian(v, r)
    fromCoordinates(TaggedMatrix[U, K, G], v)

func symplecticFromGaussianCount(n: int): int =
  ## Operations of symplecticFromGaussian for N = n, complex numbers
  let h = n div 2
  result = 0
  for k in 0..<h:
    result += 2*k*2*(n*multiplyAddFlops(true) + n*(multiplyFlops(true) +
                                                    addFlops(true)))
    result += n*modulusSquaredFlops(true) - 1 + 2 + n*realTimesFlops(true)

template haarFromGaussianFlops*[T; N: static[int]; G](
  target: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of haarFromGaussian(z, target), and of
  ## haar(r, target) after the draws
  const
    n = fundamentalSize(TaggedMatrix[T, N, G])
    group = groupKind(G)
    complex = isComplexType(T)
  (when group == SpecialUnitaryGroup and n == 2:
     2*modulusSquaredFlops(true) - 1 + 2 + 2*realTimesFlops(true)
   elif group == SymplecticGroup: symplecticFromGaussianCount(n)
   elif isSpecial(group):
     gramSchmidtFlops(Matrix[T, n]) + determinantFlops(n, complex) +
       n*multiplyFlops(complex)
   else: gramSchmidtFlops(Matrix[T, n])) +
    representGroupCount(Dimension[n], G, complex)

template haarFlops*(target: typedesc): int {.untyped.} =
  haarFromGaussianFlops(target)

template gaussianAlgebraFlops*(target: typedesc): int {.untyped.} =
  ## Real floating-point operations of gaussianAlgebra(r, target) after the
  ## draws: those of fromCoordinates
  fromCoordinatesFlops(target)
