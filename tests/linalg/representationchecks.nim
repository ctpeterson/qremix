#[
file: tests/linalg/representationchecks.nim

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

## The checks of trepresentations.nim and trepresentationsprecision.nim, with
## no exponential, where group elements are products of rotations in planes.
## The map of a group is a homomorphism to unitary (orthogonal) matrices
## that is equivariant with the map of its algebra, which agrees with the
## generators; Ad(u) is orthogonal and moves coordinates as u x u† does, and
## ad(x) is antisymmetric and gives the coordinates of commutators. The maps
## of group elements are quadratic, so a central difference gives their
## tangents exactly, and the cotangents are the adjoints of the tangents.

import std/math
import qremix
import qremix/linalg/scalars
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import qremix/linalg/representations
import qremix/linalg/adjoint
import algebracases

export algebracases

func bound[T; N: static[int]; G; U; H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[U, N, H]
): float64 {.untyped.} =
  ## |a| |b|, which bounds Re tr(a† b) and sets the scale of its rounding
  ## when the sum cancels
  sqrt(squaredSize(a)*squaredSize(b))

proc checkRepresentation*[T; N: static[int]; G; K: static[int]; H](
  fundamental: typedesc[TaggedMatrix[T, N, G]];
  target: typedesc[TaggedMatrix[T, K, H]];
  name: string
) {.untyped.} =
  const d = algebraDimension(TaggedMatrix[T, N, G])
  type
    R = typeof(realComponent(default(T)))
    Coefficients = Vector[R, tensorExtent(d)]
  let
    u = randomGroup(TaggedMatrix[T, N, G], 1)
    v = randomGroup(TaggedMatrix[T, N, G], 2)
    ru = representation(u, TaggedMatrix[T, K, H])
    rv = representation(v, TaggedMatrix[T, K, H])
    one = identity(Matrix[T, K])

  expect(near(
    representation(u*v, TaggedMatrix[T, K, H]), general(ru)*general(rv)),
         name & ": a homomorphism")
  expect(near(general(ru)*adj(general(ru)), one), name & ": unitary")
  expect(near(
    representation(identity(TaggedMatrix[T, N, G]), TaggedMatrix[T, K, H]),
              one), name & ": the unit to the unit")

  # The algebra: generators, commutators, and equivariance
  let
    x = fromCoordinates(TaggedMatrix[T, N, G], randomVector(Coefficients, 3))
    y = fromCoordinates(TaggedMatrix[T, N, G], randomVector(Coefficients, 4))
    rx = representation(x, TaggedMatrix[T, K, H])
    ry = representation(y, TaggedMatrix[T, K, H])
  expect(near(rx, fromCoordinates(TaggedMatrix[T, K, H], coordinates(x))),
         name & ": the algebra map agrees with the generators")
  let
    xy = general(x)*general(y) - general(y)*general(x)
    bracket = lieAlgebraProjection(xy, TaggedMatrix[T, N, G])
  expect(near(representation(bracket, TaggedMatrix[T, K, H]),
              general(rx)*general(ry) - general(ry)*general(rx)),
         name & ": a homomorphism of algebras")
  let moved = lieAlgebraProjection(general(u)*general(x)*adj(general(u)),
                                   TaggedMatrix[T, N, G])
  expect(near(representation(moved, TaggedMatrix[T, K, H]),
              general(ru)*general(rx)*adj(general(ru))),
         name & ": equivariant")

  # Tangents: exact central differences of a quadratic map
  let
    du = randomGeneral(TaggedMatrix[T, N, G], 5)
    h = 0.25
    up = trusted(TaggedMatrix[T, N, G], general(u) + h*du)
    down = trusted(TaggedMatrix[T, N, G], general(u) - h*du)
    difference = (1.0/(2.0*h))*(
      general(representation(up, TaggedMatrix[T, K, H])) -
      general(representation(down, TaggedMatrix[T, K, H])))
    tangent = representationTangent(u, du, TaggedMatrix[T, K, H])
  expect(near(tangent, difference), name & ": tangent")

  let
    sigma = randomGeneral(TaggedMatrix[T, K, H], 6)
    c = representationCotangent(u, sigma, TaggedMatrix[T, K, H])
    left = realProduct(sigma, tangent)
  expect(near(left, realProduct(c, du), bound(sigma, tangent), tolerance(T)),
         name & ": cotangent")

  let
    dx = randomGeneral(TaggedMatrix[T, N, G], 7)
    at = representationTangent(x, dx, TaggedMatrix[T, K, H])
    ac = representationCotangent(x, sigma, TaggedMatrix[T, K, H])
    right = realProduct(sigma, at)
  expect(near(
    at, representation(lieAlgebraProjection(dx, TaggedMatrix[T, N, G]),
                                  TaggedMatrix[T, K, H])),
         name & ": algebra tangent")
  expect(near(right, realProduct(ac, dx), bound(sigma, at), tolerance(T)),
         name & ": algebra cotangent")

proc checkAdjoint*[T; N: static[int]; G](
  fundamental: typedesc[TaggedMatrix[T, N, G]];
  name: string
) {.untyped.} =
  const d = algebraDimension(TaggedMatrix[T, N, G])
  type
    R = typeof(realComponent(default(T)))
    Coefficients = Vector[R, tensorExtent(d)]
  let
    u = randomGroup(TaggedMatrix[T, N, G], 11)
    a = adjointAction(u)
    x = fromCoordinates(TaggedMatrix[T, N, G], randomVector(Coefficients, 12))
    y = fromCoordinates(TaggedMatrix[T, N, G], randomVector(Coefficients, 13))
    b = adjointAction(x)
    moved = lieAlgebraProjection(general(u)*general(x)*adj(general(u)),
                                 TaggedMatrix[T, N, G])
    xy = general(x)*general(y) - general(y)*general(x)
    bracket = lieAlgebraProjection(xy, TaggedMatrix[T, N, G])
    one = identity(Matrix[R, tensorExtent(d)])
  var
    moveError = 0.0
    bracketError = 0.0
  let
    mx = a*coordinates(x)
    cx = coordinates(moved)
    by = b*coordinates(y)
    cb = coordinates(bracket)
  for i in 0..<d:
    let
      e = toDouble(mx.data[i] - cx.data[i])
      f = toDouble(by.data[i] - cb.data[i])
    moveError = max(moveError, e*e)
    bracketError = max(bracketError, f*f)
  expect(moveError <= tolerance(T)*float64(d), name & ": Ad moves coordinates")
  expect(bracketError <= tolerance(T)*float64(d),
         name & ": ad gives commutators")
  expect(near(a*adj(a), one), name & ": Ad orthogonal")
  expect(near(b, -adj(b)), name & ": ad antisymmetric")

  let
    du = randomGeneral(TaggedMatrix[T, N, G], 14)
    h = 0.25
    up = trusted(TaggedMatrix[T, N, G], general(u) + h*du)
    down = trusted(TaggedMatrix[T, N, G], general(u) - h*du)
    difference = (1.0/(2.0*h))*(adjointAction(up) - adjointAction(down))
    tangent = adjointActionTangent(u, du)
  expect(near(tangent, difference), name & ": Ad tangent")
  let
    sigma = randomGeneral(Matrix[R, tensorExtent(d)], 15)
    c = adjointActionCotangent(u, sigma)
    left = realProduct(sigma, tangent)
  expect(near(left, realProduct(c, du), bound(sigma, tangent), tolerance(T)),
         name & ": Ad cotangent")
  let
    dx = randomGeneral(TaggedMatrix[T, N, G], 16)
    bt = adjointActionTangent(x, dx)
    bc = adjointActionCotangent(x, sigma)
    right = realProduct(sigma, bt)
  expect(near(right, realProduct(bc, dx), bound(sigma, bt), tolerance(T)),
         name & ": ad cotangent")
