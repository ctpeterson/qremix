#[
file: tests/linalg/generatorchecks.nim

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

## The checks of tgenerators.nim and tgeneratorsprecision.nim, with no
## exponential, for one group or algebra type: the generators are orthogonal
## with the norms of their representation and close under commutators with
## the structure constants of the fundamental one, which are totally
## antisymmetric; coordinates and fromCoordinates are inverse; a projection
## is idempotent and orthogonal; and the cotangents are the adjoints of the
## tangents.

import qremix
import qremix/linalg/scalars
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import algebracases

export algebracases

proc checkAlgebra*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  name: string
) {.untyped.} =
  const d = algebraDimension(TaggedMatrix[T, N, G])
  type
    A = TaggedMatrix[T, N, Algebra[G]]
    R = typeof(realComponent(default(T)))
  let
    t = generators(TaggedMatrix[T, N, G])
    f = structureConstants(TaggedMatrix[T, N, G])
    tol = tolerance(T)
  var kappa = default(array[d, float64])

  for a in 0..<d: kappa[a] = generatorNormalization(TaggedMatrix[T, N, G], a)

  # Orthogonal, with the norms of the representation
  var worst = 0.0
  for a in 0..<d:
    for b in 0..<d:
      let
        expected = if a == b: kappa[a] else: 0.0
        e = 2.0*realProduct(t[a], t[b]) - expected
      worst = max(worst, e*e)
  expect(worst <= tol*float64(N), name & ": generators orthogonal")

  # Closed, with the structure constants, which are antisymmetric
  worst = 0.0
  var antisymmetric = 0.0
  for a in 0..<d:
    for b in 0..<d:
      var w = general(t[a])*general(t[b]) - general(t[b])*general(t[a])
      for c in 0..<d:
        w = w - f[a][b][c]*general(t[c])
        let
          s = f[a][b][c] + f[b][a][c]
          r = f[a][b][c] + f[a][c][b]
        antisymmetric = max(antisymmetric, max(s*s, r*r))
      worst = max(worst, squaredSize(w))
  expect(worst <= tol*float64(N*N), name & ": closed under commutators")
  expect(antisymmetric <= 1e-24, name & ": f totally antisymmetric")

  # Coordinates of the generators, and of combinations
  worst = 0.0
  for a in 0..<d:
    let x = coordinates(t[a])
    for b in 0..<d:
      let
        expected = if a == b and kappa[a] != 0.0: 1.0 else: 0.0
        e = toDouble(x.data[b]) - expected
      worst = max(worst, e*e)
  expect(worst <= tol, name & ": coordinates of generators")

  var v = randomVector(Vector[R, d], 3)
  for a in 0..<d:
    if kappa[a] == 0.0: v.data[a] = default(R)
  let
    x = fromCoordinates(TaggedMatrix[T, N, G], v)
    y = coordinates(x)
  var z = default(Matrix[T, N])
  for a in 0..<d: z = z + toDouble(v.data[a])*general(t[a])
  expect(near(x, z), name & ": fromCoordinates is the combination")
  worst = 0.0
  for a in 0..<d:
    let e = toDouble(y.data[a] - v.data[a])
    worst = max(worst, e*e)
  expect(worst <= tol*float64(d), name & ": coordinates of fromCoordinates")

  # The projection: onto the algebra, idempotent, orthogonal
  let
    g = randomGeneral(TaggedMatrix[T, N, G], 5)
    p = lieAlgebraProjection(g, TaggedMatrix[T, N, G])
    q = lieAlgebraProjection(p)
  expect(near(p, q), name & ": projection idempotent")
  expect(near(p, fromCoordinates(TaggedMatrix[T, N, G], coordinates(p))),
         name & ": projection in the span of the generators")
  worst = 0.0
  for a in 0..<d:
    let e = realProduct(t[a], general(g) - general(p))
    worst = max(worst, e*e)
  expect(worst <= tol*squaredSize(g), name & ": projection orthogonal")
  expect(near(lieAlgebraProjection(x), x),
         name & ": algebra projects to itself")

  # Tangents and cotangents
  let
    dg = randomGeneral(TaggedMatrix[T, N, G], 7)
    sigma = randomVector(Vector[R, d], 9)
    dx = coordinatesTangent(x, dg)
    c = coordinatesCotangent(x, sigma)
  var left = 0.0
  for a in 0..<d: left += toDouble(sigma.data[a])*toDouble(dx.data[a])
  expect(near(left, realProduct(c, dg), left, tol),
         name & ": coordinates cotangent")

  let
    dv = randomVector(Vector[R, d], 13)
    s = randomGeneral(TaggedMatrix[T, N, G], 15)
    w = fromCoordinatesTangent(TaggedMatrix[T, N, G], v, dv)
    cv = fromCoordinatesCotangent(TaggedMatrix[T, N, G], v, s)
  var right = 0.0
  for a in 0..<d: right += toDouble(cv.data[a])*toDouble(dv.data[a])
  expect(near(right, realProduct(s, w), right, tol),
         name & ": fromCoordinates cotangent")

  let
    pt = lieAlgebraProjectionTangent(g, dg, TaggedMatrix[T, N, G])
    pc = lieAlgebraProjectionCotangent(g, s, TaggedMatrix[T, N, G])
  expect(near(realProduct(s, pt), realProduct(pc, dg), realProduct(s, pt),
              tol), name & ": projection cotangent")
