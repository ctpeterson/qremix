#[
file: src/qremix/linalg/fieldalgebras.nim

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

## The maps between groups, algebras and their coordinates on whole fields
## of matrices and of vectors of matrices, such as gauge fields, at every
## site: projections onto an algebra, coordinates in the orthonormal basis
## of algebrabases.nim and back, the adjoint action, other representations,
## and fields of Haar-distributed group elements and Gaussian algebra
## elements. Each map is a smooth procedure, with its tangent and cotangent
## as procedures of their own, and applies the site function of the same
## name of algebraprojections.nim, adjoint.nim, representations.nim or
## random.nim at every site.
##
## ```nim
## var
##   rng = l.newRNGField(Philox4x64, seed)
##   u = l.newField(Vector[SpecialUnitaryMatrix[D, 3], 4])
##   p = l.newField(Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4])
## haar(rng, u)                  # a random gauge field
## gaussianAlgebra(rng, p)       # momenta of hybrid Monte Carlo
## let
##   f = lieAlgebraProjection(g, SpecialUnitaryMatrix[D, 3]) # g of general
##   c = coordinates(p)          # Vector[Vector[Real[D], 8], 4] on each site
##   a = adjointAction(u)        # Vector[Matrix[Real[D], 8], 4]
##   v = representation(u, SpecialUnitaryMatrix[D, 8, Adjoint])
## ```
##
## The fields of coordinates and of the adjoint action are of real numbers,
## of the precision of the field they come from. `coordinates` and
## `adjointAction` are templates that compute the size of the algebra; a
## smooth procedure, whose derivatives come from what it calls, calls the
## smooth procedures behind them, with the size and the numbers given:
## `coordinatesOf(p, Dimension[8], Real[D])` and
## `adjointActionOf(u, Dimension[8], Real[D])` for su(3). A Haar or Gaussian
## field draws, site by site, from the stream of its global site
## (randomfields.nim), the links of a site in order, so it is the same on any
## number of ranks and in any layout.

import qremix/backend/execution
import qremix/field/tensors
import qremix/field/groups
import qremix/field/expressions
import qremix/field/smooth
import qremix/linalg/scalars
import qremix/linalg/algebrabases
import qremix/linalg/generators
import qremix/linalg/algebraprojections
import qremix/linalg/adjoint
import qremix/linalg/representations
import qremix/linalg/random
import qremix/linalg/sitewise

export Dimension, algebraDimension, realComponent

# Site maps as the field loops call them, whose results are general matrices

template projectedGeneral(m, target: untyped): untyped {.untyped.} =
  general(lieAlgebraProjection(m, target))

template coordinatesOfGeneral(x, dx: untyped): untyped {.untyped.} =
  coordinatesTangent(x, dx)

template fromCoordinatesAt(v, target: untyped): untyped {.untyped.} =
  fromCoordinates(target, v)

template fromCoordinatesGeneral(v, target: untyped): untyped {.untyped.} =
  general(fromCoordinates(target, v))

template fromCoordinatesCotangentOf(v, sigma, target: untyped): untyped {.
  untyped
.} =
  fromCoordinatesCotangent(target, v, sigma)

# Projections onto an algebra

proc projectionTangentOf[E; N: static[int]; G, H; U; I](
  m: Field[Matrix[E, N, G]];
  dm: Field[Matrix[E, N, H]];
  target: typedesc[Matrix[U, N, I]]
): Field[Matrix[E, N]] {.untyped.} =
  result = fieldLike(m, Matrix[E, N])
  eachSiteWith(result, dm, projectedGeneral, Matrix[U, N, I])

proc projectionTangentOf[E; N, K: static[int]; G, H; U; I](
  m: Field[Vector[Matrix[E, N, G], K]];
  dm: Field[Vector[Matrix[E, N, H], K]];
  target: typedesc[Matrix[U, N, I]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLinkWith(result, dm, projectedGeneral, Matrix[U, N, I], K)

proc lieAlgebraProjectionTangent*[E; N: static[int]; G, H; U; I](
  m: Field[Matrix[E, N, G]];
  dm: Field[Matrix[E, N, H]];
  target: typedesc[Matrix[U, N, I]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of the projection of m onto the algebra of target's group
  ## along dm, at every site; it is the projection of dm, as the map is
  ## linear
  projectionTangentOf(m, dm, target)

proc lieAlgebraProjectionTangent*[E; N, K: static[int]; G, H; U; I](
  m: Field[Vector[Matrix[E, N, G], K]];
  dm: Field[Vector[Matrix[E, N, H], K]];
  target: typedesc[Matrix[U, N, I]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  projectionTangentOf(m, dm, target)

proc lieAlgebraProjectionCotangent*[E; N: static[int]; G, H; U; I](
  m: Field[Matrix[E, N, G]];
  sigma: Field[Matrix[E, N, H]];
  target: typedesc[Matrix[U, N, I]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of the projection of m onto the algebra of target's group
  ## of sigma, at every site; the projection is self-adjoint, so this is
  ## the same as the tangent
  projectionTangentOf(m, sigma, target)

proc lieAlgebraProjectionCotangent*[E; N, K: static[int]; G, H; U; I](
  m: Field[Vector[Matrix[E, N, G], K]];
  sigma: Field[Vector[Matrix[E, N, H], K]];
  target: typedesc[Matrix[U, N, I]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  projectionTangentOf(m, sigma, target)

proc lieAlgebraProjection*[E; N: static[int]; H; U; G: LieGroup](
  m: Field[Matrix[E, N, H]];
  target: typedesc[Matrix[U, N, G]]
): Field[Matrix[E, N, Algebra[G]]] {.untyped, smooth.} =
  ## The element of the algebra of target's group nearest to m, at every
  ## site, such as a force from a field of general matrices
  result = fieldLike(m, Matrix[E, N, Algebra[G]])
  eachSiteWith(result, m, lieAlgebraProjection, Matrix[U, N, G])
  tangent = projectionTangentOf(m, m.tangent, target)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = projectionTangentOf(m, sigma, Matrix[U, N, G])
    within Accelerator: m.cotangent += g

proc lieAlgebraProjection*[E; N: static[int]; H; U; G](
  m: Field[Matrix[E, N, H]];
  target: typedesc[Matrix[U, N, Algebra[G]]]
): Field[Matrix[E, N, Algebra[G]]] {.untyped, smooth.} =
  result = fieldLike(m, Matrix[E, N, Algebra[G]])
  eachSiteWith(result, m, lieAlgebraProjection, Matrix[U, N, Algebra[G]])
  tangent = projectionTangentOf(m, m.tangent, target)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = projectionTangentOf(m, sigma, Matrix[U, N, Algebra[G]])
    within Accelerator: m.cotangent += g

proc lieAlgebraProjection*[E; N, K: static[int]; H; U; G: LieGroup](
  m: Field[Vector[Matrix[E, N, H], K]];
  target: typedesc[Matrix[U, N, G]]
): Field[Vector[Matrix[E, N, Algebra[G]], K]] {.untyped, smooth.} =
  ## The element of the algebra of target's group nearest to m on every link
  result = fieldLike(m, Vector[Matrix[E, N, Algebra[G]], K])
  eachLinkWith(result, m, lieAlgebraProjection, Matrix[U, N, G], K)
  tangent = projectionTangentOf(m, m.tangent, target)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = projectionTangentOf(m, sigma, Matrix[U, N, G])
    within Accelerator: m.cotangent += g

proc lieAlgebraProjection*[E; N, K: static[int]; H; U; G](
  m: Field[Vector[Matrix[E, N, H], K]];
  target: typedesc[Matrix[U, N, Algebra[G]]]
): Field[Vector[Matrix[E, N, Algebra[G]], K]] {.untyped, smooth.} =
  result = fieldLike(m, Vector[Matrix[E, N, Algebra[G]], K])
  eachLinkWith(result, m, lieAlgebraProjection, Matrix[U, N, Algebra[G]], K)
  tangent = projectionTangentOf(m, m.tangent, target)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = projectionTangentOf(m, sigma, Matrix[U, N, Algebra[G]])
    within Accelerator: m.cotangent += g

proc lieAlgebraProjection*[E; N: static[int]; G: LieGroup](
  u: Field[Matrix[E, N, G]]
): Field[Matrix[E, N, Algebra[G]]] {.untyped, smooth.} =
  ## The element of the algebra of u's group nearest to u, at every site
  result = fieldLike(u, Matrix[E, N, Algebra[G]])
  eachSiteWith(result, u, lieAlgebraProjection, Matrix[E, N, G])
  tangent = projectionTangentOf(u, u.tangent, Matrix[E, N, G])
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = projectionTangentOf(u, sigma, Matrix[E, N, G])
    within Accelerator: u.cotangent += g

proc lieAlgebraProjection*[E; N, K: static[int]; G: LieGroup](
  u: Field[Vector[Matrix[E, N, G], K]]
): Field[Vector[Matrix[E, N, Algebra[G]], K]] {.untyped, smooth.} =
  ## The element of the algebra of u's group nearest to u on every link
  result = fieldLike(u, Vector[Matrix[E, N, Algebra[G]], K])
  eachLinkWith(result, u, lieAlgebraProjection, Matrix[E, N, G], K)
  tangent = projectionTangentOf(u, u.tangent, Matrix[E, N, G])
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = projectionTangentOf(u, sigma, Matrix[E, N, G])
    within Accelerator: u.cotangent += g

# Coordinates and back

proc coordinatesTangentOf*[E; N: static[int]; G, H; K: static[int]; R](
  x: Field[Matrix[E, N, Algebra[G]]];
  dx: Field[Matrix[E, N, H]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Field[Vector[R, K]] {.untyped.} =
  ## coordinatesTangent with the size and the numbers of its result given
  result = fieldLike(x, Vector[R, K])
  eachSite(result, x, dx, coordinatesOfGeneral)

proc coordinatesTangentOf*[E; N, L: static[int]; G, H; K: static[int]; R](
  x: Field[Vector[Matrix[E, N, Algebra[G]], L]];
  dx: Field[Vector[Matrix[E, N, H], L]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Field[Vector[Vector[R, K], L]] {.untyped.} =
  result = fieldLike(x, Vector[Vector[R, K], L])
  eachLink(result, x, dx, coordinatesOfGeneral, L)

proc coordinatesCotangent*[E; N: static[int]; G; R; K: static[int]](
  x: Field[Matrix[E, N, Algebra[G]]];
  sigma: Field[Vector[R, K]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of the coordinates of x of sigma, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, sigma, coordinatesCotangent)

proc coordinatesCotangent*[E; N, L: static[int]; G; R; K: static[int]](
  x: Field[Vector[Matrix[E, N, Algebra[G]], L]];
  sigma: Field[Vector[Vector[R, K], L]]
): Field[Vector[Matrix[E, N], L]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], L])
  eachLink(result, x, sigma, coordinatesCotangent, L)

proc coordinatesOf*[E; N: static[int]; G; K: static[int]; R](
  x: Field[Matrix[E, N, Algebra[G]]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Field[Vector[R, K]] {.untyped, smooth.} =
  ## coordinates with the size and the numbers of its result given
  result = fieldLike(x, Vector[R, K])
  eachSite(result, x, coordinates)
  tangent = coordinatesTangentOf(x, x.tangent, size, real)
  cotangent = proc (sigma: Field[Vector[R, K]]) =
    let g = coordinatesCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc coordinatesOf*[E; N, L: static[int]; G; K: static[int]; R](
  x: Field[Vector[Matrix[E, N, Algebra[G]], L]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Field[Vector[Vector[R, K], L]] {.untyped, smooth.} =
  result = fieldLike(x, Vector[Vector[R, K], L])
  eachLink(result, x, coordinates, L)
  tangent = coordinatesTangentOf(x, x.tangent, size, real)
  cotangent = proc (sigma: Field[Vector[Vector[R, K], L]]) =
    let g = coordinatesCotangent(x, sigma)
    within Accelerator: x.cotangent += g

template coordinates*[E; N: static[int]; G](
  x: Field[Matrix[E, N, Algebra[G]]]
): untyped {.untyped.} =
  ## The coordinates of x in the orthonormal basis of its algebra, at every
  ## site: a field of real vectors
  block:
    const dimension = algebraDimension(Matrix[E, N, Algebra[G]])
    coordinatesOf(x, Dimension[dimension], typeof(realComponent(default(E))))

template coordinates*[E; N, L: static[int]; G](
  x: Field[Vector[Matrix[E, N, Algebra[G]], L]]
): untyped {.untyped.} =
  ## The coordinates of x on every link
  block:
    const dimension = algebraDimension(Matrix[E, N, Algebra[G]])
    coordinatesOf(x, Dimension[dimension], typeof(realComponent(default(E))))

template coordinatesTangent*[E; N: static[int]; G, H](
  x: Field[Matrix[E, N, Algebra[G]]];
  dx: Field[Matrix[E, N, H]]
): untyped {.untyped.} =
  ## The tangent of the coordinates of x along dx, at every site
  block:
    const dimension = algebraDimension(Matrix[E, N, Algebra[G]])
    coordinatesTangentOf(x, dx, Dimension[dimension],
                         typeof(realComponent(default(E))))

template coordinatesTangent*[E; N, L: static[int]; G, H](
  x: Field[Vector[Matrix[E, N, Algebra[G]], L]];
  dx: Field[Vector[Matrix[E, N, H], L]]
): untyped {.untyped.} =
  block:
    const dimension = algebraDimension(Matrix[E, N, Algebra[G]])
    coordinatesTangentOf(x, dx, Dimension[dimension],
                         typeof(realComponent(default(E))))

proc fromCoordinatesTangentOf[U; N: static[int]; G; R; K: static[int]](
  target: typedesc[Matrix[U, N, G]];
  v: Field[Vector[R, K]];
  dv: Field[Vector[R, K]]
): Field[Matrix[U, N]] {.untyped.} =
  result = fieldLike(v, Matrix[U, N])
  eachSiteWith(result, dv, fromCoordinatesGeneral, Matrix[U, N, G])

proc fromCoordinatesTangentOf[U; N: static[int]; G; R; K, L: static[int]](
  target: typedesc[Matrix[U, N, G]];
  v: Field[Vector[Vector[R, K], L]];
  dv: Field[Vector[Vector[R, K], L]]
): Field[Vector[Matrix[U, N], L]] {.untyped.} =
  result = fieldLike(v, Vector[Matrix[U, N], L])
  eachLinkWith(result, dv, fromCoordinatesGeneral, Matrix[U, N, G], L)

proc fromCoordinatesTangent*[U; N: static[int]; G; R; K: static[int]](
  target: typedesc[Matrix[U, N, G]];
  v: Field[Vector[R, K]];
  dv: Field[Vector[R, K]]
): Field[Matrix[U, N]] {.untyped.} =
  ## The tangent of fromCoordinates along dv, at every site; the map is
  ## linear
  fromCoordinatesTangentOf(target, v, dv)

proc fromCoordinatesTangent*[U; N: static[int]; G; R; K, L: static[int]](
  target: typedesc[Matrix[U, N, G]];
  v: Field[Vector[Vector[R, K], L]];
  dv: Field[Vector[Vector[R, K], L]]
): Field[Vector[Matrix[U, N], L]] {.untyped.} =
  fromCoordinatesTangentOf(target, v, dv)

proc fromCoordinatesCotangent*[U; N: static[int]; G; R; K: static[int]; H](
  target: typedesc[Matrix[U, N, G]];
  v: Field[Vector[R, K]];
  sigma: Field[Matrix[U, N, H]]
): Field[Vector[R, K]] {.untyped.} =
  ## The cotangent of fromCoordinates of sigma, at every site
  result = fieldLike(v, Vector[R, K])
  eachSiteWith(result, v, sigma, fromCoordinatesCotangentOf, Matrix[U, N, G])

proc fromCoordinatesCotangent*[U; N: static[int]; G; R; K, L: static[int]; H](
  target: typedesc[Matrix[U, N, G]];
  v: Field[Vector[Vector[R, K], L]];
  sigma: Field[Vector[Matrix[U, N, H], L]]
): Field[Vector[Vector[R, K], L]] {.untyped.} =
  result = fieldLike(v, Vector[Vector[R, K], L])
  eachLinkWith(result, v, sigma, fromCoordinatesCotangentOf, Matrix[U, N, G], L)

proc fromCoordinates*[U; N: static[int]; G: LieGroup; R; K: static[int]](
  target: typedesc[Matrix[U, N, G]];
  v: Field[Vector[R, K]]
): Field[Matrix[U, N, Algebra[G]]] {.untyped, smooth.} =
  ## The element of the algebra of target's group with coordinates v, at
  ## every site
  result = fieldLike(v, Matrix[U, N, Algebra[G]])
  eachSiteWith(result, v, fromCoordinatesAt, Matrix[U, N, G])
  tangent = fromCoordinatesTangentOf(target, v, v.tangent)
  cotangent = proc (sigma: Field[Matrix[U, N]]) =
    let g = fromCoordinatesCotangent(Matrix[U, N, G], v, sigma)
    within Accelerator: v.cotangent += g

proc fromCoordinates*[U; N: static[int]; G; R; K: static[int]](
  target: typedesc[Matrix[U, N, Algebra[G]]];
  v: Field[Vector[R, K]]
): Field[Matrix[U, N, Algebra[G]]] {.untyped, smooth.} =
  result = fieldLike(v, Matrix[U, N, Algebra[G]])
  eachSiteWith(result, v, fromCoordinatesAt, Matrix[U, N, Algebra[G]])
  tangent = fromCoordinatesTangentOf(target, v, v.tangent)
  cotangent = proc (sigma: Field[Matrix[U, N]]) =
    let g = fromCoordinatesCotangent(Matrix[U, N, Algebra[G]], v, sigma)
    within Accelerator: v.cotangent += g

proc fromCoordinates*[U; N: static[int]; G: LieGroup; R; K, L: static[int]](
  target: typedesc[Matrix[U, N, G]];
  v: Field[Vector[Vector[R, K], L]]
): Field[Vector[Matrix[U, N, Algebra[G]], L]] {.untyped, smooth.} =
  ## The elements of the algebra with coordinates v on every link
  result = fieldLike(v, Vector[Matrix[U, N, Algebra[G]], L])
  eachLinkWith(result, v, fromCoordinatesAt, Matrix[U, N, G], L)
  tangent = fromCoordinatesTangentOf(target, v, v.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[U, N], L]]) =
    let g = fromCoordinatesCotangent(Matrix[U, N, G], v, sigma)
    within Accelerator: v.cotangent += g

proc fromCoordinates*[U; N: static[int]; G; R; K, L: static[int]](
  target: typedesc[Matrix[U, N, Algebra[G]]];
  v: Field[Vector[Vector[R, K], L]]
): Field[Vector[Matrix[U, N, Algebra[G]], L]] {.untyped, smooth.} =
  result = fieldLike(v, Vector[Matrix[U, N, Algebra[G]], L])
  eachLinkWith(result, v, fromCoordinatesAt, Matrix[U, N, Algebra[G]], L)
  tangent = fromCoordinatesTangentOf(target, v, v.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[U, N], L]]) =
    let g = fromCoordinatesCotangent(Matrix[U, N, Algebra[G]], v, sigma)
    within Accelerator: v.cotangent += g

# The adjoint action

proc adjointActionTangentOf*[E; N: static[int]; G, H; K: static[int]; R](
  u: Field[Matrix[E, N, G]];
  du: Field[Matrix[E, N, H]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Field[Matrix[R, K]] {.untyped.} =
  ## adjointActionTangent with the size and the numbers of its result given
  result = fieldLike(u, Matrix[R, K])
  eachSite(result, u, du, adjointActionTangent)

proc adjointActionTangentOf*[E; N, L: static[int]; G, H; K: static[int]; R](
  u: Field[Vector[Matrix[E, N, G], L]];
  du: Field[Vector[Matrix[E, N, H], L]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Field[Vector[Matrix[R, K], L]] {.untyped.} =
  result = fieldLike(u, Vector[Matrix[R, K], L])
  eachLink(result, u, du, adjointActionTangent, L)

proc adjointActionCotangent*[E; N: static[int]; G; R; K: static[int]; H](
  u: Field[Matrix[E, N, G]];
  sigma: Field[Matrix[R, K, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of the adjoint action of u of sigma, at every site
  result = fieldLike(u, Matrix[E, N])
  eachSite(result, u, sigma, adjointActionCotangent)

proc adjointActionCotangent*[E; N, L: static[int]; G; R; K: static[int]; H](
  u: Field[Vector[Matrix[E, N, G], L]];
  sigma: Field[Vector[Matrix[R, K, H], L]]
): Field[Vector[Matrix[E, N], L]] {.untyped.} =
  result = fieldLike(u, Vector[Matrix[E, N], L])
  eachLink(result, u, sigma, adjointActionCotangent, L)

proc adjointActionOf*[E; N: static[int]; G; K: static[int]; R](
  u: Field[Matrix[E, N, G]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Field[Matrix[R, K]] {.untyped, smooth.} =
  ## adjointAction with the size and the numbers of its result given
  result = fieldLike(u, Matrix[R, K])
  eachSite(result, u, adjointAction)
  tangent = adjointActionTangentOf(u, u.tangent, size, real)
  cotangent = proc (sigma: Field[Matrix[R, K]]) =
    let g = adjointActionCotangent(u, sigma)
    within Accelerator: u.cotangent += g

proc adjointActionOf*[E; N, L: static[int]; G; K: static[int]; R](
  u: Field[Vector[Matrix[E, N, G], L]];
  size: typedesc[Dimension[K]];
  real: typedesc[R]
): Field[Vector[Matrix[R, K], L]] {.untyped, smooth.} =
  result = fieldLike(u, Vector[Matrix[R, K], L])
  eachLink(result, u, adjointAction, L)
  tangent = adjointActionTangentOf(u, u.tangent, size, real)
  cotangent = proc (sigma: Field[Vector[Matrix[R, K], L]]) =
    let g = adjointActionCotangent(u, sigma)
    within Accelerator: u.cotangent += g

template adjointAction*[E; N: static[int]; G](
  u: Field[Matrix[E, N, G]]
): untyped {.untyped.} =
  ## The real matrix of the adjoint action of u, or of ad u for u of an
  ## algebra, on the coordinates of the algebra, at every site
  block:
    const dimension = algebraDimension(Matrix[E, N, G])
    adjointActionOf(u, Dimension[dimension], typeof(realComponent(default(E))))

template adjointAction*[E; N, L: static[int]; G](
  u: Field[Vector[Matrix[E, N, G], L]]
): untyped {.untyped.} =
  ## The adjoint action of u on every link
  block:
    const dimension = algebraDimension(Matrix[E, N, G])
    adjointActionOf(u, Dimension[dimension], typeof(realComponent(default(E))))

template adjointActionTangent*[E; N: static[int]; G, H](
  u: Field[Matrix[E, N, G]];
  du: Field[Matrix[E, N, H]]
): untyped {.untyped.} =
  ## The tangent of the adjoint action of u along du, at every site
  block:
    const dimension = algebraDimension(Matrix[E, N, G])
    adjointActionTangentOf(u, du, Dimension[dimension],
                           typeof(realComponent(default(E))))

template adjointActionTangent*[E; N, L: static[int]; G, H](
  u: Field[Vector[Matrix[E, N, G], L]];
  du: Field[Vector[Matrix[E, N, H], L]]
): untyped {.untyped.} =
  block:
    const dimension = algebraDimension(Matrix[E, N, G])
    adjointActionTangentOf(u, du, Dimension[dimension],
                           typeof(realComponent(default(E))))

# Other representations

proc representationTangent*[E; N: static[int]; G, H; U; K: static[int]; I](
  u: Field[Matrix[E, N, G]];
  du: Field[Matrix[E, N, H]];
  target: typedesc[Matrix[U, K, I]]
): Field[Matrix[E, K]] {.untyped.} =
  ## The tangent of the representation of u along du, at every site
  result = fieldLike(u, Matrix[E, K])
  eachSiteWith(result, u, du, representationTangent, Matrix[U, K, I])

proc representationTangent*[E; N, L: static[int]; G, H; U; K: static[int]; I](
  u: Field[Vector[Matrix[E, N, G], L]];
  du: Field[Vector[Matrix[E, N, H], L]];
  target: typedesc[Matrix[U, K, I]]
): Field[Vector[Matrix[E, K], L]] {.untyped.} =
  result = fieldLike(u, Vector[Matrix[E, K], L])
  eachLinkWith(result, u, du, representationTangent, Matrix[U, K, I], L)

proc representationCotangent*[E; N, K: static[int]; G, H; U; I](
  u: Field[Matrix[E, N, G]];
  sigma: Field[Matrix[E, K, H]];
  target: typedesc[Matrix[U, K, I]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of the representation of u of sigma, at every site
  result = fieldLike(u, Matrix[E, N])
  eachSiteWith(result, u, sigma, representationCotangent, Matrix[U, K, I])

proc representationCotangent*[E; N, K, L: static[int]; G, H; U; I](
  u: Field[Vector[Matrix[E, N, G], L]];
  sigma: Field[Vector[Matrix[E, K, H], L]];
  target: typedesc[Matrix[U, K, I]]
): Field[Vector[Matrix[E, N], L]] {.untyped.} =
  result = fieldLike(u, Vector[Matrix[E, N], L])
  eachLinkWith(result, u, sigma, representationCotangent, Matrix[U, K, I], L)

proc representation*[E; N: static[int]; G: LieGroup; U; K: static[int];
                       H: LieGroup](
  u: Field[Matrix[E, N, G]];
  target: typedesc[Matrix[U, K, H]]
): Field[Matrix[E, K, H]] {.untyped, smooth.} =
  ## u in the representation of target, at every site
  result = fieldLike(u, Matrix[E, K, H])
  eachSiteWith(result, u, representation, Matrix[U, K, H])
  tangent = representationTangent(u, u.tangent, target)
  cotangent = proc (sigma: Field[Matrix[E, K]]) =
    let g = representationCotangent(u, sigma, Matrix[U, K, H])
    within Accelerator: u.cotangent += g

proc representation*[E; N, L: static[int]; G: LieGroup; U; K: static[int];
                       H: LieGroup](
  u: Field[Vector[Matrix[E, N, G], L]];
  target: typedesc[Matrix[U, K, H]]
): Field[Vector[Matrix[E, K, H], L]] {.untyped, smooth.} =
  ## u in the representation of target on every link
  result = fieldLike(u, Vector[Matrix[E, K, H], L])
  eachLinkWith(result, u, representation, Matrix[U, K, H], L)
  tangent = representationTangent(u, u.tangent, target)
  cotangent = proc (sigma: Field[Vector[Matrix[E, K], L]]) =
    let g = representationCotangent(u, sigma, Matrix[U, K, H])
    within Accelerator: u.cotangent += g

proc representation*[E; N: static[int]; G; U; K: static[int]; H](
  x: Field[Matrix[E, N, Algebra[G]]];
  target: typedesc[Matrix[U, K, Algebra[H]]]
): Field[Matrix[E, K, Algebra[H]]] {.untyped, smooth.} =
  ## x of an algebra in the representation of target, at every site
  result = fieldLike(x, Matrix[E, K, Algebra[H]])
  eachSiteWith(result, x, representation, Matrix[U, K, Algebra[H]])
  tangent = representationTangent(x, x.tangent, target)
  cotangent = proc (sigma: Field[Matrix[E, K]]) =
    let g = representationCotangent(x, sigma, Matrix[U, K, Algebra[H]])
    within Accelerator: x.cotangent += g

proc representation*[E; N, L: static[int]; G; U; K: static[int]; H](
  x: Field[Vector[Matrix[E, N, Algebra[G]], L]];
  target: typedesc[Matrix[U, K, Algebra[H]]]
): Field[Vector[Matrix[E, K, Algebra[H]], L]] {.untyped, smooth.} =
  result = fieldLike(x, Vector[Matrix[E, K, Algebra[H]], L])
  eachLinkWith(result, x, representation, Matrix[U, K, Algebra[H]], L)
  tangent = representationTangent(x, x.tangent, target)
  cotangent = proc (sigma: Field[Vector[Matrix[E, K], L]]) =
    let g = representationCotangent(x, sigma, Matrix[U, K, Algebra[H]])
    within Accelerator: x.cotangent += g

# Random fields

proc fillRandom[R, T, M; links: static[int]; algebra: static[bool]](
  rng: var Field[R];
  dst: var Field[T]
) {.untyped.} =
  ## Draws dst from the stream of every site, as randomfields.nim does, one
  ## site value of type M or, with links > 0, that many in order
  let grid = dst.lattice
  require(
    grid.geometry.identity == rng.lattice.geometry.identity,
    "random fields require the same lattice"
  )
  require(dst.parity == rng.parity, "random fields require equal parity")
  within Accelerator:
    var
      streams = rng.view(Write)
      values = dst.view(WriteDiscard)
    parallel for n in grid.sites(Dense):
      var
        state = streams[n]
        value = default(T)
      when links == 0:
        when algebra: value = gaussianAlgebra(state, M)
        else: value = haar(state, M)
      else:
        for k in 0..<links:
          when algebra: value[k] = gaussianAlgebra(state, M)
          else: value[k] = haar(state, M)
      values[n] = value
      streams[n] = state

proc haar*[R, E; N: static[int]; G: LieGroup](
  rng: var Field[R];
  dst: var Field[Matrix[E, N, G]]
) {.untyped.} =
  ## Fills dst with Haar-distributed elements of its group, independent at
  ## every site. Collective.
  fillRandom[R, Matrix[E, N, G], Matrix[E, N, G], 0, false](rng, dst)

proc haar*[R, E; N, K: static[int]; G: LieGroup](
  rng: var Field[R];
  dst: var Field[Vector[Matrix[E, N, G], K]]
) {.untyped.} =
  ## Fills every link of dst with Haar-distributed elements of its group
  fillRandom[R, Vector[Matrix[E, N, G], K], Matrix[E, N, G], K, false](
    rng, dst
  )

proc gaussianAlgebra*[R, E; N: static[int]; G](
  rng: var Field[R];
  dst: var Field[Matrix[E, N, Algebra[G]]]
) {.untyped.} =
  ## Fills dst with elements of its algebra whose coordinates are
  ## independent standard normal numbers, density ∝ exp(-|x|²/2) with
  ## |x|² = -2 tr x², at every site. Collective.
  fillRandom[R, Matrix[E, N, Algebra[G]], Matrix[E, N, Algebra[G]], 0, true](
    rng, dst
  )

proc gaussianAlgebra*[R, E; N, K: static[int]; G](
  rng: var Field[R];
  dst: var Field[Vector[Matrix[E, N, Algebra[G]], K]]
) {.untyped.} =
  ## Fills every link of dst with Gaussian elements of its algebra, such as
  ## the momenta of hybrid Monte Carlo
  fillRandom[
    R,
    Vector[Matrix[E, N, Algebra[G]], K],
    Matrix[E, N, Algebra[G]],
    K,
    true
  ](rng, dst)
