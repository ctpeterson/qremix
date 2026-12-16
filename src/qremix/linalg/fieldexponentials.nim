#[
file: src/qremix/linalg/fieldexponentials.nim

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

## The exponential on whole fields of matrices and of vectors of matrices,
## such as gauge fields, at every site: smooth procedures, with their tangents
## and cotangents as procedures of their own. A field of an algebra gives a
## field of its group:
##
## ```nim
## var p = lattice.newField(Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4])
## let
##   u = exp(p)                 # Field[Vector[SpecialUnitaryMatrix[D, 3], 4]]
##   du = expTangent(p, dp)     # fields of general matrices
##   g = expCotangent(p, sigma)
## ```
##
## Through a functor, as smooth procedures, tangents and cotangents are fields
## of general matrices. dexp and its inverse are procedures, which are linear
## in their second field. See exponentials.nim and expderivatives.nim for the
## site algorithms.

import qremix/backend/execution
import qremix/field/tensors
import qremix/field/groups
import qremix/field/expressions
import qremix/field/smooth
import qremix/linalg/exponentials
import qremix/linalg/expderivatives
import qremix/linalg/sitewise

proc expTangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  dx: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of exp at x along dx, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, dx, expTangent)

proc expTangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  dx: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, dx, expTangent, K)

proc expCotangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of exp at x of sigma, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, sigma, expCotangent)

proc expCotangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, sigma, expCotangent, K)

proc dexp*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  y: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## dexp_x(y) = expTangent(x, y) e^(-x), at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, y, dexp)

proc dexp*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, y, dexp, K)

proc dexpInverse*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  z: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## y with dexp_x(y) = z, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, z, dexpInverse)

proc dexpInverse*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  z: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, z, dexpInverse, K)

proc exp*[E; N: static[int]; G](
  x: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## e^x at every site, a general matrix
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, exp)
  tangent = expTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = expCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc exp*[E; N: static[int]; G](
  x: Field[TaggedMatrix[E, N, Algebra[G]]]
): Field[TaggedMatrix[E, N, G]] {.untyped, smooth.} =
  ## e^x at every site of a field of an algebra, in its group
  result = fieldLike(x, TaggedMatrix[E, N, G])
  eachSite(result, x, exp)
  tangent = expTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = expCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc exp*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## e^x on every link
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, exp, K)
  tangent = expTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = expCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc exp*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, Algebra[G]], K]]
): Field[Vector[TaggedMatrix[E, N, G], K]] {.untyped, smooth.} =
  ## e^x on every link of a field of an algebra, in its group
  result = fieldLike(x, Vector[TaggedMatrix[E, N, G], K])
  eachLink(result, x, exp, K)
  tangent = expTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = expCotangent(x, sigma)
    within Accelerator: x.cotangent += g
