#[
file: src/qremix/linalg/fieldlogarithms.nim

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

## The principal logarithm on whole fields of matrices and of vectors of
## matrices at every site: smooth procedures, with their tangents and
## cotangents as procedures of their own. A field of a group gives a field of
## its algebra; see logarithms.nim for the site algorithms.
##
## ```nim
## let
##   p = log(u)    # Field[Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4]]
##   dp = logTangent(u, du)          # fields of general matrices
##   g = logCotangent(u, sigma)
## ```

import qremix/backend/execution
import qremix/field/tensors
import qremix/field/groups
import qremix/field/expressions
import qremix/field/smooth
import qremix/linalg/logarithms
import qremix/linalg/sitewise

proc logTangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  dx: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of log at x along dx, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, dx, logTangent)

proc logTangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  dx: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, dx, logTangent, K)

proc logCotangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of log at x of sigma, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, sigma, logCotangent)

proc logCotangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, sigma, logCotangent, K)

proc log*[E; N: static[int]; G](
  x: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## log x at every site of a field of matrices of no group
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, log)
  tangent = logTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = logCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc log*[E; N: static[int]; G: LieGroup](
  x: Field[TaggedMatrix[E, N, G]]
): Field[TaggedMatrix[E, N, Algebra[G]]] {.untyped, smooth.} =
  ## log x at every site of a field of a group, in its algebra
  result = fieldLike(x, TaggedMatrix[E, N, Algebra[G]])
  eachSite(result, x, log)
  tangent = logTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = logCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc log*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## log x on every link
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, log, K)
  tangent = logTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = logCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc log*[E; N, K: static[int]; G: LieGroup](
  x: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[TaggedMatrix[E, N, Algebra[G]], K]] {.untyped, smooth.} =
  ## log x on every link of a field of a group, in its algebra
  result = fieldLike(x, Vector[TaggedMatrix[E, N, Algebra[G]], K])
  eachLink(result, x, log, K)
  tangent = logTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = logCotangent(x, sigma)
    within Accelerator: x.cotangent += g
