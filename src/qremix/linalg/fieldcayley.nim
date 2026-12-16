#[
file: src/qremix/linalg/fieldcayley.nim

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

## The Cayley map and its inverse on whole fields of matrices and of vectors
## of matrices at every site: smooth procedures, with their tangents and
## cotangents as procedures of their own, and dcay and its inverse. A field
## of the algebra of a quadratic group gives a field of the group, as at a
## site; see cayley.nim for the site algorithms.
##
## ```nim
## let
##   u = cayley(p)               # Field[Vector[UnitaryMatrix[D, 3], 4]]
##   q = cayleyInverse(u)        # Field[Vector[UnitaryAlgebraMatrix[D, 3], 4]]
##   du = cayleyTangent(p, dp)   # fields of general matrices
## ```

import qremix/backend/execution
import qremix/field/tensors
import qremix/field/groups
import qremix/field/expressions
import qremix/field/smooth
import qremix/linalg/cayley
import qremix/linalg/sitewise

proc cayleyTangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  y: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of cay at x along y, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, y, cayleyTangent)

proc cayleyTangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, y, cayleyTangent, K)

proc cayleyCotangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  y: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of cay at x of y, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, y, cayleyCotangent)

proc cayleyCotangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, y, cayleyCotangent, K)

proc cayleyInverseTangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  y: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of cay⁻¹ at x along y, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, y, cayleyInverseTangent)

proc cayleyInverseTangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, y, cayleyInverseTangent, K)

proc cayleyInverseCotangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  y: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of cay⁻¹ at x of y, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, y, cayleyInverseCotangent)

proc cayleyInverseCotangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, y, cayleyInverseCotangent, K)

proc dcay*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  y: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## dcay_x(y), at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, y, dcay)

proc dcay*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, y, dcay, K)

proc dcayInverse*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  y: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## dcay_x⁻¹(y), at every site
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, y, dcayInverse)

proc dcayInverse*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, y, dcayInverse, K)

proc cayley*[E; N: static[int]; G](
  x: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## cay(x) at every site of a field of matrices of no algebra of a quadratic
  ## group
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, cayley)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, cayley, K)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, Algebra[Unitary[Fundamental]]]]
): Field[TaggedMatrix[E, N, Unitary[Fundamental]]] {.untyped, smooth.} =
  ## cay(x) at every site, in U(n)
  result = fieldLike(x, TaggedMatrix[E, N, Unitary[Fundamental]])
  eachSite(result, x, cayley)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N, K: static[int]](
  x: Field[Vector[TaggedMatrix[E, N, Algebra[Unitary[Fundamental]]], K]]
): Field[Vector[TaggedMatrix[E, N, Unitary[Fundamental]], K]] {.
  untyped, smooth
.} =
  result = fieldLike(x, Vector[TaggedMatrix[E, N, Unitary[Fundamental]], K])
  eachLink(result, x, cayley, K)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, Algebra[SpecialUnitary[Fundamental]]]]
): Field[TaggedMatrix[E, N, Unitary[Fundamental]]] {.untyped, smooth.} =
  ## cay(x) at every site, in U(n)
  result = fieldLike(x, TaggedMatrix[E, N, Unitary[Fundamental]])
  eachSite(result, x, cayley)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N, K: static[int]](
  x: Field[Vector[TaggedMatrix[E, N, Algebra[SpecialUnitary[Fundamental]]], K]]
): Field[Vector[TaggedMatrix[E, N, Unitary[Fundamental]], K]] {.
  untyped, smooth
.} =
  result = fieldLike(x, Vector[TaggedMatrix[E, N, Unitary[Fundamental]], K])
  eachLink(result, x, cayley, K)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, Algebra[SpecialOrthogonal[Fundamental]]]]
): Field[TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]]] {.
  untyped, smooth
.} =
  ## cay(x) at every site, in SO(n)
  result = fieldLike(x, TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]])
  eachSite(result, x, cayley)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N, K: static[int]](
  x: Field[Vector[
    TaggedMatrix[E, N, Algebra[SpecialOrthogonal[Fundamental]]], K
  ]]
): Field[Vector[TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]], K]] {.
  untyped, smooth
.} =
  result = fieldLike(
    x, Vector[TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]], K]
  )
  eachLink(result, x, cayley, K)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, Algebra[Orthogonal[Fundamental]]]]
): Field[TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]]] {.
  untyped, smooth
.} =
  ## cay(x) at every site, in SO(n)
  result = fieldLike(x, TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]])
  eachSite(result, x, cayley)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N, K: static[int]](
  x: Field[Vector[TaggedMatrix[E, N, Algebra[Orthogonal[Fundamental]]], K]]
): Field[Vector[TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]], K]] {.
  untyped, smooth
.} =
  result = fieldLike(
    x, Vector[TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]], K]
  )
  eachLink(result, x, cayley, K)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, Algebra[Symplectic[Fundamental]]]]
): Field[TaggedMatrix[E, N, Symplectic[Fundamental]]] {.untyped, smooth.} =
  ## cay(x) at every site, in Sp(2n)
  result = fieldLike(x, TaggedMatrix[E, N, Symplectic[Fundamental]])
  eachSite(result, x, cayley)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N, K: static[int]](
  x: Field[Vector[TaggedMatrix[E, N, Algebra[Symplectic[Fundamental]]], K]]
): Field[Vector[TaggedMatrix[E, N, Symplectic[Fundamental]], K]] {.
  untyped, smooth
.} =
  result = fieldLike(x, Vector[TaggedMatrix[E, N, Symplectic[Fundamental]], K])
  eachLink(result, x, cayley, K)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, Algebra[SpecialSymplectic[Fundamental]]]]
): Field[TaggedMatrix[E, N, SpecialSymplectic[Fundamental]]] {.
  untyped, smooth
.} =
  ## cay(x) at every site, in Sp(2n)
  result = fieldLike(x, TaggedMatrix[E, N, SpecialSymplectic[Fundamental]])
  eachSite(result, x, cayley)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayley*[E; N, K: static[int]](
  x: Field[Vector[
    TaggedMatrix[E, N, Algebra[SpecialSymplectic[Fundamental]]], K
  ]]
): Field[Vector[TaggedMatrix[E, N, SpecialSymplectic[Fundamental]], K]] {.
  untyped, smooth
.} =
  result = fieldLike(
    x, Vector[TaggedMatrix[E, N, SpecialSymplectic[Fundamental]], K]
  )
  eachLink(result, x, cayley, K)
  tangent = cayleyTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayleyInverse*[E; N: static[int]; G](
  x: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## cay⁻¹(u) at every site of a field of matrices of no quadratic group in its
  ## fundamental representation
  result = fieldLike(x, Matrix[E, N])
  eachSite(result, x, cayleyInverse)
  tangent = cayleyInverseTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyInverseCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayleyInverse*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, cayleyInverse, K)
  tangent = cayleyInverseTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyInverseCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayleyInverse*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, Unitary[Fundamental]]]
): Field[TaggedMatrix[E, N, Algebra[Unitary[Fundamental]]]] {.
  untyped, smooth
.} =
  ## cay⁻¹(u) at every site, in u(n)
  result = fieldLike(x, TaggedMatrix[E, N, Algebra[Unitary[Fundamental]]])
  eachSite(result, x, cayleyInverse)
  tangent = cayleyInverseTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyInverseCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayleyInverse*[E; N, K: static[int]](
  x: Field[Vector[TaggedMatrix[E, N, Unitary[Fundamental]], K]]
): Field[Vector[TaggedMatrix[E, N, Algebra[Unitary[Fundamental]]], K]] {.
  untyped, smooth
.} =
  result = fieldLike(
    x, Vector[TaggedMatrix[E, N, Algebra[Unitary[Fundamental]]], K]
  )
  eachLink(result, x, cayleyInverse, K)
  tangent = cayleyInverseTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyInverseCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayleyInverse*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]]]
): Field[TaggedMatrix[E, N, Algebra[SpecialOrthogonal[Fundamental]]]] {.
  untyped, smooth
.} =
  ## cay⁻¹(u) at every site, in so(n)
  result = fieldLike(
    x, TaggedMatrix[E, N, Algebra[SpecialOrthogonal[Fundamental]]]
  )
  eachSite(result, x, cayleyInverse)
  tangent = cayleyInverseTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyInverseCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayleyInverse*[E; N, K: static[int]](
  x: Field[Vector[TaggedMatrix[E, N, SpecialOrthogonal[Fundamental]], K]]
): Field[Vector[
  TaggedMatrix[E, N, Algebra[SpecialOrthogonal[Fundamental]]], K
]] {.
  untyped
, smooth.} =
  result = fieldLike(
    x, Vector[TaggedMatrix[E, N, Algebra[SpecialOrthogonal[Fundamental]]], K]
  )
  eachLink(result, x, cayleyInverse, K)
  tangent = cayleyInverseTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyInverseCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayleyInverse*[E; N: static[int]](
  x: Field[TaggedMatrix[E, N, Symplectic[Fundamental]]]
): Field[TaggedMatrix[E, N, Algebra[Symplectic[Fundamental]]]] {.
  untyped, smooth
.} =
  ## cay⁻¹(u) at every site, in sp(2n)
  result = fieldLike(x, TaggedMatrix[E, N, Algebra[Symplectic[Fundamental]]])
  eachSite(result, x, cayleyInverse)
  tangent = cayleyInverseTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = cayleyInverseCotangent(x, sigma)
    within Accelerator: x.cotangent += g

proc cayleyInverse*[E; N, K: static[int]](
  x: Field[Vector[TaggedMatrix[E, N, Symplectic[Fundamental]], K]]
): Field[Vector[TaggedMatrix[E, N, Algebra[Symplectic[Fundamental]]], K]] {.
  untyped
, smooth.} =
  result = fieldLike(
    x, Vector[TaggedMatrix[E, N, Algebra[Symplectic[Fundamental]]], K]
  )
  eachLink(result, x, cayleyInverse, K)
  tangent = cayleyInverseTangent(x, x.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = cayleyInverseCotangent(x, sigma)
    within Accelerator: x.cotangent += g
