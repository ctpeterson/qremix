#[
file: src/qremix/linalg/fielddecompositions.nim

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

## Inverses, determinants, polar decompositions, projections onto groups,
## functions of Hermitian matrices and spectra on whole fields of matrices
## and of vectors of matrices at every site, by the site functions of the
## same names of inverses.nim, polar.nim, groupprojections.nim, hermitian.nim
## and eigensystems.nim. The smooth maps are smooth procedures, with their
## tangents and cotangents as procedures of their own; spectra are not.
##
## ```nim
## let
##   w = polar(v)                           # the unitary factor of v
##   u = lieGroupProjection(v, SpecialUnitaryMatrix[D, 3])
##   q = hermitianInverseSqrt(h)            # h^(-1/2) at every site
##   e = eigenvalues(h)                     # Field[Vector[Real[D], 3]]
##   d = determinant(v)                     # Field[Complex[D]]
## ```

import qremix/backend/execution
import qremix/field/tensors
import qremix/field/groups
import qremix/field/expressions
import qremix/field/smooth
import qremix/linalg/scalars
import qremix/linalg/inverses
import qremix/linalg/polar
import qremix/linalg/groupprojections
import qremix/linalg/hermitian
import qremix/linalg/eigensystems
import qremix/linalg/sitewise

export realComponent

# Site maps as the field loops call them

template inverseTangentAt(m, dm: untyped): untyped {.untyped.} =
  block:
    let w = general(inverse(m))
    (-1.0)*(w*(general(dm)*w))

template inverseCotangentAt(m, g: untyped): untyped {.untyped.} =
  block:
    let w = adj(general(inverse(m)))
    (-1.0)*(w*(general(g)*w))

template projectedTangentAt(m, dm, target: untyped): untyped {.untyped.} =
  lieGroupProjectionTangent(m, dm, target)

template projectedCotangentAt(m, g, target: untyped): untyped {.untyped.} =
  lieGroupProjectionCotangent(m, g, target)

# Inverses and determinants

proc inverseTangent*[E; N: static[int]; G, H](
  m: Field[TaggedMatrix[E, N, G]];
  dm: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of m⁻¹ along dm, -m⁻¹ dm m⁻¹, at every site
  result = fieldLike(m, Matrix[E, N])
  eachSite(result, m, dm, inverseTangentAt)

proc inverseTangent*[E; N, K: static[int]; G, H](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  dm: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLink(result, m, dm, inverseTangentAt, K)

proc inverseCotangent*[E; N: static[int]; G, H](
  m: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of m⁻¹ of sigma, -m⁻† sigma m⁻†, at every site
  result = fieldLike(m, Matrix[E, N])
  eachSite(result, m, sigma, inverseCotangentAt)

proc inverseCotangent*[E; N, K: static[int]; G, H](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLink(result, m, sigma, inverseCotangentAt, K)

proc inverse*[E; N: static[int]; G](
  m: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## m⁻¹ at every site of a field of matrices of no group
  result = fieldLike(m, Matrix[E, N])
  eachSite(result, m, inverse)
  tangent = inverseTangent(m, m.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = inverseCotangent(m, sigma)
    within Accelerator: m.cotangent += g

proc inverse*[E; N: static[int]; G: LieGroup](
  m: Field[TaggedMatrix[E, N, G]]
): Field[TaggedMatrix[E, N, G]] {.untyped, smooth.} =
  ## m⁻¹ at every site of a field of a group, in the group
  result = fieldLike(m, TaggedMatrix[E, N, G])
  eachSite(result, m, inverse)
  tangent = inverseTangent(m, m.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = inverseCotangent(m, sigma)
    within Accelerator: m.cotangent += g

proc inverse*[E; N, K: static[int]; G](
  m: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## m⁻¹ on every link
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLink(result, m, inverse, K)
  tangent = inverseTangent(m, m.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = inverseCotangent(m, sigma)
    within Accelerator: m.cotangent += g

proc inverse*[E; N, K: static[int]; G: LieGroup](
  m: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[TaggedMatrix[E, N, G], K]] {.untyped, smooth.} =
  ## m⁻¹ on every link of a field of a group, in the group
  result = fieldLike(m, Vector[TaggedMatrix[E, N, G], K])
  eachLink(result, m, inverse, K)
  tangent = inverseTangent(m, m.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = inverseCotangent(m, sigma)
    within Accelerator: m.cotangent += g

proc determinant*[E; N: static[int]; G](
  m: Field[TaggedMatrix[E, N, G]]
): Field[E] {.untyped.} =
  ## det m at every site
  result = fieldLike(m, E)
  eachSite(result, m, determinant)

proc determinant*[E; N, K: static[int]; G](
  m: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[E, K]] {.untyped.} =
  ## det m on every link
  result = fieldLike(m, Vector[E, K])
  eachLink(result, m, determinant, K)

proc logDeterminantTangent*[E; N: static[int]; G, H](
  m: Field[TaggedMatrix[E, N, G]];
  dm: Field[TaggedMatrix[E, N, H]]
): Field[E] {.untyped.} =
  ## The tangent of log det m along dm, tr(m⁻¹ dm), at every site
  result = fieldLike(m, E)
  eachSite(result, m, dm, logDeterminantTangent)

proc logDeterminantTangent*[E; N, K: static[int]; G, H](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  dm: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[E, K]] {.untyped.} =
  result = fieldLike(m, Vector[E, K])
  eachLink(result, m, dm, logDeterminantTangent, K)

proc logDeterminantCotangent*[E; N: static[int]; G](
  m: Field[TaggedMatrix[E, N, G]];
  sigma: Field[E]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of log det m of sigma, at every site
  result = fieldLike(m, Matrix[E, N])
  eachSite(result, m, sigma, logDeterminantCotangent)

proc logDeterminantCotangent*[E; N, K: static[int]; G](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[E, K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLink(result, m, sigma, logDeterminantCotangent, K)

proc logDeterminant*[E; N: static[int]; G](
  m: Field[TaggedMatrix[E, N, G]]
): Field[E] {.untyped.} =
  ## log det m at every site, the principal branch, without overflow
  result = fieldLike(m, E)
  eachSite(result, m, logDeterminant)

proc logDeterminant*[E; N, K: static[int]; G](
  m: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[E, K]] {.untyped.} =
  ## log det m on every link
  result = fieldLike(m, Vector[E, K])
  eachLink(result, m, logDeterminant, K)

# Polar decompositions and projections onto groups

proc polarTangent*[E; N: static[int]; G, H](
  m: Field[TaggedMatrix[E, N, G]];
  dm: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of the unitary factor of m along dm, at every site
  result = fieldLike(m, Matrix[E, N])
  eachSite(result, m, dm, polarTangent)

proc polarTangent*[E; N, K: static[int]; G, H](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  dm: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLink(result, m, dm, polarTangent, K)

proc polarCotangent*[E; N: static[int]; G, H](
  m: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of the unitary factor of m of sigma, at every site
  result = fieldLike(m, Matrix[E, N])
  eachSite(result, m, sigma, polarCotangent)

proc polarCotangent*[E; N, K: static[int]; G, H](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLink(result, m, sigma, polarCotangent, K)

proc polar*[E; N: static[int]; G](
  m: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## The unitary factor of the polar decomposition of m, at every site
  result = fieldLike(m, Matrix[E, N])
  eachSite(result, m, polar)
  tangent = polarTangent(m, m.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = polarCotangent(m, sigma)
    within Accelerator: m.cotangent += g

proc polar*[E; N, K: static[int]; G](
  m: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## The unitary factor of m on every link
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLink(result, m, polar, K)
  tangent = polarTangent(m, m.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = polarCotangent(m, sigma)
    within Accelerator: m.cotangent += g

proc lieGroupProjectionTangent*[E; N: static[int]; G, H; I: LieGroup](
  m: Field[TaggedMatrix[E, N, G]];
  dm: Field[TaggedMatrix[E, N, H]];
  target: typedesc[TaggedMatrix[E, N, I]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of the projection of m onto target's group along dm, at
  ## every site
  result = fieldLike(m, Matrix[E, N])
  eachSiteWith(result, m, dm, projectedTangentAt, target)

proc lieGroupProjectionTangent*[E; N, K: static[int]; G, H; I: LieGroup](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  dm: Field[Vector[TaggedMatrix[E, N, H], K]];
  target: typedesc[TaggedMatrix[E, N, I]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLinkWith(result, m, dm, projectedTangentAt, target, K)

proc lieGroupProjectionCotangent*[E; N: static[int]; G, H; I: LieGroup](
  m: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]];
  target: typedesc[TaggedMatrix[E, N, I]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of the projection of m onto target's group of sigma, at
  ## every site
  result = fieldLike(m, Matrix[E, N])
  eachSiteWith(result, m, sigma, projectedCotangentAt, target)

proc lieGroupProjectionCotangent*[E; N, K: static[int]; G, H; I: LieGroup](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]];
  target: typedesc[TaggedMatrix[E, N, I]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Matrix[E, N], K])
  eachLinkWith(result, m, sigma, projectedCotangentAt, target, K)

proc lieGroupProjection*[E; N: static[int]; G; I: LieGroup](
  m: Field[TaggedMatrix[E, N, G]];
  target: typedesc[TaggedMatrix[E, N, I]]
): Field[TaggedMatrix[E, N, I]] {.untyped, smooth.} =
  ## The element of target's group nearest to m, at every site, with the
  ## numbers of m
  result = fieldLike(m, TaggedMatrix[E, N, I])
  eachSiteWith(result, m, lieGroupProjection, target)
  tangent = lieGroupProjectionTangent(m, m.tangent, target)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = lieGroupProjectionCotangent(m, sigma, TaggedMatrix[E, N, I])
    within Accelerator: m.cotangent += g

proc lieGroupProjection*[E; N, K: static[int]; G; I: LieGroup](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  target: typedesc[TaggedMatrix[E, N, I]]
): Field[Vector[TaggedMatrix[E, N, I], K]] {.untyped, smooth.} =
  ## The element of target's group nearest to m on every link
  result = fieldLike(m, Vector[TaggedMatrix[E, N, I], K])
  eachLinkWith(result, m, lieGroupProjection, target, K)
  tangent = lieGroupProjectionTangent(m, m.tangent, target)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = lieGroupProjectionCotangent(m, sigma, TaggedMatrix[E, N, I])
    within Accelerator: m.cotangent += g

proc lieGroupProjection*[E; N: static[int]; G: LieGroup](
  u: Field[TaggedMatrix[E, N, G]]
): Field[TaggedMatrix[E, N, G]] {.untyped, smooth.} =
  ## u brought back onto its group, at every site, as after accumulated
  ## rounding
  result = fieldLike(u, TaggedMatrix[E, N, G])
  eachSiteWith(result, u, lieGroupProjection, TaggedMatrix[E, N, G])
  tangent = lieGroupProjectionTangent(u, u.tangent, TaggedMatrix[E, N, G])
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = lieGroupProjectionCotangent(u, sigma, TaggedMatrix[E, N, G])
    within Accelerator: u.cotangent += g

proc lieGroupProjection*[E; N, K: static[int]; G: LieGroup](
  u: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[TaggedMatrix[E, N, G], K]] {.untyped, smooth.} =
  ## u brought back onto its group on every link
  result = fieldLike(u, Vector[TaggedMatrix[E, N, G], K])
  eachLinkWith(result, u, lieGroupProjection, TaggedMatrix[E, N, G], K)
  tangent = lieGroupProjectionTangent(u, u.tangent, TaggedMatrix[E, N, G])
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = lieGroupProjectionCotangent(u, sigma, TaggedMatrix[E, N, G])
    within Accelerator: u.cotangent += g

# Functions of Hermitian matrices

proc hermitianSqrtTangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  dh: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of h^(1/2) along dh, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, dh, hermitianSqrtTangent)

proc hermitianSqrtTangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  dh: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, dh, hermitianSqrtTangent, K)

proc hermitianSqrtCotangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of h^(1/2) of sigma, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, sigma, hermitianSqrtCotangent)

proc hermitianSqrtCotangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, sigma, hermitianSqrtCotangent, K)

proc hermitianSqrt*[E; N: static[int]; G](
  h: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## h^(1/2) of the Hermitian part of h, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, hermitianSqrt)
  tangent = hermitianSqrtTangent(h, h.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = hermitianSqrtCotangent(h, sigma)
    within Accelerator: h.cotangent += g

proc hermitianSqrt*[E; N, K: static[int]; G](
  h: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## h^(1/2) on every link
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, hermitianSqrt, K)
  tangent = hermitianSqrtTangent(h, h.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = hermitianSqrtCotangent(h, sigma)
    within Accelerator: h.cotangent += g

proc hermitianInverseSqrtTangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  dh: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of h^(-1/2) along dh, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, dh, hermitianInverseSqrtTangent)

proc hermitianInverseSqrtTangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  dh: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, dh, hermitianInverseSqrtTangent, K)

proc hermitianInverseSqrtCotangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of h^(-1/2) of sigma, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, sigma, hermitianInverseSqrtCotangent)

proc hermitianInverseSqrtCotangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, sigma, hermitianInverseSqrtCotangent, K)

proc hermitianInverseSqrt*[E; N: static[int]; G](
  h: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## h^(-1/2) of the Hermitian part of h, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, hermitianInverseSqrt)
  tangent = hermitianInverseSqrtTangent(h, h.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = hermitianInverseSqrtCotangent(h, sigma)
    within Accelerator: h.cotangent += g

proc hermitianInverseSqrt*[E; N, K: static[int]; G](
  h: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## h^(-1/2) on every link
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, hermitianInverseSqrt, K)
  tangent = hermitianInverseSqrtTangent(h, h.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = hermitianInverseSqrtCotangent(h, sigma)
    within Accelerator: h.cotangent += g

proc hermitianLogTangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  dh: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of log h along dh, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, dh, hermitianLogTangent)

proc hermitianLogTangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  dh: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, dh, hermitianLogTangent, K)

proc hermitianLogCotangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of log h of sigma, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, sigma, hermitianLogCotangent)

proc hermitianLogCotangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, sigma, hermitianLogCotangent, K)

proc hermitianLog*[E; N: static[int]; G](
  h: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## log h of the Hermitian part of h, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, hermitianLog)
  tangent = hermitianLogTangent(h, h.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = hermitianLogCotangent(h, sigma)
    within Accelerator: h.cotangent += g

proc hermitianLog*[E; N, K: static[int]; G](
  h: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## log h on every link
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, hermitianLog, K)
  tangent = hermitianLogTangent(h, h.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = hermitianLogCotangent(h, sigma)
    within Accelerator: h.cotangent += g

proc hermitianExpTangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  dh: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of e^h along dh, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, dh, hermitianExpTangent)

proc hermitianExpTangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  dh: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, dh, hermitianExpTangent, K)

proc hermitianExpCotangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]]
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of e^h of sigma, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, sigma, hermitianExpCotangent)

proc hermitianExpCotangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, sigma, hermitianExpCotangent, K)

proc hermitianExp*[E; N: static[int]; G](
  h: Field[TaggedMatrix[E, N, G]]
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## e^h of the Hermitian part of h, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSite(result, h, hermitianExp)
  tangent = hermitianExpTangent(h, h.tangent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = hermitianExpCotangent(h, sigma)
    within Accelerator: h.cotangent += g

proc hermitianExp*[E; N, K: static[int]; G](
  h: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## e^h on every link
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLink(result, h, hermitianExp, K)
  tangent = hermitianExpTangent(h, h.tangent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = hermitianExpCotangent(h, sigma)
    within Accelerator: h.cotangent += g

proc hermitianPowerTangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  dh: Field[TaggedMatrix[E, N, H]];
  exponent: float64
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of h^exponent along dh, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSiteWith(result, h, dh, hermitianPowerTangent, exponent)

proc hermitianPowerTangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  dh: Field[Vector[TaggedMatrix[E, N, H], K]];
  exponent: float64
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLinkWith(result, h, dh, hermitianPowerTangent, exponent, K)

proc hermitianPowerCotangent*[E; N: static[int]; G, H](
  h: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]];
  exponent: float64
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of h^exponent of sigma, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSiteWith(result, h, sigma, hermitianPowerCotangent, exponent)

proc hermitianPowerCotangent*[E; N, K: static[int]; G, H](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]];
  exponent: float64
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLinkWith(result, h, sigma, hermitianPowerCotangent, exponent, K)

proc hermitianPower*[E; N: static[int]; G](
  h: Field[TaggedMatrix[E, N, G]];
  exponent {.fixed.}: float64
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## h^exponent of the Hermitian part of h, at every site
  result = fieldLike(h, Matrix[E, N])
  eachSiteWith(result, h, hermitianPower, exponent)
  tangent = hermitianPowerTangent(h, h.tangent, exponent)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = hermitianPowerCotangent(h, sigma, exponent)
    within Accelerator: h.cotangent += g

proc hermitianPower*[E; N, K: static[int]; G](
  h: Field[Vector[TaggedMatrix[E, N, G], K]];
  exponent {.fixed.}: float64
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## h^exponent on every link
  result = fieldLike(h, Vector[Matrix[E, N], K])
  eachLinkWith(result, h, hermitianPower, exponent, K)
  tangent = hermitianPowerTangent(h, h.tangent, exponent)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = hermitianPowerCotangent(h, sigma, exponent)
    within Accelerator: h.cotangent += g

# Spectra

proc eigenvaluesOf*[E; N: static[int]; G; R](
  m: Field[TaggedMatrix[E, N, G]];
  real: typedesc[R]
): Field[Vector[R, N]] {.untyped.} =
  ## eigenvalues with the numbers of its result given
  result = fieldLike(m, Vector[R, N])
  eachSite(result, m, eigenvalues)

proc eigenvaluesOf*[E; N, K: static[int]; G; R](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  real: typedesc[R]
): Field[Vector[Vector[R, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Vector[R, N], K])
  eachLink(result, m, eigenvalues, K)

template eigenvalues*[E; N: static[int]; G](
  m: Field[TaggedMatrix[E, N, G]]
): untyped {.untyped.} =
  ## The eigenvalues of the Hermitian part of m, ascending, at every site: a
  ## field of real vectors
  eigenvaluesOf(m, typeof(realComponent(default(E))))

template eigenvalues*[E; N, K: static[int]; G](
  m: Field[Vector[TaggedMatrix[E, N, G], K]]
): untyped {.untyped.} =
  ## The eigenvalues of the Hermitian part of m, ascending, on every link
  eigenvaluesOf(m, typeof(realComponent(default(E))))

proc eigenphasesOf*[E; N: static[int]; G; R](
  m: Field[TaggedMatrix[E, N, G]];
  real: typedesc[R]
): Field[Vector[R, N]] {.untyped.} =
  ## eigenphases with the numbers of its result given
  result = fieldLike(m, Vector[R, N])
  eachSite(result, m, eigenphases)

proc eigenphasesOf*[E; N, K: static[int]; G; R](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  real: typedesc[R]
): Field[Vector[Vector[R, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Vector[R, N], K])
  eachLink(result, m, eigenphases, K)

template eigenphases*[E; N: static[int]; G](
  m: Field[TaggedMatrix[E, N, G]]
): untyped {.untyped.} =
  ## The phases of the eigenvalues of the unitary m, ascending in (-π, π], at
  ## every site: a field of real vectors
  eigenphasesOf(m, typeof(realComponent(default(E))))

template eigenphases*[E; N, K: static[int]; G](
  m: Field[Vector[TaggedMatrix[E, N, G], K]]
): untyped {.untyped.} =
  ## The phases of the eigenvalues of the unitary m, ascending in (-π, π], on
  ## every link
  eigenphasesOf(m, typeof(realComponent(default(E))))

proc singularValuesOf*[E; N: static[int]; G; R](
  m: Field[TaggedMatrix[E, N, G]];
  real: typedesc[R]
): Field[Vector[R, N]] {.untyped.} =
  ## singularValues with the numbers of its result given
  result = fieldLike(m, Vector[R, N])
  eachSite(result, m, singularValues)

proc singularValuesOf*[E; N, K: static[int]; G; R](
  m: Field[Vector[TaggedMatrix[E, N, G], K]];
  real: typedesc[R]
): Field[Vector[Vector[R, N], K]] {.untyped.} =
  result = fieldLike(m, Vector[Vector[R, N], K])
  eachLink(result, m, singularValues, K)

template singularValues*[E; N: static[int]; G](
  m: Field[TaggedMatrix[E, N, G]]
): untyped {.untyped.} =
  ## The singular values of m, descending, at every site: a field of real
  ## vectors
  singularValuesOf(m, typeof(realComponent(default(E))))

template singularValues*[E; N, K: static[int]; G](
  m: Field[Vector[TaggedMatrix[E, N, G], K]]
): untyped {.untyped.} =
  ## The singular values of m, descending, on every link
  singularValuesOf(m, typeof(realComponent(default(E))))
