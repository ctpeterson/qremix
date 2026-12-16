#[
file: src/qremix/linalg/fieldpowers.nim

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

## Powers and geodesics on whole fields of matrices and of vectors of
## matrices at every site: smooth procedures in the fields, with the power t
## fixed, and their tangents and cotangents as procedures of their own. See
## powers.nim for the site algorithms.
##
## ```nim
## let
##   w = power(u, 0.5)            # u^(1/2) on every link, in u's group
##   g = geodesic(u, v, 0.25)     # u (u† v)^(1/4)
##   (cu, cv) = geodesicCotangent(u, v, sigma, 0.25)
## ```

import qremix/backend/execution
import qremix/field/tensors
import qremix/field/groups
import qremix/field/expressions
import qremix/field/smooth
import qremix/linalg/powers
import qremix/linalg/sitewise

template eachSiteOfFour(z, x, y, dx, dy, f, s: untyped) {.untyped.} =
  ## z[n] = f(x[n], y[n], dx[n], dy[n], s) at every site
  block:
    let l = x.lattice
    require(x.fieldLayout == y.fieldLayout and
            x.fieldLayout == dx.fieldLayout and
            x.fieldLayout == dy.fieldLayout, "the fields differ in layout")
    within Accelerator:
      let
        a = x.view(Read)
        b = y.view(Read)
        c = dx.view(Read)
        d = dy.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed): w[n] = f(a[n], b[n], c[n], d[n], s)
      else:
        parallel for n in l.sites(Dense): w[n] = f(a[n], b[n], c[n], d[n], s)

template eachLinkOfFour(z, x, y, dx, dy, f, s: untyped; links: static[int]) {.
  untyped
.} =
  ## z[n][k] = f(x[n][k], y[n][k], dx[n][k], dy[n][k], s) on every link
  block:
    let l = x.lattice
    require(x.fieldLayout == y.fieldLayout and
            x.fieldLayout == dx.fieldLayout and
            x.fieldLayout == dy.fieldLayout, "the fields differ in layout")
    within Accelerator:
      let
        a = x.view(Read)
        b = y.view(Read)
        c = dx.view(Read)
        d = dy.view(Read)
      var w = z.view(WriteDiscard)
      if x.fieldLayout == AoSoA:
        parallel for n in l.sites(Packed):
          for k in 0..<links: w[n][k] = f(a[n][k], b[n][k], c[n][k], d[n][k], s)
      else:
        parallel for n in l.sites(Dense):
          for k in 0..<links: w[n][k] = f(a[n][k], b[n][k], c[n][k], d[n][k], s)

proc powerTangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  dx: Field[TaggedMatrix[E, N, H]];
  t: float64
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of x^t along dx, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSiteWith(result, x, dx, powerTangent, t)

proc powerTangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  dx: Field[Vector[TaggedMatrix[E, N, H], K]];
  t: float64
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLinkWith(result, x, dx, powerTangent, t, K)

proc powerCotangent*[E; N: static[int]; G, H](
  x: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]];
  t: float64
): Field[Matrix[E, N]] {.untyped.} =
  ## The cotangent of x^t of sigma, at every site
  result = fieldLike(x, Matrix[E, N])
  eachSiteWith(result, x, sigma, powerCotangent, t)

proc powerCotangent*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]];
  t: float64
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLinkWith(result, x, sigma, powerCotangent, t, K)

proc geodesicTangent*[E; N: static[int]; G: LieGroup; H, I](
  u, v: Field[TaggedMatrix[E, N, G]];
  du: Field[TaggedMatrix[E, N, H]];
  dv: Field[TaggedMatrix[E, N, I]];
  t: float64
): Field[Matrix[E, N]] {.untyped.} =
  ## The tangent of the geodesic along du and dv, at every site
  result = fieldLike(u, Matrix[E, N])
  eachSiteOfFour(result, u, v, du, dv, geodesicTangent, t)

proc geodesicTangent*[E; N, K: static[int]; G: LieGroup; H, I](
  u, v: Field[Vector[TaggedMatrix[E, N, G], K]];
  du: Field[Vector[TaggedMatrix[E, N, H], K]];
  dv: Field[Vector[TaggedMatrix[E, N, I], K]];
  t: float64
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(u, Vector[Matrix[E, N], K])
  eachLinkOfFour(result, u, v, du, dv, geodesicTangent, t, K)

proc geodesicCotangent*[E; N: static[int]; G: LieGroup; H](
  u, v: Field[TaggedMatrix[E, N, G]];
  sigma: Field[TaggedMatrix[E, N, H]];
  t: float64
): (Field[Matrix[E, N]], Field[Matrix[E, N]]) {.untyped.} =
  ## The cotangents of the geodesic of sigma, for u and for v, at every site
  let l = u.lattice
  var
    cu = fieldLike(u, Matrix[E, N])
    cv = fieldLike(u, Matrix[E, N])
  require(u.fieldLayout == v.fieldLayout and
          u.fieldLayout == sigma.fieldLayout, "the fields differ in layout")
  within Accelerator:
    let
      a = u.view(Read)
      b = v.view(Read)
      c = sigma.view(Read)
    var
      p = cu.view(WriteDiscard)
      q = cv.view(WriteDiscard)
    if u.fieldLayout == AoSoA:
      parallel for n in l.sites(Packed):
        let (x, y) = geodesicCotangent(a[n], b[n], c[n], t)
        p[n] = x
        q[n] = y
    else:
      parallel for n in l.sites(Dense):
        let (x, y) = geodesicCotangent(a[n], b[n], c[n], t)
        p[n] = x
        q[n] = y
  (cu, cv)

proc geodesicCotangent*[E; N, K: static[int]; G: LieGroup; H](
  u, v: Field[Vector[TaggedMatrix[E, N, G], K]];
  sigma: Field[Vector[TaggedMatrix[E, N, H], K]];
  t: float64
): (Field[Vector[Matrix[E, N], K]], Field[Vector[Matrix[E, N], K]]) {.
  untyped
.} =
  let l = u.lattice
  var
    cu = fieldLike(u, Vector[Matrix[E, N], K])
    cv = fieldLike(u, Vector[Matrix[E, N], K])
  require(u.fieldLayout == v.fieldLayout and
          u.fieldLayout == sigma.fieldLayout, "the fields differ in layout")
  within Accelerator:
    let
      a = u.view(Read)
      b = v.view(Read)
      c = sigma.view(Read)
    var
      p = cu.view(WriteDiscard)
      q = cv.view(WriteDiscard)
    if u.fieldLayout == AoSoA:
      parallel for n in l.sites(Packed):
        for k in 0..<K:
          let (x, y) = geodesicCotangent(a[n][k], b[n][k], c[n][k], t)
          p[n][k] = x
          q[n][k] = y
    else:
      parallel for n in l.sites(Dense):
        for k in 0..<K:
          let (x, y) = geodesicCotangent(a[n][k], b[n][k], c[n][k], t)
          p[n][k] = x
          q[n][k] = y
  (cu, cv)

proc power*[E; N: static[int]; G](
  x: Field[TaggedMatrix[E, N, G]];
  t {.fixed.}: float64
): Field[Matrix[E, N]] {.untyped, smooth.} =
  ## x^t = e^(t log x) at every site of a field of matrices of no group
  result = fieldLike(x, Matrix[E, N])
  eachSiteWith(result, x, power, t)
  tangent = powerTangent(x, x.tangent, t)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = powerCotangent(x, sigma, t)
    within Accelerator: x.cotangent += g

proc power*[E; N: static[int]; G: LieGroup](
  x: Field[TaggedMatrix[E, N, G]];
  t {.fixed.}: float64
): Field[TaggedMatrix[E, N, G]] {.untyped, smooth.} =
  ## x^t at every site of a field of a group, in the group
  result = fieldLike(x, TaggedMatrix[E, N, G])
  eachSiteWith(result, x, power, t)
  tangent = powerTangent(x, x.tangent, t)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let g = powerCotangent(x, sigma, t)
    within Accelerator: x.cotangent += g

proc power*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  t {.fixed.}: float64
): Field[Vector[Matrix[E, N], K]] {.untyped, smooth.} =
  ## x^t on every link
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLinkWith(result, x, power, t, K)
  tangent = powerTangent(x, x.tangent, t)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = powerCotangent(x, sigma, t)
    within Accelerator: x.cotangent += g

proc power*[E; N, K: static[int]; G: LieGroup](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  t {.fixed.}: float64
): Field[Vector[TaggedMatrix[E, N, G], K]] {.untyped, smooth.} =
  ## x^t on every link of a field of a group, in the group
  result = fieldLike(x, Vector[TaggedMatrix[E, N, G], K])
  eachLinkWith(result, x, power, t, K)
  tangent = powerTangent(x, x.tangent, t)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let g = powerCotangent(x, sigma, t)
    within Accelerator: x.cotangent += g

proc geodesic*[E; N: static[int]; G: LieGroup](
  u: Field[TaggedMatrix[E, N, G]];
  v: Field[TaggedMatrix[E, N, G]];
  t {.fixed.}: float64
): Field[TaggedMatrix[E, N, G]] {.untyped, smooth.} =
  ## u (u† v)^t at every site
  result = fieldLike(u, TaggedMatrix[E, N, G])
  eachSiteWith(result, u, v, geodesic, t)
  tangent = geodesicTangent(u, v, u.tangent, v.tangent, t)
  cotangent = proc (sigma: Field[Matrix[E, N]]) =
    let (cu, cv) = geodesicCotangent(u, v, sigma, t)
    within Accelerator:
      u.cotangent += cu
      v.cotangent += cv

proc geodesic*[E; N, K: static[int]; G: LieGroup](
  u: Field[Vector[TaggedMatrix[E, N, G], K]];
  v: Field[Vector[TaggedMatrix[E, N, G], K]];
  t {.fixed.}: float64
): Field[Vector[TaggedMatrix[E, N, G], K]] {.untyped, smooth.} =
  ## u (u† v)^t on every link
  result = fieldLike(u, Vector[TaggedMatrix[E, N, G], K])
  eachLinkWith(result, u, v, geodesic, t, K)
  tangent = geodesicTangent(u, v, u.tangent, v.tangent, t)
  cotangent = proc (sigma: Field[Vector[Matrix[E, N], K]]) =
    let (cu, cv) = geodesicCotangent(u, v, sigma, t)
    within Accelerator:
      u.cotangent += cu
      v.cotangent += cv
