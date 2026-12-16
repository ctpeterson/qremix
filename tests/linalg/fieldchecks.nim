#[
file: tests/linalg/fieldchecks.nim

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

## The checks of the field door tests: fields of links filled from hashes of
## the site, and a check that differentiates a smooth procedure of a field
## through functors, forward and reverse, and compares both with central
## differences. A probe pairs the field a door returns with a fixed field,
## so that the cotangent it starts from is that field.

import std/math
import qremix
import qremix/linalg/fields
import qremix/linalg/exponentials
import qremix/linalg/algebraprojections
import exponentialchecks

export exponentialchecks

proc generals*[E; N: static[int]](
  l: Lattice[RemixLanes];
  m: typedesc[Matrix[E, N]];
  which: int
): Field[Vector[Matrix[E, N], 4]] {.untyped.} =
  ## General matrices on every link, of entries in [-1, 1]
  result = l.newField(Vector[Matrix[E, N], 4])
  within Host:
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var v = default(Vector[Matrix[E, N], 4])
      for k in 0..<4: v[k] = direction(Matrix[E, N], 4*site + k, which)
      w[n] = v

proc algebras*[E; N: static[int]; G: LieGroup](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  which: int
): Field[Vector[TaggedMatrix[E, N, Algebra[G]], 4]] {.untyped.} =
  ## Elements of the algebra of m's group on every link
  result = l.newField(Vector[TaggedMatrix[E, N, Algebra[G]], 4])
  within Host:
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var v = default(Vector[TaggedMatrix[E, N, Algebra[G]], 4])
      for k in 0..<4:
        v[k] = lieAlgebraProjection(direction(Matrix[E, N], 4*site + k, which),
                                    TaggedMatrix[E, N, G])
      w[n] = v

proc groups*[E; N: static[int]; G: LieGroup](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  which: int;
  scale: float64
): Field[Vector[TaggedMatrix[E, N, G], 4]] {.untyped.} =
  ## e^(scale x) on every link, x of the algebra of m's group
  result = l.newField(Vector[TaggedMatrix[E, N, G], 4])
  within Host:
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var v = default(Vector[TaggedMatrix[E, N, G], 4])
      for k in 0..<4:
        let x = lieAlgebraProjection(
          direction(Matrix[E, N], 4*site + k, which), TaggedMatrix[E, N, G]
        )
        v[k] = exp(trusted(typeof(x), scale*general(x)))
      w[n] = v

proc generalOf*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  ## x as general matrices
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, general, K)

proc pairs*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): float64 {.untyped.} =
  ## Σ Re tr(x† y) over every link, site by site on the host
  let l = x.lattice
  within Host:
    let
      a = x.view(Read)
      b = y.view(Read)
    result.reduce for n in l.sites(Dense):
      var s = 0.0
      for k in 0..<K: s += pairing(a[n][k], b[n][k])
      return s

proc pairsOfVectors*[R; M, K: static[int]](
  x, y: Field[Vector[Vector[R, M], K]]
): float64 {.untyped.} =
  ## Σ x·y over every link, site by site on the host
  let l = x.lattice
  within Host:
    let
      a = x.view(Read)
      b = y.view(Read)
    result.reduce for n in l.sites(Dense):
      var s = 0.0
      for k in 0..<K:
        for i in 0..<M: s += a[n][k][i].value*b[n][k][i].value
      return s

proc distance*[E; N, K: static[int]; G, H](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, H], K]]
): float64 {.untyped.} =
  ## |x - y|/|y| over every link, site by site on the host
  let l = x.lattice
  var gaps, sizes = 0.0
  within Host:
    let
      a = x.view(Read)
      b = y.view(Read)
    gaps.reduce for n in l.sites(Dense):
      var s = 0.0
      for k in 0..<K:
        let d = general(a[n][k]) - general(b[n][k])
        s += pairing(d, d)
      return s
    sizes.reduce for n in l.sites(Dense):
      var s = 0.0
      for k in 0..<K: s += pairing(b[n][k], b[n][k])
      return s
  sqrt(gaps/sizes)

proc shiftedBy*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, G], K]];
  dx: Field[Vector[Matrix[E, N], K]];
  h: float64
): Field[Vector[TaggedMatrix[E, N, G], K]] {.untyped.} =
  ## x + h dx, for x general or of an algebra and dx of the same set
  let l = x.lattice
  result = fieldLike(x, Vector[TaggedMatrix[E, N, G], K])
  within Accelerator:
    let
      a = x.view(Read)
      b = dx.view(Read)
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      var v = a[n]
      for k in 0..<K:
        v[k] = trusted(typeof(a[n][k]), general(a[n][k]) + h*b[n][k])
      w[n] = v

proc movedBy*[E; N, K: static[int]; G: LieGroup](
  u: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, Algebra[G]], K]];
  h: float64
): Field[Vector[TaggedMatrix[E, N, G], K]] {.untyped.} =
  ## u e^(h y), in u's group
  let l = u.lattice
  result = fieldLike(u, Vector[TaggedMatrix[E, N, G], K])
  within Accelerator:
    let
      a = u.view(Read)
      b = y.view(Read)
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      var v = a[n]
      for k in 0..<K:
        let step = exp(trusted(typeof(b[n][k]), h*general(b[n][k])))
        v[k] = trusted(typeof(a[n][k]), general(a[n][k])*general(step))
      w[n] = v

proc towards*[E; N, K: static[int]; G: LieGroup](
  u: Field[Vector[TaggedMatrix[E, N, G], K]];
  y: Field[Vector[TaggedMatrix[E, N, Algebra[G]], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  ## u y, the tangent of u e^(h y) at h = 0
  let l = u.lattice
  result = fieldLike(u, Vector[Matrix[E, N], K])
  within Accelerator:
    let
      a = u.view(Read)
      b = y.view(Read)
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      var v = default(Vector[typeof(general(a[n][0])), K])
      for k in 0..<K: v[k] = general(a[n][k])*general(b[n][k])
      w[n] = v

proc probe*[E; N, K: static[int]; G](
  y: Field[Vector[TaggedMatrix[E, N, G], K]];
  c {.fixed.}: Field[Vector[Matrix[E, N], K]]
): float64 {.untyped, smooth.} =
  ## Σ Re tr(y† c)
  result = pairs(y, c)
  tangent = pairs(y.tangent, c)
  cotangent = proc (sigma: float64) =
    within Accelerator: y.cotangent += sigma*c

proc probeVectors*[R; M, K: static[int]](
  y: Field[Vector[Vector[R, M], K]];
  c {.fixed.}: Field[Vector[Vector[R, M], K]]
): float64 {.untyped, smooth.} =
  ## Σ y·c
  result = pairsOfVectors(y, c)
  tangent = pairsOfVectors(y.tangent, c)
  cotangent = proc (sigma: float64) =
    within Accelerator: y.cotangent += sigma*c

proc report*(name: string; along, adjoint, central, tolerance: float64) =
  ## Forward against reverse to rounding, and against central differences
  let
    agreement = abs(along - adjoint)/abs(along)
    differences = abs(along - central)/abs(along)
  expect(agreement <= 1e-12, name & " forward and reverse: " & $agreement)
  expect(differences <= tolerance, name & " central differences: " &
         $differences)
  print name, ": forward ", along, ", reverse ", agreement,
    " off, central differences ", differences, " off; tolerance ", tolerance

template checkAlong*(
  name: string;
  j: untyped;
  x, dx, plus, minus, c: typed;
  pairing: untyped;
  h, tolerance: float64
) {.untyped.} =
  ## j(x, c) differentiated along dx, forward and reverse, against central
  ## differences between j(plus, c) and j(minus, c), plus and minus x
  ## moved by ±h along dx
  block:
    var forward = newTangentFunctor()
    forward.tangent(x) = duplicate(dx)
    let (value, along) = forward.run j(x, c)
    var reverse = newCotangentFunctor()
    discard reverse.run j(x, c)
    reverse.seed 1.0
    let
      adjoint = pairing(reverse.cotangent(x), dx)
      central = (j(plus, c) - j(minus, c))/(2.0*h)
    report(name, along, adjoint, central, tolerance)

template checkAlongWith*(
  name: string;
  j: untyped;
  x, other, dx, plus, minus, c: typed;
  pairing: untyped;
  h, tolerance: float64
) {.untyped.} =
  ## checkAlong for j(x, other, c), other fixed
  block:
    var forward = newTangentFunctor()
    forward.tangent(x) = duplicate(dx)
    let (value, along) = forward.run j(x, other, c)
    var reverse = newCotangentFunctor()
    discard reverse.run j(x, other, c)
    reverse.seed 1.0
    let
      adjoint = pairing(reverse.cotangent(x), dx)
      central = (j(plus, other, c) - j(minus, other, c))/(2.0*h)
    report(name, along, adjoint, central, tolerance)

proc lexicographic*[T](x: Field[T]): Field[T] {.untyped.} =
  ## A copy of x in the lexicographic layout
  let l = x.lattice
  result = l.newField(T, layout = Lexicographic)
  within Accelerator:
    let a = x.view(Read)
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense): w[n] = a[n]

proc shiftedVectors*[R; M, K: static[int]](
  x, dx: Field[Vector[Vector[R, M], K]];
  h: float64
): Field[Vector[Vector[R, M], K]] {.untyped.} =
  ## x + h dx, for fields of real vectors on every link
  let l = x.lattice
  result = fieldLike(x, Vector[Vector[R, M], K])
  within Accelerator:
    let
      a = x.view(Read)
      b = dx.view(Read)
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      var v = a[n]
      for k in 0..<K: v[k] = a[n][k] + h*b[n][k]
      w[n] = v
