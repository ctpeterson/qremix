#[
file: src/qremix/field/geometryfunctors.nim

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

## Group variations X U and their adjoints, gauge transformations and
## covariant forward differences for fields on a periodic lattice.

import qremix/backend/execution
import qremix/field/groups
import qremix/field/smooth
import qremix/field/higherfunctors
import qremix/field/linearization
import qremix/linalg/algebraprojections
import qremix/linalg/sitewise

type
  LieTangent* = object
  LieCotangent* = object
  LieGradient* = object
  LieTangentFunctor* = object
    ambient: TangentFunctor
  LieCotangentFunctor* = object
    ambient: CotangentFunctor
  LieGradientFunctor* = object
    ambient: GradientFunctor
  GaugeTransform* = object
  CovariantDerivative* = object

proc newFunctor*(kind: typedesc[LieTangent]): LieTangentFunctor =
  LieTangentFunctor(ambient: newFunctor(Tangent))

proc newFunctor*(kind: typedesc[LieCotangent]): LieCotangentFunctor =
  LieCotangentFunctor(ambient: newFunctor(Cotangent))

proc newFunctor*(kind: typedesc[LieGradient]): LieGradientFunctor =
  LieGradientFunctor(ambient: newFunctor(Gradient))

proc newFunctor*(kind: typedesc[GaugeTransform]): GaugeTransform =
  GaugeTransform()

proc newFunctor*(kind: typedesc[CovariantDerivative]): CovariantDerivative =
  CovariantDerivative()

template rightTranslate(u, x: untyped): untyped {.untyped.} =
  x*u

template rightPullback(u, g: untyped): untyped {.untyped.} =
  lieAlgebraProjection(g*adj(u), typeof(u))

proc lieVariation*[T; N: static[int]; G: LieGroup](
  u: Field[TaggedMatrix[T, N, G]];
  x: Field[TaggedMatrix[T, N, Algebra[G]]]
): Field[Matrix[T, N]] {.untyped.} =
  ## The ambient tangent of exp(t X) U at t = 0
  result = fieldLike(u, Matrix[T, N])
  eachSite(result, u, x, rightTranslate)

proc lieVariation*[T; N, K: static[int]; G: LieGroup](
  u: Field[Vector[TaggedMatrix[T, N, G], K]];
  x: Field[Vector[TaggedMatrix[T, N, Algebra[G]], K]]
): Field[Vector[Matrix[T, N], K]] {.untyped.} =
  result = fieldLike(u, Vector[Matrix[T, N], K])
  eachLink(result, u, x, rightTranslate, K)

proc liePullback*[T; N: static[int]; G: LieGroup](
  u: Field[TaggedMatrix[T, N, G]];
  g: Field[Matrix[T, N]]
): Field[TaggedMatrix[T, N, Algebra[G]]] {.untyped.} =
  ## The adjoint of X -> X U under the real Frobenius pairing
  result = fieldLike(u, TaggedMatrix[T, N, Algebra[G]])
  eachSite(result, u, g, rightPullback)

proc liePullback*[T; N, K: static[int]; G: LieGroup](
  u: Field[Vector[TaggedMatrix[T, N, G], K]];
  g: Field[Vector[Matrix[T, N], K]]
): Field[Vector[TaggedMatrix[T, N, Algebra[G]], K]] {.untyped.} =
  result = fieldLike(u, Vector[TaggedMatrix[T, N, Algebra[G]], K])
  eachLink(result, u, g, rightPullback, K)

template tangent*(f: var LieTangentFunctor; u, x: untyped) {.untyped.} =
  ## Bind the algebra direction x at the current point u.
  f.ambient.tangent(u) = lieVariation(u, x)

template apply*(f: var LieTangentFunctor; call: untyped): untyped {.untyped.} =
  f.ambient.apply(call)

template apply*(
  f: var LieCotangentFunctor; call: untyped
): untyped {.untyped.} =
  f.ambient.apply(call)

proc seed*[T](f: var LieCotangentFunctor; sigma: T) {.untyped.} =
  ## Seed with the ordinary output cotangent.
  f.ambient.seed(sigma)

proc seed*[T, X](
  f: var LieCotangentFunctor; u: Field[T]; x: Field[X]
) {.untyped.} =
  ## For a group-valued output u, seed with an algebra element x.
  f.ambient.seed(lieVariation(u, x))

template cotangent*(f: LieCotangentFunctor; u: untyped): untyped {.untyped.} =
  liePullback(u, f.ambient.cotangent(u))

template apply*(f: var LieGradientFunctor; call: untyped): untyped {.untyped.} =
  ## Evaluate a scalar action and propagate its unit cotangent.
  f.ambient.apply(call)

template wrt*(f: LieGradientFunctor; u: untyped): untyped {.untyped.} =
  ## The right-trivialized gradient as an owned field of algebra elements.
  liePullback(u, f.ambient.wrt(u))

# Differentiate the projected force in the same algebra at every point.

type LieCurvatureFunctor* = object
  direction: TangentFunctor

proc compose*(
  outer: TangentFunctor; inner: LieGradientFunctor
): LieCurvatureFunctor =
  LieCurvatureFunctor(direction: outer)

proc newFunctor*(
  outer: typedesc[Tangent]; inner: typedesc[LieGradient]
): LieCurvatureFunctor =
  compose(newFunctor(Tangent), newFunctor(LieGradient))

template tangent*(f: var LieCurvatureFunctor; u, x: untyped) {.untyped.} =
  f.direction.tangent(u) = lieVariation(u, x)

proc projectedPair[A, B, C](
  u: Field[A]; du, g, dg: Field[B]; site: typedesc[C]; links: static[int]
): (Field[C], Field[C]) {.untyped.} =
  let l = u.lattice
  var
    force = fieldLike(u, C)
    change = fieldLike(u, C)
  within Accelerator:
    let
      a = u.view(Read)
      da = du.view(Read)
      b = g.view(Read)
      db = dg.view(Read)
    var
      w = force.view(WriteDiscard)
      dw = change.view(WriteDiscard)
    template project(v, dv, h, dh, r, dr: untyped) {.untyped.} =
      r = rightPullback(v, h)
      dr = lieAlgebraProjection(dh*adj(v) + h*adj(dv), typeof(v))
    template evaluate(order: untyped) {.untyped.} =
      parallel for n in l.sites(order):
        when A is TaggedMatrix:
          project(a[n], da[n], b[n], db[n], w[n], dw[n])
        else:
          for k in 0..<links:
            project(a[n][k], da[n][k], b[n][k], db[n][k], w[n][k], dw[n][k])
    if u.fieldLayout == AoSoA and du.fieldLayout == AoSoA and
        g.fieldLayout == AoSoA and dg.fieldLayout == AoSoA: evaluate(Packed)
    else: evaluate(Dense)
  (move(force), move(change))

proc projectedGradient[T; N: static[int]; G: LieGroup](
  u: Field[TaggedMatrix[T, N, G]]; du, g, dg: Field[Matrix[T, N]]
): (
  Field[TaggedMatrix[T, N, Algebra[G]]],
  Field[TaggedMatrix[T, N, Algebra[G]]]
) {.untyped.} =
  projectedPair(u, du, g, dg, TaggedMatrix[T, N, Algebra[G]], 0)

proc projectedGradient[T; N, K: static[int]; G: LieGroup](
  u: Field[Vector[TaggedMatrix[T, N, G], K]];
  du, g, dg: Field[Vector[Matrix[T, N], K]]
): (
  Field[Vector[TaggedMatrix[T, N, Algebra[G]], K]],
  Field[Vector[TaggedMatrix[T, N, Algebra[G]], K]]
) {.untyped.} =
  projectedPair(u, du, g, dg, Vector[TaggedMatrix[T, N, Algebra[G]], K], K)

template remixForcePair*(
  f: var LieCurvatureFunctor; u, g, h: untyped
): untyped {.untyped.} =
  block:
    let dg = h.apply(f.direction.tangent(u))
    projectedGradient(u, f.direction.tangent(u), g, dg)

template apply*(
  f: var LieCurvatureFunctor; call: untyped
): untyped {.untyped.} =
  remixHigher(f, call)

# Site transformations and transport of fundamental vectors

template act(g, x: untyped): untyped {.untyped.} = g*x

proc apply*[T; N: static[int]; G: LieGroup](
  f: GaugeTransform;
  g: Field[TaggedMatrix[T, N, G]];
  psi: Field[Vector[T, N]]
): Field[Vector[T, N]] {.untyped.} =
  ## psi'(x) = g(x) psi(x)
  result = psi.newLike()
  eachSite(result, g, psi, act)

proc apply*[T; N, K: static[int]; G: LieGroup](
  f: GaugeTransform;
  g: Field[TaggedMatrix[T, N, G]];
  u: Field[Vector[TaggedMatrix[T, N, G], K]]
): Field[Vector[TaggedMatrix[T, N, G], K]] {.untyped.} =
  ## U'_mu(x) = g(x) U_mu(x) g(x+mu)†
  let
    l = u.lattice
    st = l.newStencil(forwardStencil(K))
  result = u.newLike()
  sequester Halo(st), Async:
    g.exchange()
    within Accelerator:
      let
        a = g.view(Read)
        b = u.view(Read)
        s = st.view(Read)
      var w = result.view(WriteDiscard)
      template transform(order: untyped) {.untyped.} =
        parallel for n in l.sites(order):
          for mu in 0..<K:
            w[n][mu] = a[n]*b[n][mu]*adj(a[n -> s[mu]])

      if u.fieldLayout == AoSoA and g.fieldLayout == AoSoA: transform(Packed)
      else: transform(Dense)

proc apply*[T; N, K: static[int]; G: LieGroup](
  f: CovariantDerivative;
  u: Field[Vector[TaggedMatrix[T, N, G], K]];
  psi: Field[Vector[T, N]];
  mu: int;
  spacing = 1.0
): Field[Vector[T, N]] {.untyped.} =
  ## (U_mu(x) psi(x+mu) - psi(x)) / spacing
  require(mu >= 0 and mu < K, "invalid covariant derivative axis")
  require(spacing > 0.0, "spacing must be positive")
  let
    l = u.lattice
    inverse = 1.0/spacing
    st = l.newStencil()
  var shift = default(array[K, int])
  shift[mu] = 1
  discard st.add(shift)
  result = psi.newLike()
  sequester Halo(st), Async:
    psi.exchange()
    within Accelerator:
      let
        a = u.view(Read)
        b = psi.view(Read)
        s = st.view(Read)
      var w = result.view(WriteDiscard)
      template derivative(order: untyped) {.untyped.} =
        parallel for n in l.sites(order):
          w[n] = inverse*(a[n][mu]*b[n -> s[0]] - b[n])

      if u.fieldLayout == AoSoA and psi.fieldLayout == AoSoA: derivative(Packed)
      else: derivative(Dense)
