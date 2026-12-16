<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License. See LICENSE. -->

# Group derivatives and gauge transport

For a group-valued link or site field `u`, an algebra field `x` defines the path

\[
U(t)=\exp(tX)U,\qquad \dot U(0)=XU.
\]

This convention identifies the tangent at \(U\) with \(X=\dot U U^\dagger\) by **right trivialization**. Use a group tag such as `SpecialUnitaryMatrix[D, 3]` and its corresponding algebra tag `SpecialUnitaryAlgebraMatrix[D, 3]`. The same operations work on a vector of such matrices per lattice site. Use matching field layouts for paired inputs.

## Differentiating a scalar action

Suppose `action` is a [smooth procedure](qremix.md#smooth-procedures) on the gauge field `u` with a fixed parameter `beta`. Given a direction `x` in its Lie algebra, the following two calculations give the same directional derivative.

```nim
var forward = newFunctor(LieTangent)
forward.tangent(u, x)
let (value, slope) = forward.apply action(u, beta)

var gradient = newFunctor(LieGradient)
let energy = gradient.apply action(u, beta)
let force = gradient.wrt(u)
var paired = 0.0
within Accelerator:
  paired = inner(force, x)
```

`forward.tangent(u, x)` computes `lieVariation(u, x)` and binds it as the ambient tangent. Bind it again if the point or direction changes. The result of the tangent call contains the ordinary value and the ambient derivative, with general matrices for a matrix-valued result.

If \(G\) is the ambient gradient returned by `Gradient`, the algebra field `gradient.wrt(u)` is

\[
F=\operatorname{proj}_{\mathfrak g}(GU^\dagger).
\]

The projection is orthogonal for the pairing used by smooth procedures, \(\operatorname{Re}\sum\operatorname{tr}(A^\dagger B)\). It gives \(\langle F,X\rangle=\langle G,XU\rangle\). This is the **positive gradient**. Multiplying it by \(-1\) gives the negative action gradient. The coordinate metric of `lieInnerProduct` in the fundamental representation is twice this pairing, so the gradient under that metric would be \(F/2\).

## Differentiating the force

`newFunctor(Tangent, LieGradient)` differentiates the projected gradient along the path above. Use the same field variable in `tangent`, as the first argument to `apply`, and as the first input of the action. Supply a `HessianPass` overload of the action returning the ambient gradient and its differential. This uses the same rule as `newFunctor(Tangent, Gradient)`.

```nim
var curvature = newFunctor(Tangent, LieGradient)
curvature.tangent(u, x)
let (force, change) = curvature.apply action(u, beta)
```

If \(H\) maps an ambient perturbation to the change in \(G\), the second field is

\[
\dot F=\operatorname{proj}_{\mathfrak g}\left(
H[XU]U^\dagger + G(XU)^\dagger
\right).
\]

The second term accounts for the moving factor \(U^\dagger\). This derivative compares force components in the same algebra. It assumes no additional connection or parallel transport. Both results use the same positive-gradient convention as `LieGradient`.

## Seeding a reverse pass

```nim
var reverse = newFunctor(LieCotangent)
let energy = reverse.apply action(u, beta)
reverse.seed(1.0)
let force = reverse.cotangent(u)
```

`LieCotangent` accepts an arbitrary output cotangent as `reverse.seed(sigma)`. For a group-valued output `v`, `reverse.seed(v, y)` accepts an algebra element `y` by forming the ambient seed \(YV\). Both `cotangent(u)` and `wrt(u)` return owned fields. Each uses `liePullback(u, g)` to project the accumulated ambient cotangent `g`. Keep the arguments unchanged through this projection.

## Lattice operations

For one site matrix `g`, one link matrix per axis in `u`, and a color vector `psi` at each site, use

```nim
let
  gauge = newFunctor(GaugeTransform)
  transformedLinks = gauge.apply(g, u)
  transformedPsi = gauge.apply(g, psi)
  derivative = newFunctor(CovariantDerivative)
  dPsi = derivative.apply(u, psi, mu, spacing)
```

On a full periodic lattice these implement

\[
\begin{aligned}
\psi'(x)&=g(x)\psi(x),\\
U'_\mu(x)&=g(x)U_\mu(x)g(x+\hat\mu)^\dagger,\\
D^+_\mu\psi(x)&=\frac{U_\mu(x)\psi(x+\hat\mu)-\psi(x)}{a}.
\end{aligned}
\]

`mu` is zero based and the positive spacing \(a\) defaults to one. Link transformation exchanges the forward neighbours of `g`. The forward difference exchanges only the requested neighbour of `psi`. Both use [asynchronous stencil reads](qremix.md#overlapping-halo-exchange-with-computation).

The [geometry test](../tests/smooth/tgeometryfunctors.nim) checks both derivatives by centered differences on the group, a group-valued output seed, and the covariance identity \(D^+_\mu(U')\psi'=g D^+_\mu(U)\psi\).
