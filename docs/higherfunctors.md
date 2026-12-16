<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License. See LICENSE. -->

# Taylor series and second derivatives

A [smooth procedure](qremix.md#smooth-procedures) on `float64` arguments can evaluate a truncated series by carrying coefficients through its arithmetic. For example, take a cubic polynomial along a line.

```nim
proc cube(x: float64): float64 {.smooth.} =
  result = x*x*x

var
  x = 2.0
  jet = newFunctor(Jet, order = 4)
jet.tangent(x) = 3.0
let series = jet.apply cube(x)
```

Here `series[k]` is the coefficient of tᵏ in (2 + 3t)³. The coefficients from degree zero to four are 8, 36, 54, 27 and 0. Multiply the coefficient by k! for the kth derivative. The order is a positive compile-time integer and defaults to two.

The compiler creates a lazy overload for a concrete smooth procedure returning `float64` with active `float64` parameters. It evaluates the primal body on `Taylor[N]` inputs. An argument marked `{.fixed.}` supplies just its constant term. Arithmetic includes addition, subtraction, multiplication and division by a series with nonzero constant term. A called operation must also accept series arguments. For instance, multiplication uses convolution, so a product of two cubics needs no special derivative rule. No finite-difference step is involved.

## Two directions

```nim
proc energy(x, y: float64): float64 {.smooth.} =
  result = x*x*y

var
  y = 5.0
  mixed = newFunctor(Tangent, Tangent)
mixed.tangent(x) = 1.0
mixed.secondTangent(y) = 1.0
let both = mixed.apply energy(x, y)
```

The two directions use independent bindings. The result has the form `((value, first), (second, mixed))`. Here it is `((20, 20), (4, 4))`. Internally `Taylor[N]` represents a(t) + s b(t), dropping terms in s² and powers of t above N. The coefficient of st gives the mixed derivative.

## Hessian products

```nim
var curvature = newFunctor(Tangent, Gradient)
curvature.tangent(x) = 3.0
let
  (gradient, change) = curvature.apply cube(x)
  (g, h) = newFunctor(Hessian).apply cube(x)
  other = h.apply(-2.0)
```

At x = 2 both gradients are 12. The variations for directions 3 and −2 are 36 and −24. `Hessian` returns the derivative in the first argument and its matrix-free differential with the remaining arguments fixed. For scalar `Tangent` of `Gradient`, directions in other active inputs can also contribute to the change of the first partial derivative.

## Field actions

A field action can provide an explicit `HessianPass` overload. For example, if `potential(x)` sums x³/3 over a real field and `slope(x)` is the smooth pointwise square, the following rule supplies its gradient and second derivative.

```nim
type Scalar = Field[Real[D]]

proc potential(
  pass: HessianPass; x: Scalar
): (Scalar, Differential[Scalar, Scalar]) =
  newFunctor(Linearization).apply slope(x)
```

Both `Hessian` and `Tangent` of `Gradient` use this rule. The operator acts on the first field, so bind its direction with `curvature.tangent(x) = duplicate(dx)`. For group fields [the projected force variation](geometryfunctors.md#differentiating-the-force) also differentiates the factor that converts an ambient gradient to an algebra element.

First-order field rules alone do not determine a callable second-order rule in this implementation. For field jets or mixed directions, supply an overload taking the corresponding `JetFunctor[N]` or `MixedFunctor` as its first argument. The [higher-derivative tests](../tests/smooth/thigherfunctors.nim) include the full field action, scalar series and independent directions.
