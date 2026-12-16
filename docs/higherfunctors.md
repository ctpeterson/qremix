<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License. See LICENSE. -->

# Taylor series and second derivatives

## Scalar jets

`newFunctor(Jet, order = N)` evaluates a directional Taylor expansion. QrEmiX propagates the coefficients automatically for supported scalar arithmetic. A procedure with a field as its first input needs a [field jet rule](#field-jets).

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

Automatic expansion requires a concrete smooth procedure with a `float64` first input and result. The compiler creates a lazy overload with series arguments for the active `float64` parameters. It evaluates the primal body on `Taylor[N]` inputs. An argument marked `{.fixed.}` supplies just its constant term. Arithmetic includes addition, subtraction, multiplication and division by a series with nonzero constant term. A called operation must also accept series arguments. For instance, multiplication uses convolution, so a product of two cubics needs no special derivative rule. No finite-difference step is involved.

## Field jets

A field jet uses the overload of the original procedure that takes `var JetFunctor[N]` first. The overload defines the coefficient storage and which orders it supports. For a pointwise square `slope(x)`, a second-order rule can return three independent fields.

```nim
type Scalar = Field[Real[D]]

proc squareSeries(x, dx: Scalar): array[3, Scalar] =
  result = [x.newLike(), x.newLike(), x.newLike()]
  within Accelerator:
    result[0] = x*x
    result[1] = 2.0*x*dx
    result[2] = dx*dx

template slope(jet: var JetFunctor[2]; x: Scalar): untyped {.untyped.} =
  squareSeries(x, jet.tangent(x))
```

The template looks up the direction using the original variable’s address. Given two fields `x` and `dx` on the same lattice, evaluate the rule with

```nim
var jet = newFunctor(Jet, order = 2)
jet.tangent(x) := dx
let series = jet.apply slope(x)
```

At a site with x = 3 and dx = 2, the three coefficients are 9, 12 and 4. The second derivative is 2! × 4 = 8. This overload handles order two only. First-order tangent and cotangent rules alone do not supply field jets.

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

For the scalar example above, x is 2. The two directions use independent bindings. The result has the form `((value, first), (second, mixed))`. Here it is `((20, 20), (4, 4))`. Internally `Taylor[N]` represents a(t) + s b(t), dropping terms in s² and powers of t above N. The coefficient of st gives the mixed derivative.

For fields, define an overload with `var MixedFunctor` first. It can return just the mixed term if that is all the caller needs. The [field test](../tests/smooth/thigherfunctors.nim) evaluates the pointwise square with directions 2 and 3, and checks the mixed term 2 × 2 × 3 = 12 on every site.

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
proc potential(
  pass: HessianPass; x: Scalar
): (Scalar, Differential[Scalar, Scalar]) =
  newFunctor(Linearization).apply slope(x)
```

Both `Hessian` and `Tangent` of `Gradient` use this rule. The operator acts on the first field, so bind its direction with `curvature.tangent(x) := dx`. For group fields [the projected force variation](geometryfunctors.md#differentiating-the-force) also differentiates the factor that converts an ambient gradient to an algebra element.

The [higher-derivative tests](../tests/smooth/thigherfunctors.nim) include the full field action, scalar and field series, and independent directions.
