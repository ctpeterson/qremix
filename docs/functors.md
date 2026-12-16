<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License. See LICENSE. -->

# Named functors

Import `qremix` and select a transformation with `newFunctor`. Use `apply` to evaluate one call. Use [`lift`](lifting.md) to get a typed procedure that takes directions or seeds explicitly. The compiler specializes a lift for a concrete, uniquely named procedure.

```nim
proc cube(x: float64): float64 {.smooth.} =
  result = x*x*x

var
  x = 2.0
  forward = newFunctor(Tangent)
forward.tangent(x) = 3.0
let
  (value, derivative) = forward.apply cube(x)
  dCube = forward.lift(cube)
  (v, dv) = dCube(2.0, 3.0)
```

Both pairs are `(8.0, 36.0)`. The lift has no dependency on `forward`'s stored direction. It can be passed to another procedure. For a field and a fixed stencil, `forward.lift(hisq)` produces a procedure taking `u, du, staples`.

## Selecting a transformation

| Name | What the call provides |
| --- | --- |
| `Identity` | The ordinary return value |
| `Tangent` | The value and its derivative along the supplied tangents |
| `Cotangent` | The value and a recording for a subsequent output seed |
| `Gradient` | A real scalar value with the gradient available through `wrt` |
| `Linearization` | The value and the Jacobian in the first input |
| `Adjoint` | The adjoint of an operator |
| `GaussNewton` | The value and the normal operator J†J |
| [`Hessian`](higherfunctors.md) | The gradient and its differential in the first input |
| [`Jet`](higherfunctors.md) | Coefficients of a directional Taylor series through the requested order |
| [`Batch`](executionfunctors.md) | A sequence of results for independent first inputs |
| [`Precision`](executionfunctors.md) | A call specialized on a converted first input |
| `Checkpoint` | The value and a reverse pass recomputed at seed time |
| [`LieTangent`, `LieCotangent`, `LieGradient`](geometryfunctors.md) | Algebra directions and pullbacks for tagged group fields |
| [`GaugeTransform`, `CovariantDerivative`](geometryfunctors.md) | Site and link transformations and the forward covariant difference |
| [`Cost`](analysisfunctors.md) | Modeled arithmetic, unmodeled kernel count and logical field traffic |
| [`Communication`](analysisfunctors.md) | Halo payloads, incoming messages, partitions and reduction counts |
| `AdjointCheck` | A comparison of the real pairings from both derivative rules |

## State and derivatives

[The smooth procedure guide](qremix.md#smooth-procedures) describes derivative rules, fixed parameters and how to extend differentiation to other types. Forward directions belong to a variable, identified by address. Bind a field with `forward.tangent(u) = duplicate(du)` to preserve the original direction. Unspecified directions are zero. Keep bound variables alive for the lifetime of their bindings.

```nim
var gradient = newFunctor(Gradient)
let energy = gradient.apply gaugeAction(u, beta)
within Accelerator:
  p -= dt*gradient.wrt(u)
```

For a `float64` objective this is equivalent to recording with `Cotangent`, seeding once with `1.0` and reading `cotangent(u)`. Both provide the ambient gradient. [LieGradient](geometryfunctors.md) projects it into the algebra for the variation exp(tX)U. A new reverse call replaces the previous recording. Duplicate a field result to keep it after the next call.

For a repeatable operation, `Checkpoint` defers construction of the reverse tape until the seed arrives.

```nim
var replay = newFunctor(Checkpoint, Cotangent)
let v = replay.apply hisq(u, staples)
replay.seed(sigma)
let duBar = duplicate(replay.cotangent(u))
```

The checkpoint covers one call. It retains argument references and cotangent slots between the two passes. It runs the primal once, then reconstructs and consumes the reverse recording on `seed`. This shortens the lifetime of intermediates. The reverse pass still needs its working memory. Keep inputs alive and unchanged until seeding. Random draws, side effects and collective operations would also repeat, so use replay only when the second execution is valid on every rank.

## Matrix-free operators

```nim
let
  linearize = newFunctor(Linearization)
  (v, j) = linearize.apply hisq(u, staples)
  dv = j.apply(du)
  duBar = adj(j).apply(sigma)
  normalProduct = normal(j).apply(du)
```

`Differential[A, B]` stores two typed actions. Under the real pairing, `adj(j)` exchanges them. `normal(j)` applies J followed by J†. For matching field types, `j.apply(dst, src)` satisfies the solver's `FieldOperator` interface. Operator objects use the method spelling `j.apply(du)` on the supported Nimony compiler.

The first positional argument is the independent variable. Every other argument is held fixed, even if supplied from the same variable. The operator snapshots field values with `duplicate` and retains other parameters by their usual value semantics. Keep referenced resources such as lattice and stencil descriptions valid. Each product recomputes the requested derivative with fresh state. No Jacobian matrix is stored.

## Composition

`newFunctor(Outer, Inner)` selects a supported composition. The equivalent `compose(newFunctor(Outer), newFunctor(Inner))` also accepts configured functors.

| Outer | Inner | Application |
| --- | --- | --- |
| `Tangent` | `Gradient` | Gradient and Hessian-vector product |
| `Tangent` | `Tangent` | Independent directions and a mixed second derivative |
| `Tangent` | `LieGradient` | Projected force and its variation, including the moving group factor |
| `Adjoint` | `Linearization` | Value and adjoint derivative |
| `Batch` | `Tangent` | Many directions at one point |
| `Checkpoint` | `Cotangent` | Replay on the reverse pass |
| `Precision` | `Linearization` | Derivative at a converted point, e.g. `newFunctor(Precision, Linearization, S)` |

[Higher derivatives](higherfunctors.md) use truncated series for supported smooth scalar arithmetic. A field action needs a `HessianPass` rule that supplies its gradient and the derivative of that gradient. The rule can linearize a smooth gradient procedure.

## Adding a named transformation

Names are types. Overload `newFunctor` on a `typedesc` and `apply` on the returned type. For example, a scalar observation can keep the change from the previous measurement.

```nim
type
  Change = object
  ChangeFunctor = object
    previous: float64

proc newFunctor(kind: typedesc[Change]; initial: float64): ChangeFunctor =
  ChangeFunctor(previous: initial)

proc apply(f: var ChangeFunctor; value: float64): float64 =
  result = value - f.previous
  f.previous = value

var change = newFunctor(Change, 0.0)
let delta = change.apply cube(2.0)
```

An ordinary `proc` sees the evaluated value. Use an untyped template when the transformation needs the original call, for example to place a measurement around execution. Compositions have their own `compose` overloads. A new pair needs an explicit definition of how its inputs and outputs fit together.

## Checking adjoints

```nim
var test = newFunctor(AdjointCheck)
test.tangent(u) = duplicate(t)
test.seed(sigma)
let report = test.apply hisq(u, staples)
assert report.passes(rtol = 1.0e-10, atol = 1.0e-12)
```

`lhs` is Re⟨σ, Jt⟩. `rhs` sums Re⟨J†σ, t⟩ over distinct input variables. Repeated arguments share one accumulated cotangent. The check copies the output seed and evaluates both rules. `absoluteError` is the absolute difference and `relativeError` divides it by the larger absolute pairing, with zero for two zeros. Either tolerance can satisfy `passes`. This tests consistency between the two rules. The [HISQ test](../tests/smooth/thisq.nim) also uses finite differences to check the action derivatives independently.

The [operator and checkpoint tests](../tests/smooth/tfunctors.nim) include an intentionally incorrect reverse rule. The older `newTangentFunctor()`, `newCotangentFunctor()` and `run` spellings remain available for existing programs.
