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

Construct a functor with `newFunctor(Name)` unless the table gives additional arguments. The examples below call it `f`. A [smooth rule](qremix.md#smooth-procedures) can be written explicitly or derived from supported operations. The compiler checks the rules each transformation needs. The [test coverage table](../tests/README.md#functor-coverage) links each functor and composition to its numerical checks.

### Values and first derivatives

| Name | Call and result | Requirements and scope |
| --- | --- | --- |
| `Identity` | `f.apply op(x)` evaluates the original call once. | Any ordinary call. No derivative rule is needed. |
| `Tangent` | `f.apply op(x)` returns the value and Jv. | Forward rule. Bind directions before the call. Unseeded inputs have zero direction. |
| `Cotangent` | `f.apply op(x)` returns the value. After `f.seed(sigma)`, read `f.cotangent(x)`. | Reverse rule. Supply a seed of the output cotangent type. Keep inputs unchanged through seeding. |
| `Gradient` | `f.apply action(x)` returns the value and makes `f.wrt(x)` available. | Reverse rule and a `float64` result. The functor supplies the unit seed. |
| `Checkpoint` | `f.apply op(x)` returns the value. `f.seed(sigma)` replays the call and populates `f.cotangent(x)`. | A repeatable call with a reverse rule. The checkpoint covers the whole call. Its arguments must survive unchanged through replay. |

### Operators and higher derivatives

| Name | Call and result | Requirements and scope |
| --- | --- | --- |
| `Linearization` | `f.apply op(x, p)` returns the value and a matrix-free J. | Both derivative rules. Varies the first argument and snapshots the point. Each product recomputes a derivative. |
| `Adjoint` | `f.apply(j)` returns `adj(j)`. | The operand must provide `adj`. A `Differential` already stores the reverse action. |
| `GaussNewton` | `f.apply residual(x, p)` returns the residual and J†J. | Same rules and argument convention as `Linearization`. Each product performs a forward and an adjoint action. It omits the residual-weighted second derivative. |
| [`Hessian`](higherfunctors.md#hessian-products) | `f.apply action(x, p)` returns the first-input gradient and its differential. | Automatic for supported scalar Taylor arithmetic. Field actions require a [`HessianPass` overload](higherfunctors.md#field-actions). |
| [`Jet`](higherfunctors.md#scalar-jets) | `newFunctor(Jet, order = N)` returns a functor for the coefficients through degree N. | Positive static order, default 2. Supported `float64` arithmetic produces `Taylor[N]` automatically. A [field jet](higherfunctors.md#field-jets) needs a `JetFunctor[N]` overload that defines the result. |

### Execution and lattice operations

| Name | Call and result | Requirements and scope |
| --- | --- | --- |
| [`Batch`](executionfunctors.md#independent-inputs-and-directions) | `f.apply op(xs, p)` returns a sequence in input order. | An array or sequence of first inputs and a value-returning procedure. Calls are submitted sequentially. Trailing expressions run per item. |
| [`Precision`](executionfunctors.md#precision-of-values-and-derivatives) | `newFunctor(Precision, S)` converts the first input before selecting the overload. | Choose `H`, `S` or `D`. The procedure must accept the converted type. It controls its intermediate and result precision. |
| [`LieTangent`](geometryfunctors.md) | `f.tangent(u, x)` sets XU. `f.apply op(u)` returns the value and ambient variation. | Forward rule, tagged group field and matching algebra direction. Bind again when the point changes. |
| [`LieCotangent`](geometryfunctors.md#seeding-a-reverse-pass) | After `f.apply op(u)` and `f.seed(sigma)`, `f.cotangent(u)` returns an algebra field. | Reverse rule and tagged group input. For a group-valued output v, `f.seed(v, y)` accepts an algebra seed. |
| [`LieGradient`](geometryfunctors.md#differentiating-a-scalar-action) | `f.apply action(u)` returns the value. `f.wrt(u)` returns the positive projected gradient. | Reverse rule, tagged group input and `float64` result. Uses the real Frobenius pairing and the path exp(tX)U. |
| [`GaugeTransform`](geometryfunctors.md#lattice-operations) | `f.apply(g, psi)` transforms site vectors. `f.apply(g, u)` transforms links. | A group matrix per site and matching fundamental vectors or links. Link transformation exchanges forward neighbours on a periodic lattice. |
| [`CovariantDerivative`](geometryfunctors.md#lattice-operations) | `f.apply(u, psi, mu, spacing)` returns the forward covariant difference. | Periodic lattice, one link per axis and a fundamental vector field. The axis is zero based. Spacing must be positive and defaults to one. |

### Measurements and checks

| Name | Call and result | Requirements and scope |
| --- | --- | --- |
| [`Cost`](analysisfunctors.md#cost) | `f.apply step(y, x)` runs the call and records FLOPs and logical field traffic. | Rank-local estimates. Check `unmodeledKernels` for unsupported arithmetic or supply `modelCost`. Bytes describe the footprint of opened views. |
| [`Communication`](analysisfunctors.md#communication) | `f.apply step(y, x)` records incoming halo bytes, messages, partitions and reductions. | Rank-local counts during execution, after deduplication and projection. Each sending peer counts once per exchange. |
| [`AdjointCheck`](#checking-adjoints) | Bind directions and the output seed before `f.apply op(x)`. It returns a report with both real pairings and their errors. | Both rules and a real pairing. This tests consistency. A separate finite-difference test checks the derivative against the primal. |

`Cost` and `Communication` preserve the original return value and run the procedure, including side effects. For a procedure returning no value, write the call as a statement.

Only `Identity`, `Tangent`, `Cotangent`, `Gradient`, `Linearization`, `GaussNewton` and `Adjoint` composed with `Linearization` provide [`lift`](lifting.md). The lifted procedure has a concrete signature and takes its directions or seed as arguments.

## State and derivatives

[The smooth procedure guide](qremix.md#smooth-procedures) describes derivative rules, fixed parameters and how to extend differentiation to other types. Forward directions belong to a variable, identified by address. For fields, `forward.tangent(u) := du` copies the direction into the tangent’s own storage. Repeating the assignment reuses that storage. For scalars, use `=`. Unspecified directions are zero. Keep bound variables alive for the lifetime of their bindings.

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
let duBar {.copy.} = replay.cotangent(u)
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

The first positional argument is the independent variable. Every other argument is held fixed, even if supplied from the same variable. The operator keeps independent copies of field values and retains other parameters by their usual value semantics. Keep referenced resources such as lattice and stencil descriptions valid. Each product recomputes the requested derivative with fresh state. No Jacobian matrix is stored.

## Composition

`newFunctor(Outer, Inner)` selects a supported composition. The equivalent `compose(newFunctor(Outer), newFunctor(Inner))` also accepts configured functors.

| Outer | Inner | Output and inputs | Requirements and scope |
| --- | --- | --- | --- |
| `Tangent` | `Gradient` | Gradient and its change along `f.tangent(x)`. | Scalar Taylor arithmetic or a field `HessianPass` rule for the first argument. |
| `Tangent` | `Tangent` | Bind `tangent` and `secondTangent`. Scalars return `((value, first), (second, mixed))`. | Independent scalar directions. For fields, a `MixedFunctor` overload defines the result. |
| `Tangent` | `LieGradient` | `f.tangent(u, x)` binds an algebra direction. The result is the projected gradient and its change. | An ambient `HessianPass` rule. The [projection derivative](geometryfunctors.md#differentiating-the-force) includes the moving U† factor. |
| `Adjoint` | `Linearization` | Value and J†, mapping an output seed to the first input’s cotangent. | Forward and reverse rules, with the same snapshot semantics as `Linearization`. |
| `Batch` | `Tangent` | `f.apply op(x, directions, p)` returns a sequence of value and Jv pairs. | One forward evaluation per direction at the same first input. Each uses fresh tangent state. |
| `Checkpoint` | `Cotangent` | Record a call, then supply its output seed. | Same call-level replay and lifetime requirements as `Checkpoint`. |
| `Precision` | `Linearization` | `newFunctor(Precision, Linearization, S)` gives the value and J at the converted point. | Both rules for the converted overload. Input rounding lies outside the differentiated operation. |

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
test.tangent(u) := t
test.seed(sigma)
let report = test.apply hisq(u, staples)
assert report.passes(rtol = 1.0e-10, atol = 1.0e-12)
```

`lhs` is Re⟨σ, Jt⟩. `rhs` sums Re⟨J†σ, t⟩ over distinct input variables. Repeated arguments share one accumulated cotangent. The check copies the output seed and evaluates both rules. `absoluteError` is the absolute difference and `relativeError` divides it by the larger absolute pairing, with zero for two zeros. Either tolerance can satisfy `passes`. This tests consistency between the two rules. The [HISQ test](../tests/smooth/thisq.nim) also uses finite differences to check the action derivatives independently.

The [operator and checkpoint tests](../tests/smooth/tfunctors.nim) include an intentionally incorrect reverse rule.
