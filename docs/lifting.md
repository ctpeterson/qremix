<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License. See LICENSE. -->

# Lifting a procedure

Use `apply` for a call and `lift` for a procedure you want to keep. A lifted procedure takes its directions or seed explicitly. Each invocation is independent, even when two invocations use the same field variables.

```nim
proc product(x, y: float64; scale {.fixed.}: float64): float64 {.smooth.} =
  result = scale*x*y

let
  forward = newFunctor(Tangent)
  derivative = forward.lift(product)
  (value, along) = derivative(2.0, 5.0, 3.0, 7.0, 2.0)
```

Here `value` is 12 and `along` is 58. The arguments are `x, dx, y, dy, scale`. The last argument has no direction because it is fixed. An argument whose type does not differentiate also keeps its original position without a direction. For example, the tangent lift of `hisq(u, staples)` takes `u, du, staples`.

The compiler builds a typed procedure for the requested transformation. You can pass it to a procedure that takes a matching `proc` parameter. The lifted procedure captures no functor state. For a call on a procedure with differentiable arguments `x` and `y` and a fixed argument `s`, the callable signatures are

| Functor | Arguments | Result |
| --- | --- | --- |
| `Identity` | `x, y, s` | value |
| `Tangent` | `x, dx, y, dy, s` | (value, directional derivative) |
| `Cotangent` | `x, y, s, sigma` | (value, cotangent of x, cotangent of y) |
| `Gradient` | `x, y, s` | (real scalar value, gradient in x, gradient in y) |
| `Linearization` | `x, y, s` | (value, Jacobian in x) |
| `GaussNewton` | `x, y, s` | (value, normal operator in x) |
| `Adjoint` composed with `Linearization` | `x, y, s` | (value, adjoint Jacobian in x) |

`Cotangent` applies the supplied seed before returning. The argument cotangents in the tuple belong to the caller. `Gradient` uses the real unit seed. Tangents and cotangents of group-valued fields use general matrices, just as in [smooth procedures](qremix.md#smooth-procedures).

Use a simple procedure name with a concrete signature and the required smooth rules. For a generic or overloaded operation, define a smooth procedure with the desired argument types and a distinct name. Identity also accepts an ordinary procedure.

[Callable tests](../tests/smooth/tlifting.nim)
