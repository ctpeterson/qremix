<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License. See LICENSE. -->

# Batching and working precision

`Batch` and `Precision` change the first positional argument of a procedure call before the compiler selects an overload. The remaining arguments pass through unchanged. Both are available through `import qremix`.

## Independent inputs and directions

```nim
proc square(x: float64): float64 {.smooth.} = result = x*x

let
  xs = [1.0, 2.0, -3.0]
  batch = newFunctor(Batch)
  values = batch.apply square(xs)
  forward = newFunctor(Batch, Tangent)
  pairs = forward.apply square(4.0, xs)
```

The first call returns the sequence `@[1.0, 4.0, 9.0]`. The second uses each element of `xs` as a tangent at the same point. It returns `@[(16.0, 8.0), (16.0, 16.0), (16.0, -24.0)]`. An empty array or sequence yields an empty result. The procedure must return a value.

For a [smooth procedure](qremix.md#smooth-procedures) on fields, write `forward.apply smear(u, directions, staples)`. Each element of `directions` has the tangent type of `u`. Each call evaluates `smear(u, staples)` with fresh differentiation state and a copy of that direction. The equivalent construction `compose(batch, newFunctor(Tangent))` also takes directions from the call.

The host submits calls in input order. Each call uses the procedure's normal accelerator and MPI execution. All participating ranks must agree on the batch size and collective order. The collection expression is evaluated once. Trailing expressions such as `makeStaples()` are evaluated for each item, so bind shared inputs before `apply` to reuse them.

## Precision of values and derivatives

```nim
proc scaledValue(x: float32; scale: int): float32 = x*float32(scale)

let
  single = newFunctor(Precision, S)
  product = single.apply scaledValue(16777217.0, 7)
  wide = newFunctor(Precision, Linearization, D)
  (value, j) = wide.apply square(2.0'f32)
  slope = j.apply(2.0)
```

The first call rounds the input to `16777216.0'f32` before multiplication. The second converts the point to double precision, then constructs the differential of `square` at that point. Here `value` is `4.0` and `slope` is `8.0`.

Use `H`, `S` or `D` to select the input precision. Conversion accepts floating-point scalars, `Real`, `Complex`, nested vectors and matrices, and fields of those tensor types. It retains dimensions and group tags. Converting a field allocates separate storage on the same lattice with the original field layout and parity. The procedure needs an overload or generic implementation for the converted type. It still chooses its intermediate and result types, including any wider reduction accumulators.

For example, given a double-precision field `u` and a procedure with single-precision tangent and cotangent rules, use

```nim
let
  linear = compose(single, newFunctor(Linearization))
  (v, op) = linear.apply smear(u, staples)
  dv = op.apply(du)
  duBar = adj(op).apply(dvBar)
```

The derivative is taken **at the converted point**. Its domain and range follow the selected procedure's tangent types, so pass matching directions and seeds. Rounding the original input is outside the differentiated procedure.

The [execution functor test](../tests/smooth/texecutionfunctors.nim) covers scalar and field batches, nested tensor conversion, and the forward and adjoint products on a checkerboard field.
