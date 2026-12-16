<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# QrEmiX API reference

`import qremix` provides the public API. [Package entry point](../src/qremix.nim)

| Task | API | Details |
| --- | --- | --- |
| Start or inspect a job | `remix.init()`, `remix.finalize()`, `remix.worldSize`, `remix.worldRank`, `print` | [MPI and devices](qremix.md#mpi-and-devices) |
| Read program options | `Parameters`, `parseArguments`, `getParam`, `letParam`, `letXml` | [Parameter examples](../tests/base/tparams.nim) |
| Allocate fields | `newLattice(extents, mpi = rankGrid, simd = laneGrid)`, `lattice.newField(T)`, `field.newLike()` | [Geometry and site types](qremix.md#geometry-and-tensors) |
| Compute or copy | Use `=` for field expressions, `y := x` to copy values, and `{.copy.}` on a `var` or `let` for independent storage. | [Field expressions and copies](qremix.md#field-expressions) |
| Access sites | `within Host` or `within Accelerator`, with `field.view(Read)`, `Write`, or `WriteDiscard` | [View contracts](qremix.md#views) |
| Run a kernel or reduction | `parallel for`, `total.reduce for`, `norm2`, `innerProduct`, `sliceSum` | [Loop modes and results](qremix.md#loops-over-sites) |
| Write a procedure that kernels call | `{.acceleratorInline.}` | [Loops over sites](qremix.md#loops-over-sites) |
| Read sites in a helper | `FieldView[T, Read]`, `StencilView[Pattern]`, `Site` | [Checked helpers](qremix.md#checked-helpers) |
| Write a generic solver | `LinearField`, `FieldOperator[F]`, `apply(op, dest, src)` | [Checked helpers](qremix.md#checked-helpers) |
| Choose values site by site | Comparisons of fields, `if` and `case` on fields or masks, `lattice.coordinate(axis)` | [Choosing values site by site](qremix.md#choosing-values-site-by-site) |
| Use coarse or five-dimensional lattices | `lattice.extend(n)`, `lattice.coarsen(size)`, `n -> coarse`, `fine.sites(x)`, `x.unpack()`, `blocks.reduce(coarse) for`, `blockSum`, `blockInnerProduct`, `blockNorm2`, `blockProject`, `blockPromote` | [Lattices of a family](qremix.md#lattices-of-a-family) |
| Project neighbours | `let half = field.exchange(SpinProject)`, `half.view(Read)`, `projectionKey`, `project` | [Projected exchanges](qremix.md#projected-exchanges) |
| Shift fields | `newStencil`, `sequester Halo(stencil)`, `field.exchange()`, `field.refresh()`, `Cshift` | [Stencils and checkerboards](qremix.md#parity-and-neighbours) |
| Differentiate | `{.smooth.}`, `newFunctor(Tangent)`, `newFunctor(Cotangent)` | [Forward and reverse rules](qremix.md#smooth-procedures) |
| Transform a call or procedure | `newFunctor`, `apply`, `lift`, `compose` | [Inputs, results and required rules](functors.md#selecting-a-transformation) |
| Apply matrix-free derivatives | `Linearization`, `Adjoint`, `GaussNewton` | [Operator products](functors.md#matrix-free-operators) |
| Evaluate higher derivatives | `Jet`, `Hessian`, `newFunctor(Tangent, Gradient)`, `newFunctor(Tangent, Tangent)` | [Scalar and field rules](higherfunctors.md) |
| Change how a call runs | `Batch`, `Precision`, `Checkpoint` | [Inputs and precision](executionfunctors.md), [reverse replay](functors.md#state-and-derivatives) |
| Work with group fields | `LieTangent`, `LieCotangent`, `LieGradient`, `GaugeTransform`, `CovariantDerivative` | [Group conventions](geometryfunctors.md) |
| Measure or verify a call | `Cost`, `Communication`, `AdjointCheck` | [Measurements and checks](functors.md#measurements-and-checks) |
| Sample random values | `siteStream` for a global site, `newRNGField` for persistent streams, `rng.uniform(field)`, `rng.gaussian(field)` | [Engines and seeding](qremix.md#random-numbers) |
| Read or write fields | `sequester IO[Read](path)`, `sequester IO[Write](path)`, `field.read()`, `field.write()` | [File formats and checkpoints](qremix.md#files) |
| Compute with site matrices | `exp`, `log`, `lieAlgebraProjection`, `lieGroupProjection`, `inverse`, `determinant`, `polar`, `eigenvalues`, on site matrices in kernels and on fields | [Site linear algebra](qremix.md#site-linear-algebra) |
