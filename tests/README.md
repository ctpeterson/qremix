<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Tests

See [continuous integration](../docs/ci.md) for suite membership, local reproduction and the rules for adding or combining tests.

`nimble test` runs the `t*.nim` programs in each test area with one or more MPI ranks. Set `BACKEND` and `RANKS` to select an execution target and rank count. On a device it repeats the programs with `REMIX_DEVICE_MEMORY=0`, which moves every field back to the host when its context closes. The suite also exercises eager arithmetic, compiler and runtime rejection cases, rebuilding after an edit, and alternative SIMD and tensor widths.

The test directories follow the corresponding library modules. For stencil declarations, begin with the [3D stencil construction test](comms/tstencilconstruction.nim). The [halo lifetime test](comms/tstencil.nim) covers multi-field exchange, refresh, and chains of asynchronous stencil kernels, including reuse of an intermediate on a different rank.

The [axial halo test](comms/fixtures/axialhalos.nim) in [tneighbours](comms/tneighbours.nim) checks every shifted value and counts the distinct remote sites independently to verify the received bytes. It covers long periodic hops, checkerboard masks, SIMD layouts and the fallback for diagonals. The four-rank `nimble transport` run exercises hops beyond the next rank and a two-dimensional rank grid.

The [neighbour test](comms/tneighbours.nim) also counts projected bytes for overlapping hops that share a projection and for periodic aliases that select different projections. It checks full and projected reads together after refresh. The [checked helper test](backend/tsitehelpers.nim) exercises projected reads by name and ordinal under `Async`. The [spinor comparison](grid/projected.nim) checks two directions against Grid.

The [reduction loop test](field/treduceloops.nim) covers `total.reduce for`, extrema, tuple results, writes, stencils and checkerboards.

The [smooth procedure test](smooth/thisq.nim) differentiates a pseudofermion on HISQ links, without the Naik term, and the Lüscher–Weisz gauge action. Their [smooth procedures](smooth/hisq.nim) set tangents and cotangents, or have them derived. Forward and reverse functors must agree with each other, and with finite differences along U → exp(εX) U. The implementation includes a [compiler plugin](../src/qremix/compiler/smoothing.nim) and a [runtime](../src/qremix/field/smooth.nim).

`nimble test` checks file headers and Nimony formatting. It also verifies QEX notices and the design credits for Grid, QUDA and PETSc. Run `python3 tests/check-source.py` to check these on their own.

`nimble transport` runs explicit shared-memory, MPI and mixed-route exchange checks. `nimble grid` builds independent C++ Grid programs and compares their per-component results with the Nimony implementation.

## Functor coverage

The [functor reference](../docs/functors.md#selecting-a-transformation) describes the supported inputs and the rules each functor needs. These programs run in the core suite. The communication program also runs in the second MPI suite.

| Test | Functors and compositions | Numerical checks |
| --- | --- | --- |
| [First derivatives](smooth/tsmooth.nim) and [type parameters](smooth/ttypes.nim) | `Tangent`, `Cotangent` | Compare forward slopes, seeded pullbacks and finite differences for explicit and derived rules. Check the effect of different fixed type arguments. |
| [Calls and operators](smooth/tfunctors.nim) | `Identity`, `Gradient`, `Linearization`, `Adjoint`, `Adjoint` of `Linearization`, `GaussNewton` | Compare values and products with analytic derivatives. A field-to-scalar map distinguishes J from J†. Change the input after construction, then apply the saved field operator through the solver interface. |
| [Replay and pairing](smooth/tfunctors.nim) | `Checkpoint`, `Checkpoint` of `Cotangent`, `AdjointCheck` | Count replayed calls, reuse the checkpoint across output types, check repeated input variables and argument evaluation, and reject an incorrect reverse rule and NaN pairing. |
| [Lifted procedures](smooth/tlifting.nim) | All seven supported lifts | Pass a lifted derivative as a procedure argument, repeat calls with new directions, and compare scalar values, field results and seeded pullbacks. |
| [Higher derivatives](smooth/thigherfunctors.nim) | `Jet`, `Hessian`, `Tangent` of `Gradient`, `Tangent` of `Tangent` | Compare fourth-order scalar series with polynomial and reciprocal coefficients. Check the explicit second-order field jet, mixed directions and Hessian products site by site. |
| [Execution](smooth/texecutionfunctors.nim) | `Batch`, `Batch` of `Tangent`, `Precision`, `Precision` of `Linearization` | Verify empty and ordered batches, rounding, tensor conversion, checkerboard layout and forward and adjoint products at converted precision. |
| [Geometry](smooth/tgeometryfunctors.nim) | `LieTangent`, `LieCotangent`, `LieGradient`, `Tangent` of `LieGradient`, `GaugeTransform`, `CovariantDerivative` | Check SU(2) derivatives and projected force changes against centered differences, algebra seeds for group results, norm preservation, spacing and gauge covariance. |
| [Analysis](comms/tanalysisfunctors.nim) | `Cost`, `Communication` | Compare FLOPs and view traffic with explicit counts. Exercise unknown and custom models. Match projected and full halo bytes to transport counters and verify incoming messages, partitions and reductions. |
| [HISQ](smooth/thisq.nim) | `AdjointCheck`, `Tangent`, `Gradient` | Check real pairings for both fat-link stages, unitarization and smearing. Compare the gauge action and Hamiltonian derivatives with independent finite differences. |

## Files

The [field I/O test](io/tfieldio.nim) writes and reads fields of many types in every format. `nimble test` also passes it to [check-files.py](io/check-files.py), which makes the same files in Python from the definitions of the formats, and compares the two byte for byte.

## Random number generators

`nimble test` checks exact integer sequences, skip-ahead, generator adapters and persistent per-site streams. The MT19937, RANLUX48, SITMO and MILC v7 integers can be regenerated with the C++ standard library and the Grid-HISQ headers at the revision in the attribution record. [Reference program](rng/reference/grid_engines.cpp) · [Attribution](../ATTRIBUTION.md#random-number-generators-and-statistical-tests)

`nimble crush` runs the full TestU01 SmallCrush battery on each engine and adapter, once as a scalar stream and once interleaving 32 persistent lattice sites in global order. Install TestU01 1.2.3 with its development headers, or set `TESTU01_PREFIX` to the installation prefix. Select the longer full batteries with `BATTERY=Crush nimble crush`, `BATTERY=BigCrush nimble crush`, or `BATTERY=all nimble crush`. These runs are independent of the normal deterministic test suite. [TestU01](https://github.com/umontreal-simul/TestU01-2009)

With the project’s Nimony on `PATH`, the runner accepts individual engines, modes, seeds, numbered tests and parallel jobs.

```sh
python3 tests/rng/testu01/run.py --battery Crush --engine philox --mode sites
python3 tests/rng/testu01/run.py --battery BigCrush --engine mt19937 --mode scalar --test 80
python3 tests/rng/testu01/run.py --battery SmallCrush --seed 29 --jobs 4
```

Each run writes a full report under `build/rng/testu01`. The exit status is 0 for completion with no suspect statistics, 1 for a p-value outside TestU01’s reporting interval, and 2 for a runner error. Inspect suspect statistics with the reported seed and mode. The word adapter uses equal-sized buckets and rejection to feed TestU01 32-bit words, combining consecutive draws when a generator’s native alphabet is narrower. [Word adapter](rng/testu01/words.nim) · [Battery driver](rng/testu01/battery.c)
