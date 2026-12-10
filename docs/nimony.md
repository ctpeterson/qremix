<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Lattice fields in Nimony

Much of the design described here comes from the Grid library. [Attribution](../ATTRIBUTION.md) lists what QrEmiX takes from Grid and QEX.

## Geometry and tensors

Pass the global periodic extents to `newLattice(dimensions, mpi = rankGrid, simd = laneGrid)`. Either grid can be omitted. The process grid has one factor per dimension and its product must match the communicator size. MPI Cartesian rank numbering varies fastest in the last dimension. Local coordinates, outer sites and SIMD lanes vary fastest in dimension zero. The default logical SIMD width is four across all precisions. Set it for the build with `--define RemixLanes=8`, for example. The SIMD factors must divide the local extents and multiply to that width. The descriptor supports one through eight dimensions.

`Real[H]`, `Real[S]` and `Real[D]` store half, single and double precision. `Complex[P]` stores two components at the chosen precision. The same `Vector[T,N]` and `Matrix[T,N]` value types work in kernels and in field constructors. Omitting `N` uses `nc`, whose default is three. Set `--define nc=5` at build time to change it. Unlabelled matrix multiplication contracts the outermost axis. Scalar addition to a matrix adds the scalar along its diagonal. `lattice.DiracFermion()` and `lattice.HalfFermion()` allocate double-complex fields with four or two spin components and `nc` colors. An explicit `lattice.newField(SpinorSite[S,4])` selects single precision. Use `applyAt(a, v, 1)` for contraction along the inner axis of nested vectors. `tensorProduct(a, b)` puts the left operand’s indices on the outside.

`lattice.newField(T)` uses packed AoSoA storage. `lattice.newField(T, layout = Lexicographic)` stores local scalar sites in lexicographic order. Explicit conversion is available through `convertLayout`. Each field retains its mathematical domain. Two independent lattice constructions have separate identities even if the extents match.

## Kernels and field expressions

`within Host` runs site loops on OpenMP. On accelerator builds, `within Accelerator` queues kernels on the rank's selected device. CPU builds run this context on OpenMP as well. Closing a context waits for its pending operations. An ordinary numerical procedure called from a kernel can call device-compatible helpers across module boundaries. A separate procedure that acquires views or launches work establishes its own lexical context.

| View | Contract |
| --- | --- |
| `Read` | Read initialized data. Multiple readers can share a field. |
| `Write` | Read or update initialized data. Untouched values are preserved. |
| `WriteDiscard` | Initialize or replace all values. Every component must be written before a subsequent read. |

Views keep their storage alive through completion. Host view and site-proxy access checks the lifetime of the context. Overlapping independent read and write views are rejected. Use a fresh block when switching from explicit view access to a whole-field operation on the same field.

Use `parallel for n in lattice.sites(Dense)` for one numerical operation per local scalar site. `globalCoords(n, parity)` gives physical coordinates. `sites(Packed)` supplies an outer-site word on CPU and its individual lanes on GPU. This makes lane-wise arithmetic portable across targets. Packed AoSoA and lexicographic fields both support `Dense`, and one loop can use both: `view[n]` is the scalar site, and components can be read or written as `view[n][spin][row, col]`. If every captured view is packed, a parallel `Dense` loop visits an outer site's lanes together. `Packed` requires packed fields and vectorizes lane-wise arithmetic on CPUs.

Inside a context, expressions such as `y = a*x + y` lower to the same site-loop machinery as explicit kernels. Unary negation, conjugation, matrix adjoint and trace can also participate in a fused expression, for example `t = trace(adj(a)*a)`. A typed compiler plugin recognizes QrEmiX arithmetic, acquires deduplicated views and handles an in-place destination. Function calls with side effects and completed shifts retain ordinary evaluation order. Sums, inner products and squared norms reduce across the job. `sliceSum(field, axis)` returns one sum for each global plane perpendicular to that axis.

## Parity and neighbours

`full.newCheckerboardLattice(mask = mask, checkerDim = d)` halves the specified masked dimension. The default mask covers all dimensions. Select a half-field's `Even` or `Odd` tag before opening a view, or initialize it with `pickCheckerboard(parity, half, fullField)`. To write its sites back, use `setCheckerboard(fullField, half)` on an initialized full field. Physical parity comes from global masked coordinates, including the rank origin.

`Cshift(f, mu, d)` returns a completed field with `result(x) = f(x + d*unit(mu))`, including periodic wraparound. A reusable plan stores the coordinate routes for a finite set of displacements. Each preparation refreshes its data and holds a read lease on the source.

```nim
let plan = newNeighbourPlan(lattice, [[1,0], [-1,0]])
let forward = plan.point(0)
within Accelerator:
  let next = plan.prepare(x, forward)
  var resultView = y.view(WriteDiscard)
  parallel for n in lattice.sites(Dense):
    resultView[n] = next[n]
```

The projected form `plan.prepare(x, point, WireType, project)` calls `project(site, pointOrdinal)` before exchange. Local neighbours and remote neighbours have the same projected type. A prepared point currently materializes a local snapshot. Multiple uses of the plan reuse routing metadata and exchange the current field values.

## MPI and devices

Call `remixInit()` on the process's main thread before using the lattice or communication API. Call `remixFinalize()` after the final communication operation. An application that initializes MPI itself must request at least `MPI_THREAD_FUNNELED`. The QrEmiX job communicator is duplicated from the world communicator. `MPI_Comm_split_type` discovers ranks on each physical node. The node rank selects a local device by default. `REMIX_DEVICE` overrides its index.

On a node, host halos can go through MPI shared windows. CUDA and HIP try device IPC for capable peers. The hardware and driver select the physical interconnect, including NVLink where available. Other local device transfers stage through shared memory. Off-node halos use nonblocking sends and receives on the job communicator. A GPU-aware MPI implementation can exchange device buffers directly. The local-copy pass and halo operations complete before the result is returned.

| Runtime setting | Effect |
| --- | --- |
| `REMIX_LOCAL_TRANSPORT=auto` | Select available device IPC or shared-memory transport for on-node peers. |
| `REMIX_LOCAL_TRANSPORT=shared` | Use shared windows for on-node traffic, including staged device transfers. |
| `REMIX_LOCAL_TRANSPORT=mpi` | Route on-node traffic through the global MPI path. |
| `REMIX_GPU_AWARE_MPI=auto` | Query supported vendor MPI capabilities. |
| `REMIX_GPU_AWARE_MPI=0` | Stage MPI traffic through host buffers. |
| `REMIX_GPU_AWARE_MPI=1` | Use device MPI buffers on supported backends. Requires a GPU-aware MPI installation. |
| `REMIX_CHECK_COLLECTIVES=1` | Check that ranks entering QrEmiX collectives submit the same operation and arguments. |

Call collective operations in the same order on every rank. `nimble transport` runs coordinate, route-counter, and communicator-lifetime checks. The suite has passed on one host with OpenMP, HIP and SYCL. The HIP IPC check (`python3 tests/nimony/test_transport.py --backend hip --arch gfx1201 --require-ipc`) used two ranks on one AMD GPU. A four-process fixture creates two shared domains on that host to test a stencil that crosses both kinds of boundary. The CUDA path has been compiled for `sm_80`. Physical multi-node communication, inter-GPU NVLink and GPU-aware MPI require verification on a suitably equipped cluster.

## Algorithms and data

`newShiftedLaplacian(lattice, massSquared)` creates the periodic positive-mass nearest-neighbour operator. `conjugateGradient(op, x, b)` accepts an application-defined `apply(op, dst, src, target)`. It returns the iteration count, convergence status and squared residual, and verifies convergence with a fresh operator application. `readField` and `writeField` use MPI-IO for scalar real channels on full lattices. The on-disk array uses C order with the last lattice axis varying fastest. The manifest interface supports float32/float64 channels and uint8 masks. Counter-based Philox and Threefry streams and legacy MILC and MRG32k3a streams can use the global site number as a decomposition-independent subsequence.

## Compiler and runtime boundaries

Field arithmetic lives in `src/qremix/field/expressions.nim`. Assignment and view preparation live in `src/qremix/field/fieldexpressions.nim`, which the execution module includes so generated kernel code can use the same view operations. The package entry point is `src/qremix.nim`. Applications can use `import qremix` or import individual modules such as `qremix/field/expressions`, `qremix/backend/execution`, and `qremix/comms/communicator`.

The statement pass in `src/qremix/compiler/remixstatements.nim` selects candidate assignments and initializers. The typed pass in `src/qremix/compiler/pointwise.nim` recognizes resolved QrEmiX operations, tracks repeated operands, and emits an ordinary site loop. The same outliner processes that loop and a handwritten `parallel for`. It validates captured views and binds the induction variable to the selected lattice domain.

For accelerators, `src/qremix/compiler/deviceclosure.nim` walks Nimony's lowered symbol graph from the outlined kernel entry points. The link driver, `src/qremix/compiler/remixlink.nim`, emits one device translation unit with the required private procedures and data. The C++ runtime owns streams, storage and MPI operations. Nimony compiles tensor arithmetic, application kernels, stencil declarations and solver iteration. The compiler plugins use the Nimony plugin interface. A kernel can capture ordinary numerical values and use directly called numerical routines. Indirect calls, recursion, managed captures and unapproved host FFI are diagnosed during compilation.

The public numerical checks can be rerun with `nimble grid`. In the geometry case, Grid's full-field shifts supply the reference for the QrEmiX composed checkerboard shifts. Grid's red-black scatter routine aborts for an odd displacement on an axis split across both SIMD and MPI at the pinned revision. The projected-spinor case applies Grid's spin projectors after shifting a full field, then compares those outputs with QrEmiX’s reduced payloads projected before exchange.

## Performance measurements

The repository includes matched CPU benchmarks with executable sources and raw timings. On the test machine, the four-worker 48⁴ double-precision AXPY reached 18.55 logical GB/s in QrEmiX and 16.76 GB/s in Grid. The single-worker 4⁴ double-complex 3×3 matrix product took 8.40 ns/site in QrEmiX and 4.85 ns/site in Grid. The matrix outliner can write directly into a distinct output field. Aliased products preserve their inputs with a temporary. [AXPY conditions and timings](../benchmarks/axpy/README.md) · [Matrix multiplication conditions and timings](../benchmarks/matmul/README.md)
