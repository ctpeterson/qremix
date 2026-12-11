<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Lattice fields in QrEmiX

Much of the design described here comes from the Grid library. [Attribution](../ATTRIBUTION.md) lists what QrEmiX takes from Grid and QEX.

## Geometry and tensors

Pass the global periodic extents to `newLattice(dimensions, mpi = rankGrid, simd = laneGrid)`. Either grid can be omitted. The process grid has one factor per dimension and its product must match the communicator size. MPI Cartesian rank numbering varies fastest in the last dimension. Local coordinates, outer sites and SIMD lanes vary fastest in dimension zero. The default logical SIMD width is four across all precisions. Set it for the build with `--define RemixLanes=8`, for example. The SIMD factors must divide the local extents and multiply to that width. The descriptor supports one through eight dimensions.

`Real[H]`, `Real[S]` and `Real[D]` store half, single and double precision. For a real scalar field, write `var psi = lattice.newField(Real[D])` and construct site values with `Real[D](value)`. Use `Complex[S](re, im)` for a single-precision complex value. Omitting the imaginary part sets it to zero. The same `Vector[T,N]` and `Matrix[T,N]` value types work in kernels and in field constructors. Omitting `N` uses `nc`, whose default is three. Set `--define nc=5` at build time to change it. Unlabelled matrix multiplication contracts the outermost axis. Scalar addition to a matrix adds the scalar along its diagonal. `lattice.DiracFermion()` and `lattice.HalfFermion()` allocate double-complex fields with four or two spin components and `nc` colors. An explicit `lattice.newField(SpinorSite[S,4])` selects single precision. `Lorentz[T]` is `Vector[T,4]`, a value for each direction: `lattice.newField(Lorentz[Matrix[Complex[D]]])` is a gauge field. Use `Lorentz[T,N]` in `N` dimensions. Use `applyAt(a, v, 1)` for contraction along the inner axis of nested vectors. `tensorProduct(a, b)` puts the left operand’s indices on the outside.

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

A stencil stores the geometry for reads of the form `source(x + displacement)` with periodic boundaries. Declare named entries and indexed families on the lattice. The loop keys are compile-time integers. A kernel can select among them with a runtime integer, or use a flat ordinal in declaration order.

```nim
func axial(mu, distance: int): array[2, int] =
  result = [0, 0]
  result[mu] = distance

let stencil = lattice.newStencil:
  for mu in 0..<2:
    forward[mu]: axial(mu, 1)
    backward[mu]: axial(mu, -1)

sequester Halo(stencil):
  exchange(psi)

  within Accelerator:
    let
      p = psi.view(Read)
      s = stencil.view(Read)
    var d = gradient.view(WriteDiscard)

    parallel for n in lattice.sites(Packed):
      d[n] = 0.5*(p[n -> s.forward[0]] - p[n -> s.backward[0]])

  within Accelerator:
    let
      p = psi.view(Read)
      s = stencil.view(Read)
    var d = laplacianX.view(WriteDiscard)

    parallel for n in lattice.sites(Packed):
      d[n] = p[n -> s[0]] + p[n -> s[1]] - 2.0*p[n]
```

A scalar declaration such as `east: [1, 0]` gives `s.east`. Nested loops can declare multi-key families such as `hop[mu, sign]`, including signed keys. For displacements known only at runtime, `let st = lattice.newStencil()` and `let k = st.add(delta)` give an ordinal for `s[k]`. Adding an entry after an exchange requires a fresh exchange. On a checkerboard, pass the source parity to the constructor. Each shifted read must select an entry that reaches the parity of the output field.

The [3D stencil construction test](../tests/comms/tstencilconstruction.nim) declares axial neighbors, three-link hops, and all twelve face diagonals in one block. Its packed kernel reads each diagonal as `p[n -> s.diagonal[mu, nu, a, b]]`, where `mu < nu` selects the plane and `a` and `b` select the signs.

`sequester Halo(near, far)` opens a scope for two stencils. In it, `exchange(psi, chi)` exchanges both fields for both stencils, and `near.exchange(eta)` one field for one stencil. Each field keeps its own compact halo for each stencil until the end of the scope. All entries share one packing schedule, and each remote site is requested once per peer and field. Local neighbors read directly from the source field. A packed entry selects a source word and its lane permutation. Irregular words, including ones that span a rank boundary, use a per-lane table. Opening the stencil view makes the packed route tables available at the execution location. The outliner binds each field and stencil before launching the kernel.

After writing an exchanged field, call `psi.refresh()` on every rank before its next shifted read. This refreshes all exchanges of that field in the active Halo scope, including ranks where its local data stayed current. Closing an execution context completes its kernels. Subsequent contexts can reopen the field and stencil and reuse the same halo.

`Cshift(f, mu, d)` materializes a completed field with `result(x) = f(x + d*unit(mu))`. The existing `newNeighbourPlan` and `prepare` API remains available, including `plan.prepare(x, point, WireType, project)` for projection before communication.

## MPI and devices

Begin every program with `remix.init()`, on the process's main thread, and end it with `remix.finalize()`. An application that initializes MPI itself must request at least `MPI_THREAD_FUNNELED`. The QrEmiX job communicator is duplicated from the world communicator. `MPI_Comm_split_type` discovers ranks on each physical node. The node rank selects a local device by default. `REMIX_DEVICE` overrides its index.

Importing QrEmiX exports the `remix` object, which also describes what the process runs on. After `remix.init()` it holds:

| | |
| --- | --- |
| `remix.worldRank`, `remix.worldSize` | This process and the number of processes in the job |
| `remix.nodeRank`, `remix.nodeSize` | The same on this node |
| `remix.threads` | OpenMP threads of each rank |
| `remix.backend`, `remix.arch` | The target of the build |
| `remix.device`, `remix.deviceName`, `remix.deviceRanks` | The index and name of this rank's device, and how many ranks share it |
| `remix.deviceMemory` | Memory in use on the device now |
| `remix.localTransport`, `remix.gpuAwareMpi`, `remix.checksCollectives` | The communication settings in effect, described below |
| `remix.transportBytes(route)` | Bytes received so far by `SharedMemory`, `DevicePeer` or `GlobalMpi` |

A kernel cannot read `remix`. Copy what it needs to a local variable first.

`print` is `echo` on the master rank, world rank 0. Every rank evaluates its arguments, so `print sum(x).toDouble` is safe.

Fields, halos and stencil tables move between the host and the device as views need them. When the device is full, those that have gone unused for longest move back to the host. Open views stay where they are and can exceed the limit until their context closes. Freed device memory is kept for later allocations of the same size. `deviceMemory()` reports what a rank has on its device.

On a node, host halos can go through MPI shared windows. CUDA and HIP try device IPC for capable peers. The hardware and driver select the physical interconnect, including NVLink where available. Other local device transfers stage through shared memory. Off-node halos use nonblocking sends and receives on the job communicator. A GPU-aware MPI implementation can exchange device buffers directly. The local-copy pass and halo operations complete before the result is returned.

| Runtime setting | Effect |
| --- | --- |
| `REMIX_LOCAL_TRANSPORT=auto` | Select available device IPC or shared-memory transport for on-node peers. |
| `REMIX_LOCAL_TRANSPORT=shared` | Use shared windows for on-node traffic, including staged device transfers. |
| `REMIX_LOCAL_TRANSPORT=mpi` | Route on-node traffic through the global MPI path. |
| `REMIX_GPU_AWARE_MPI=auto` | Query supported vendor MPI capabilities. |
| `REMIX_GPU_AWARE_MPI=0` | Stage MPI traffic through host buffers. |
| `REMIX_GPU_AWARE_MPI=1` | Use device MPI buffers on supported backends. Requires a GPU-aware MPI installation. |
| `REMIX_DEVICE_MEMORY=12G` | Keep at most this much on the device, in bytes or with the suffix `K`, `M` or `G`. The default is 90% of the device, divided among the ranks that share it. |
| `REMIX_CHECK_COLLECTIVES=1` | Check that ranks entering QrEmiX collectives submit the same operation and arguments. |

Call collective operations in the same order on every rank. `nimble transport` runs coordinate, route-counter, and communicator-lifetime checks. The suite has passed on one host with OpenMP and HIP. The HIP IPC check (`python3 tests/comms/test_transport.py --backend hip --arch gfx1201 --require-ipc`) used two ranks on one AMD GPU. A four-process fixture creates two shared domains on that host to test a stencil that crosses both kinds of boundary. The CUDA path has been compiled for `sm_80`. Physical multi-node communication, inter-GPU NVLink and GPU-aware MPI require verification on a suitably equipped cluster.

## Algorithms and data

`lattice.newShiftedLaplacian(massSquared)` creates the periodic positive-mass nearest-neighbour operator. `conjugateGradient(op, x, b)` accepts an application-defined `apply(op, dst, src, target)`. It returns the iteration count, convergence status and squared residual, and verifies convergence with a fresh operator application.

### Files

`sequester IO[Read](path)` and `sequester IO[Write](path)` open a file until the end of the scope. `read` and `write` take fields of any type, and reading finds out the format by itself.

```nim
sequester IO[Write]("lattice.lime"): write(u)            # SciDAC
sequester IO[Write]("lattice.nersc", NERSC): write(u)
sequester IO[Write]("psi.npy", precision = S): write(psi) # for numpy.load

sequester IO[Read]("lattice.lime"): read(u)
```

| Format | What it holds |
| --- | --- |
| `SciDAC` | Any fields, in the files of QIO, QEX and Grid. The default, unless the name ends in `.npy`. |
| `ILDG` | Four-dimensional SU(3) gauge fields, in SciDAC files with ILDG's records |
| `NERSC` | Four-dimensional gauge fields. Files without the last row of each matrix can be read. |
| `MILC` | Four-dimensional SU(3) gauge fields in single precision, MILC's version 5 |
| `OpenQCD` | Four-dimensional SU(3) gauge fields in double precision |
| `NumPy` | Any fields, as arrays `a[x, y, z, t, i, j]` |
| `Binary` | The values of any fields and nothing else. Name this format to read it. |

A field's sites can hold reals and complex numbers of every precision, integers, vectors, matrices, and objects such as the states of random number generators. Saving the field from `newRNGField` saves the generators. Reading converts between precisions, and `precision = S` or `D` selects the one to write. A gauge field is either one field of `Lorentz[Matrix[Complex[D]]]` or an array of matrix fields, and one can be read from a file of the other.

A file is the same for every number of ranks and every storage layout. Reading verifies its checksum if it has one. A new file takes the place of an old one only when it is complete. All ranks must open, read and write it together, and all raise the same error: `IOError` if the file cannot be read or written, `ValueError` if its contents are wrong.

If an error ends a scope early, its new file does not appear.

A SciDAC file can hold several records:

```nim
sequester IO[Write]("ensemble.lime", metadata = "<beta>6</beta>"):
  write(u, "<name>links</name>")
  write(rng)

sequester IO[Read]("ensemble.lime"):
  read(u)
  read(rng, 1)  # records count from 0
```

`read` and `write` use the innermost open file. Name a file first to ask what it holds, or to use it when another is open too:

```nim
let file = IO[Read]("ensemble.lime")
sequester file, IO[Write]("links.lime"):
  echo file.len, " records, ", file[0].datatype, " ", file.metadata
  file.read(u)
  write(u)
```

`IO[Update](path)` changes a file in place. `writeRegion` and `readRegion` move a rectangular region's values to and from any offset of the open file, and `writeTimeslice` and `readTimeslice` one plane and its checksum. `saveFields`, `loadFields` and `readMask` use arrays listed in a JSON manifest. Every format has a module in [io/formats](../src/qremix/io/formats).

### Random numbers

`import qremix/rng/generators` provides the scalar engines. The QEX choices are `Philox4x64`, `Threefry4x64`, `RngMilcV6`, `RngFuel`, and `MRG32k3a`. Grid-HISQ’s configured choices also include `RngMilcV7`, `Mt19937`, `Ranlux48`, and `Sitmo`. QEX’s `Milc6Generator` and `Mrg32k3aGenerator` count raw draws. Wrapping either with `concatGenerator(r)` joins two consecutive digits, most significant first. [Generator sources](../src/qremix/rng/generators) · [Upstream credits](../ATTRIBUTION.md#random-number-generators-and-statistical-tests)

For a reproducible stream inside a kernel, pass the global site number to `siteStream(Philox4x64, seed, globalSite)`. For successive field fills, keep the field returned by `lattice.newRNGField(Philox4x64, seed)`. Each fill advances that site’s saved stream through its tensor components. Both calls accept all the engines above and owning concatenated generators. [Per-site sampling](../src/qremix/rng/sitevalues.nim) · [Field examples](../tests/rng/trandomfields.nim)

QrEmiX chooses streams by global coordinate across MPI decompositions. For MT19937 and RANLUX48 it seeds the standard engine with a C++ seed sequence containing the low and high 32-bit words of the seed followed by the low and high words of the site number. This differs from Grid’s hierarchical seeding for those two engines. SITMO derives the key from the two seed words and puts the site number in Grid’s high counter word. Use `seedScalar` on these three engines to reproduce the independent C++ scalar-seed sequences. [Integer reference cases](../tests/rng/tgridengines.nim) · [Statistical tests](../tests/README.md#random-number-generators)

## Compiler and runtime boundaries

Field arithmetic lives in `src/qremix/field/expressions.nim`. Assignment and view preparation live in `src/qremix/field/fieldexpressions.nim`, which the execution module includes so generated kernel code can use the same view operations. The package entry point is `src/qremix.nim`. Applications can use `import qremix` or import individual modules such as `qremix/field/expressions`, `qremix/backend/execution`, and `qremix/comms/communicator`.

The statement pass in `src/qremix/compiler/remixstatements.nim` selects candidate assignments and initializers. The typed pass in `src/qremix/compiler/pointwise.nim` recognizes resolved QrEmiX operations, tracks repeated operands, and emits an ordinary site loop. The same outliner processes that loop and a handwritten `parallel for`. It validates captured views and binds the induction variable to the selected lattice domain.

For accelerators, `src/qremix/compiler/deviceclosure.nim` walks Nimony's lowered symbol graph from the outlined kernel entry points. The link driver, `src/qremix/compiler/remixlink.nim`, emits one device translation unit with the required private procedures and data, and embeds the compiled image in the program. Everything else is Nimony too: streams and device memory are in `src/qremix/backend/device.nim` and `src/qremix/backend/memory.nim`, threads in `src/qremix/backend/threads.nim`, and MPI in `src/qremix/comms/mpi.nim`. The only C is the OpenMP loop that starts the threads. The compiler plugins use the Nimony plugin interface. A kernel can capture ordinary numerical values and use directly called numerical routines. Indirect calls, recursion, managed captures and unapproved host FFI are diagnosed during compilation.

The public numerical checks can be rerun with `nimble grid`. In the geometry case, Grid's full-field shifts supply the reference for the QrEmiX composed checkerboard shifts. Grid's red-black scatter routine aborts for an odd displacement on an axis split across both SIMD and MPI at the pinned revision. The projected-spinor case applies Grid's spin projectors after shifting a full field, then compares those outputs with QrEmiX’s reduced payloads projected before exchange.

## Performance measurements

The repository includes matched CPU benchmarks with executable sources and raw timings. On the test machine, the four-worker 48⁴ double-precision AXPY reached 18.55 logical GB/s in QrEmiX and 16.76 GB/s in Grid. The single-worker 4⁴ double-complex 3×3 matrix product took 8.40 ns/site in QrEmiX and 4.85 ns/site in Grid. The matrix outliner can write directly into a distinct output field. Aliased products preserve their inputs with a temporary. [AXPY conditions and timings](../benchmarks/axpy/README.md) · [Matrix multiplication conditions and timings](../benchmarks/matmul/README.md)
