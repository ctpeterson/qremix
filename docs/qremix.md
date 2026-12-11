<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Lattice fields in QrEmiX

Much of the design described here comes from the Grid library. [Attribution](../ATTRIBUTION.md) lists what QrEmiX takes from Grid and QEX.

## Geometry and tensors

Pass the global periodic extents to `newLattice(dimensions, mpi = rankGrid, simd = laneGrid)`. Either grid can be omitted. The process grid has one factor per dimension and its product must match the communicator size. MPI Cartesian rank numbering varies fastest in the last dimension. Local coordinates, outer sites and SIMD lanes vary fastest in dimension zero. The default logical SIMD width is four across all precisions. Set it for the build with `--define RemixLanes=8`, for example. The SIMD factors must divide the local extents and multiply to that width. The descriptor supports one through eight dimensions.

`Real[H]`, `Real[S]` and `Real[D]` store half, single and double precision. For a real scalar field, write `var psi = lattice.newField(Real[D])` and construct site values with `Real[D](value)`. Use `Complex[S](re, im)` for a single-precision complex value. Omitting the imaginary part sets it to zero. The same `Vector[T,N]` and `Matrix[T,N]` value types work in kernels and in field constructors. Omitting `N` uses `nc`, whose default is three. Set `--define nc=5` at build time to change it. Unlabelled matrix multiplication contracts the outermost axis. Scalar addition to a matrix adds the scalar along its diagonal. `lattice.DiracFermion()` and `lattice.HalfFermion()` allocate double-complex fields with four or two spin components and `nc` colors. An explicit `lattice.newField(SpinorSite[S,4])` selects single precision. `Lorentz[T]` is `Vector[T,4]`, a value for each direction: `lattice.newField(Lorentz[Matrix[Complex[D]]])` is a gauge field. Use `Lorentz[T,N]` in `N` dimensions. Use `applyAt(a, v, 1)` for contraction along the inner axis of nested vectors. `tensorProduct(a, b)` puts the left operand’s indices on the outside.

`lattice.newField(T)` uses packed AoSoA storage. `lattice.newField(T, layout = Lexicographic)` stores local scalar sites in lexicographic order. Explicit conversion is available through `convertLayout`. Each field retains its mathematical domain. Two independent lattice constructions have separate identities even if the extents match.

## Contexts

`within Host` runs site loops on the rank's threads. On accelerator builds, `within Accelerator` queues kernels on the rank's selected device. CPU builds run this context on threads as well.

A device runs its kernels one after the other, and a context does not wait for its own when it ends. Whatever gets data from a device waits for the kernels that make it: views on the host, reductions, exchanges and files. A program calls `remix.wait()` only to measure how long kernels take. A kernel that traps, for example at an index out of bounds, stops the program at the next wait.

A procedure that opens views or launches loops needs a context of its own.

## Views

A view opens a field in a context, for one kind of use. The field's data follows it there.

| View | Contract |
| --- | --- |
| `Read` | Read initialized data. Multiple readers can share a field. |
| `Write` | Read or update initialized data. Untouched values are preserved. |
| `WriteDiscard` | Initialize or replace all values. Every component must be written before a subsequent read. |

```nim
within Accelerator:
  let
    links = u.view(Read)
    x = psi.view(Read)
  var y = chi.view(WriteDiscard)

  parallel for n in lattice.sites(Packed):
    y[n] = links[n][0]*x[n]
```

Each field remembers whether its current values are on the host, on the device, or on both. Opening a view copies them if they are not where the context runs, except for `WriteDiscard`, which needs none of them. Reading a field on both sides leaves both copies valid, and writing to one makes the other out of date.

`view[n]` is the value at a site. Vectors and matrices take further indices, as in `view[n][spin][row, col]`, for reading and for writing. A loop then loads or stores just that part.

Declare a view with `let` to read and `var` to write. Views stay open until their context ends, and keep their storage alive until then. Some mistakes cannot happen:

- Writing to a `Read` view does not compile.
- Views that conflict, such as `Read` and `Write` of one field, are refused when the second is opened. Use a fresh context, or a block, to go from one use of a field to another, or from its views to whole-field arithmetic.
- Reading a field that was never written stops the program, and so does using a view after its context has ended.
- Building with `-d:remixCheckDiscard` finds loops that leave part of a `WriteDiscard` view unwritten.

Access checks of sites and components take time. Programs that work can be built [without them](build.md#choosing-a-target).

## Loops over sites

`parallel for` runs a loop over the sites of a lattice on all threads of the rank, or as a kernel of its device. `reduce for` does that and returns a value.

| Sites | What the body gets |
| --- | --- |
| `lattice.sites(Dense)` | One site at a time, on every target. `globalCoords(n, parity)` gives its coordinates. |
| `lattice.sites(Packed)` | A SIMD word of sites on a CPU, and its lanes one by one on a GPU. The same arithmetic works for both. |

`Dense` loops accept packed and lexicographic fields, even together. If every field in the loop is packed, it visits the lanes of a word together. `Packed` loops require packed fields, and are the fast ones on CPUs.

The body is ordinary code. It can use the views, numbers and stencils around it, call numerical procedures from any module, declare variables, branch and loop. It cannot use strings, sequences or fields, only views of them, and cannot call itself through other procedures. The compiler diagnoses this. Sites run in no particular order, so a site must not read what another site of the same loop writes.

### Loops that return

```nim
within Accelerator:
  let p = psi.view(Read)
  let energy = reduce for n in lattice.sites(Packed):
    return 0.5*norm2(p[n])
```

The result is the sum of what all sites return, over threads, devices and ranks. All ranks must reach the loop, in the same order as other collective operations.

| Sites return | The result |
| --- | --- |
| `float32`, `float64`, `Real` | `float64` |
| Integers, `bool` | `int`. For `bool`, how many are true. |
| `Complex` | `Complex[D]` |
| `Vector`, `Matrix` | The same, in double precision |
| Tuples of these | A tuple, as in `let (a, b) = reduce for ...` |

In `Packed` loops on a CPU, sites return the words that arithmetic on views gives.

- `reduce(max) for` and `reduce(min) for` find the largest and smallest of real numbers or integers.
- `return` can be anywhere in the body, except in an inner loop if it is the last one. Sites that end without it do not count. Every `return` must give the same type.
- Sites can write to views before they return, which is cheaper than two loops.
- The loop is a value like any other: `let x = 0.5*reduce for ...`, `total += reduce for ...` or `return reduce for ...`.
- Loops that read neighbours [overlap](#overlapping-halo-exchange-with-computation) their halo exchange.

The result does not depend on the number of threads, as sites are always added up in the same order. It can differ in the last digits between builds with different lanes, backends or ranks.

`sum`, `norm2` and `innerProduct` of whole fields are such loops. `sliceSum(field, axis)` returns one sum for each global plane perpendicular to that axis. A reduction on a device waits for its result, so a loop that returns two values is faster than two that return one each.

## Field expressions

Inside a context, expressions such as `y = a*x + y` lower to the same site-loop machinery as explicit kernels. Unary negation, conjugation, matrix adjoint and trace can also participate in a fused expression, for example `t = trace(adj(a)*a)`. A field can be divided by a number or by a field of the same type, and a number by a field of real or complex numbers. `+=`, `-=`, `*=` and `/=` change a field in place, so `y += 2.0*x` is `y = y + 2.0*x`. They also change the values of sites in kernels and host loops, as in `v[n][i] += z`. A typed compiler plugin recognizes QrEmiX arithmetic, acquires deduplicated views and handles an in-place destination. Function calls with side effects and completed shifts retain ordinary evaluation order.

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
  psi.exchange()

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

`sequester Halo(near, far)` opens a scope for two stencils. In it, `psi.exchange(chi)` exchanges both fields for both stencils, and `near.exchange(eta)` one field for one stencil. Each field keeps its own compact halo for each stencil until the end of the scope. All entries share one packing schedule, and each remote site is requested once per peer and field. Local neighbors read directly from the source field. A packed entry selects a source word and its lane permutation. Irregular words, including ones that span a rank boundary, use a per-lane table. Sites whose neighbours lie in the same directions share one row of offsets, so a site needs four bytes for all its neighbours. Only sites near a rank's boundary have rows of their own. The outliner binds each field and stencil before launching the kernel.

After writing an exchanged field, call `psi.refresh()` on every rank before its next shifted read. This refreshes all exchanges of that field in the active Halo scope, including ranks where its local data stayed current. Subsequent contexts can reopen the field and stencil and reuse the same halo.

### Stencil patterns

A pattern is the entries of a stencil as a value known during compilation. Functions can make one, and `lattice.newStencil(pattern)` gives a stencil of type `Stencil[pattern]`. That type can be a function's result or argument, or part of an object.

```nim
const Near = axialStencil(4)

proc newNear(l: Lattice[RemixLanes]): Stencil[Near] = l.newStencil(Near)

proc laplacian(y: var Field[Real[D]]; x: Field[Real[D]]; s: Stencil[Near]) =
  ...
```

These patterns are provided. The first argument is the number of dimensions.

| Pattern | Entries |
| --- | --- |
| `axialStencil(4)` | `forward[mu]` and `backward[mu]` |
| `axialStencil(4, 3)` | The same, three sites away |
| `axialStencil(4, [1, 3])` | `forward[mu, length]` and `backward[mu, length]` |
| `forwardStencil`, `backwardStencil` | One half of an axial stencil, with the same arguments |
| `stapleStencil(4)` | `forward[mu]`, `backward[mu]`, and `side[mu, nu]`, which is forward along `mu` and backward along `nu` |
| `planarStencil(4)` | `forward[mu]`, `backward[mu]`, and `diagonal[mu, nu, a, b]` for `mu < nu`, which is `a` steps along `mu` and `b` along `nu`, each 1 or −1 |
| `hypercubicStencil(4)` | `offset[a, b, c, d]`, every site within one step along each axis. A second argument allows more steps. |

Write others as functions, with the same entries, loops and conditions as in a `newStencil` block. Arguments can set the dimensions and distances:

```nim
func knight(dims: int): StencilPattern =
  stencilPattern:
    for mu in 0..<dims:
      for nu in 0..<dims:
        if mu != nu: jump[mu, nu]: move(dims, mu, 2, nu, 1)

let stencil = lattice.newStencil(knight(4))
```

On a checkerboard, put the source parity first: `half.newStencil(Odd, Near)`. Making a stencil takes time, so keep one that is used repeatedly. [Pattern tests](../tests/comms/tstencilpatterns.nim) · [Standard patterns](../src/qremix/comms/stencilpatterns.nim)

### Overlapping halo exchange with computation

Inside `Halo`, the default exchange mode is `Sync`. Both `phi.exchange()` and `phi.refresh()` finish before they return. A nested `sequester Async` starts each exchange at its call and finishes all outstanding exchanges on exit, including an early return. The mode applies to calls made by helpers in the same halo scope. An inner `sequester Sync` can select synchronous communication for its own block.

```nim
sequester Halo(stencil):
  sequester Async:
    phi.exchange()

    within Accelerator:
      let
        p = phi.view(Read)
        s = stencil.view(Read)
      var d = gradient.view(WriteDiscard)
      parallel for n in lattice.sites(Packed):
        d[n] = 0.5*(p[n -> s.forward[0]] - p[n -> s.backward[0]])

    # The gradient can now be the input to another exchange or reduction.
    gradient.exchange()
```

An independent loop can run while the transfers progress. For a shifted loop that needs pending halos, QrEmiX runs the sites whose stencil points are all local, waits for the halos the loop uses, then runs the remaining sites with the same kernel body. A CPU packed word goes in the boundary pass if any of its lanes needs remote data. The partition covers every point of each pending stencil used by the loop, including dynamically selected points. With ready halos the loop uses one launch. Later kernels, exchanges and reductions see the complete result in program order.

Each asynchronous exchange holds its source for reading until its `Async` scope exits. Local reads and exchanges for different stencils can share that field. To write the source or refresh the same binding, finish its scope first. Several fields can be in flight together. All ranks must start the same collective exchanges and close their scopes in matching order. The enclosing `Halo` keeps the snapshots available after `Async` exits.

`Cshift(f, mu, d)` materializes a completed field with `result(x) = f(x + d*unit(mu))`. The existing `newNeighbourPlan` and `prepare` API remains available, including `plan.prepare(x, point, WireType, project)` for projection before communication.

## MPI and devices

Begin every program with `remix.init()`, on the process's main thread, and end it with `remix.finalize()`. An application that initializes MPI itself must request at least `MPI_THREAD_FUNNELED`. The QrEmiX job communicator is duplicated from the world communicator. `MPI_Comm_split_type` discovers ranks on each physical node. The node rank selects a local device by default. `REMIX_DEVICE` overrides its index.

Importing QrEmiX exports the `remix` object, which also describes what the process runs on. After `remix.init()` it holds:

| | |
| --- | --- |
| `remix.worldRank`, `remix.worldSize` | This process and the number of processes in the job |
| `remix.nodeRank`, `remix.nodeSize` | The same on this node |
| `remix.threads` | Threads of each rank |
| `remix.backend`, `remix.arch` | The target of the build |
| `remix.device`, `remix.deviceName`, `remix.deviceRanks` | The index and name of this rank's device, and how many ranks share it |
| `remix.deviceMemory` | Memory in use on the device now |
| `remix.localTransport`, `remix.gpuAwareMpi`, `remix.checksCollectives` | The communication settings in effect, described below |
| `remix.transportBytes(route)` | Bytes received so far by `SharedMemory`, `DevicePeer` or `GlobalMpi` |

A kernel cannot read `remix`. Copy what it needs to a local variable first.

`print` is `echo` on the master rank, world rank 0. Every rank evaluates its arguments, so `print sum(x).toDouble` is safe.

Fields, halos and stencil tables move between the host and the device as views need them. When the device is full, those that have gone unused for longest move back to the host. Open views stay where they are and can exceed the limit until their context closes. Freed device memory is kept for later allocations of the same size. `deviceMemory()` reports what a rank has on its device.

On a node, host halos can go through MPI shared windows. CUDA and HIP try device IPC for capable peers. The hardware and driver select the physical interconnect, including NVLink where available. Other local device transfers stage through shared memory. Off-node halos use nonblocking sends and receives on the job communicator. A GPU-aware MPI implementation can exchange device buffers directly. A synchronous exchange completes before returning. An asynchronous exchange can progress while local work runs, and its scope waits for completion.

| Runtime setting | Effect |
| --- | --- |
| `REMIX_LOCAL_TRANSPORT=auto` | Select available device IPC or shared-memory transport for on-node peers. |
| `REMIX_LOCAL_TRANSPORT=shared` | Use shared windows for on-node traffic, including staged device transfers. |
| `REMIX_LOCAL_TRANSPORT=mpi` | Route on-node traffic through the global MPI path. |
| `REMIX_GPU_AWARE_MPI=auto` | Query supported vendor MPI capabilities. |
| `REMIX_GPU_AWARE_MPI=0` | Stage MPI traffic through host buffers. |
| `REMIX_GPU_AWARE_MPI=1` | Use device MPI buffers on supported backends. Requires a GPU-aware MPI installation. |
| `REMIX_DEVICE_MEMORY=12G` | Keep at most this much on the device, in bytes or with the suffix `K`, `M` or `G`. The default is 90% of the device, divided among the ranks that share it. |
| `OMP_NUM_THREADS=8` | Threads of each rank. The default is the number of processors that the rank may use. |
| `OMP_PROC_BIND=close` | Keep each thread on a processor, next to each other or, with `spread`, far apart. |
| `REMIX_CHECK_COLLECTIVES=1` | Check that ranks entering QrEmiX collectives submit the same operation and arguments. |

Call collective operations in the same order on every rank. `nimble transport` runs coordinate, route-counter, and communicator-lifetime checks. The suite has passed on one host on CPU threads and with HIP. The HIP IPC check (`python3 tests/comms/test_transport.py --backend hip --require-ipc`) used two ranks on one GPU. A four-process fixture creates two shared domains on that host to test a stencil that crosses both kinds of boundary. The CUDA path has been compiled for `sm_80`. Physical multi-node communication, inter-GPU NVLink and GPU-aware MPI require verification on a suitably equipped cluster.

## Algorithms and data

### Files

`sequester IO[Read](path)` and `sequester IO[Write](path)` open a file until the end of the scope. Fields of any type support `field.read()` and `field.write()`. Reading detects the file format.

```nim
sequester IO[Write]("lattice.lime"): u.write()             # SciDAC
sequester IO[Write]("lattice.nersc", NERSC): u.write()
sequester IO[Write]("psi.npy", precision = S): psi.write() # for numpy.load

sequester IO[Read]("lattice.lime"): u.read()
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
  u.write("<name>links</name>")
  rng.write()

sequester IO[Read]("ensemble.lime"):
  u.read()
  rng.read(1)  # records count from 0
```

`u.read()` and `u.write()` use the innermost open file. Use `file.read(u)` to select a particular open file.

```nim
let file = IO[Read]("ensemble.lime")
sequester file, IO[Write]("links.lime"):
  echo file.len, " records, ", file[0].datatype, " ", file.metadata
  file.read(u)
  u.write()
```

`IO[Update](path)` changes a file in place. `writeRegion` and `readRegion` move a rectangular region's values to and from any offset of the open file, and `writeTimeslice` and `readTimeslice` one plane and its checksum. `saveFields`, `loadFields` and `readMask` use arrays listed in a JSON manifest. Every format has a module in [io/formats](../src/qremix/io/formats).

### Random numbers

`import qremix/rng` provides the scalar engines. The QEX choices are `Philox4x64`, `Threefry4x64`, `RngMilcV6`, `RngFuel`, and `MRG32k3a`. Grid-HISQ’s configured choices also include `RngMilcV7`, `Mt19937`, `Ranlux48`, and `Sitmo`. QEX’s `Milc6Generator` and `Mrg32k3aGenerator` count raw draws. Wrapping either with `concatGenerator(r)` joins two consecutive digits, most significant first. [Generator sources](../src/qremix/rng/generators) · [Upstream credits](../ATTRIBUTION.md#random-number-generators-and-statistical-tests)

For a reproducible stream inside a kernel, pass the global site number to `siteStream(Philox4x64, seed, globalSite)`. For successive field fills, keep the field returned by `lattice.newRNGField(Philox4x64, seed)`. Each fill advances that site’s saved stream through its tensor components. Both calls accept all the engines above and owning concatenated generators. [Per-site sampling](../src/qremix/rng/sitevalues.nim) · [Field examples](../tests/rng/trandomfields.nim)

QrEmiX chooses streams by global coordinate across MPI decompositions. For MT19937 and RANLUX48 it seeds the standard engine with a C++ seed sequence containing the low and high 32-bit words of the seed followed by the low and high words of the site number. This differs from Grid’s hierarchical seeding for those two engines. SITMO derives the key from the two seed words and puts the site number in Grid’s high counter word. Use `seedScalar` on these three engines to reproduce the independent C++ scalar-seed sequences. [Integer reference cases](../tests/rng/tgridengines.nim) · [Statistical tests](../tests/README.md#random-number-generators)

## Compiler and runtime boundaries

Field arithmetic lives in `src/qremix/field/expressions.nim`. Assignment and view preparation live in `src/qremix/field/fieldexpressions.nim`, which the execution module includes so generated kernel code can use the same view operations. The package entry point is `src/qremix.nim`. Applications can use `import qremix` or import individual modules such as `qremix/field/expressions`, `qremix/backend/execution`, and `qremix/comms/communicator`.

The statement pass in `src/qremix/compiler/remixstatements.nim` selects candidate assignments and initializers. The typed pass in `src/qremix/compiler/pointwise.nim` recognizes resolved QrEmiX operations, tracks repeated operands, and emits an ordinary site loop. The same outliner processes that loop and a handwritten `parallel for`. It validates captured views and binds the induction variable to the selected lattice domain.

For accelerators, `src/qremix/compiler/deviceclosure.nim` walks Nimony's lowered symbol graph from the outlined kernel entry points. The link driver, `src/qremix/compiler/remixlink.nim`, emits one device translation unit with the required private procedures and data, and embeds the compiled image in the program. Everything else is Nimony too: streams and device memory are in `src/qremix/backend/device.nim` and `src/qremix/backend/memory.nim`, threads in `src/qremix/backend/threads.nim`, and MPI in `src/qremix/comms/mpi.nim`. The compiler plugins use the Nimony plugin interface. A kernel can capture ordinary numerical values and use directly called numerical routines. Indirect calls, recursion, managed captures and unapproved host FFI are diagnosed during compilation.

The public numerical checks can be rerun with `nimble grid`. In the geometry case, Grid's full-field shifts supply the reference for the QrEmiX composed checkerboard shifts. Grid's red-black scatter routine aborts for an odd displacement on an axis split across both SIMD and MPI at the pinned revision. The projected-spinor case applies Grid's spin projectors after shifting a full field, then compares those outputs with QrEmiX’s reduced payloads projected before exchange.

## Performance measurements

The same benchmarks are written with QrEmiX, Grid and QEX, for CPUs and GPUs. They run whole-field arithmetic, gauge and scalar forces and trajectories, smearing, fermion operators and solvers, and check that all three compute the same numbers. [Running them, and what they measure](../benchmarks/README.md)
