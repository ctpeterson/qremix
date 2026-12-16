<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Building programs

Nimony builds a QrEmiX program like any other. `import qremix` is enough: the library brings its own plugins, native sources and link step.

```sh
nimony c -d:release --cc:remixcc -o:my_solver my_solver.nim
mpiexec -n 2 ./my_solver
```

The [`remix`](../remix) script does the same with less to remember:

```sh
./remix build my_solver.nim
./remix run my_solver.nim -n 2
./remix run my_solver.nim -b hip -a gfx90a -- --mass 0.1
./remix check my_solver.nim
```

It finds QrEmiX and the right compiler by itself, so it works from any directory without the setup below. The first time, it builds the compiler. Executables go to `bin` in the current directory unless you give `-o`. Each combination of options has its own cache, so switching between backends does not recompile anything. `./remix build --help` lists the options, and `-v` shows the Nimony command.

The supported Nimony revision can reuse an old value after a constant in an imported module changes. `remix` checks the source files recorded in the build cache and forces a rebuild after edits. When invoking `nimony c` directly, pass `-f` after an edit to an imported constant.

When you pass `-n` to `remix run`, QrEmiX checks the requested count against `MPI_COMM_WORLD` at initialization. For a direct launch, use `REMIX_EXPECT_RANKS=2 mpiexec -n 2 ./my_solver` to request the same check.

## Starting a project

Tell Nimony where QrEmiX is in one of two ways:

- Write the path of its `src` directory in a file named `nimony.paths`, next to your program or in a parent directory.
- Add `requires "https://github.com/ctpeterson/qremix"` to your `.nimble` file and run `pnak`, Nimony's package manager. It writes `nimony.paths` for you.

Options you always want can go in a file named `nimony.args`, one per line. This repository's own [nimony.args](../nimony.args) is an example.

## Choosing a target

A program runs on the CPU unless you select another backend:

```sh
nimony c -d:release -d:remixBackend=hip -d:remixArch=gfx90a -o:my_solver my_solver.nim
nimony c -d:release -d:remixBackend=cuda -d:remixArch=sm_80 -o:my_solver my_solver.nim
```

| Option | Purpose |
| --- | --- |
| `-d:remixBackend=cpu\|hip\|cuda` | Select the backend. The default is `cpu`. |
| `-d:remixArch=NAME` | Select the GPU architecture. HIP defaults to `native`. |
| `-d:release` | Optimize. Programs in this repository get it from `nimony.args`. |
| `--passC:-march=x86-64-v3` | Select the host architecture for CPU kernels. |
| `--cc:remixcc` | Compile C with the compiler driver of QrEmiX, as `remix` and this repository's programs do. |
| `-d:RemixLanes=8`, `-d:nc=5` | Change the SIMD width or the default tensor extent. |
| `-d:remixUnchecked` | Leave out the bounds checks of sites and components. |
| `-d:remixCheckDiscard` | Detect incomplete writes through `WriteDiscard` views. |
| `-d:remixNoFusion` | Evaluate field arithmetic eagerly, for comparison. |
| `-f` | Rebuild everything. |

For the fastest program, build for the processor that runs it and without checks, once the program works with them. Processors with AVX-512 also gain from `-d:RemixLanes=8`.

```sh
nimony c -d:release --boundchecks:off -d:remixUnchecked --passC:-march=native -o:my_solver my_solver.nim
./remix build my_solver.nim --cpu-arch native -d remixUnchecked -X=--boundchecks:off
```

Bind threads to cores and let them wait actively between loops: `OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active`.

Alternating between backends in one directory is safe, but recompiles the program each time. To avoid that, give each its own `--nimcache:DIR` and its own `-o:FILE`. Nimony does not relink an executable that is newer than its inputs, so two caches must not share one.

## Choosing compilers

Every compiler is LLVM's unless an environment variable names another:

| Variable | Compiler | Default |
| --- | --- | --- |
| `CC` | C for the host: programs, their link step and the Nimony toolchain | `clang` |
| `MPICC` | The MPI compiler wrapper, which adds MPI's headers and libraries to `CC` | `mpicc` |
| `HIPCC` | HIP kernels: hipcc or a clang that targets AMD GPUs | `hipcc`, ROCm's driver of its clang |
| `CUDACXX` | CUDA kernels: nvcc or a clang | `clang++` |
| `CXX` | C++ for the host, which nvcc runs | `clang++` |

`remix`, the `nimble` tasks and this repository's [nimony.args](../nimony.args) compile C with [`remixcc`](../src/qremix/compiler/remixcc). It runs `CC` through `MPICC`, setting `OMPI_CC`, `MPICH_CC` and `I_MPI_CC`, which the wrappers of Open MPI, MPICH and Intel MPI read to choose a compiler. A direct call of `nimony` needs it on `PATH`, as [installation](install.md) describes. `ROCM_PATH` and `CUDA_HOME` say where ROCm and CUDA are, if the compilers do not find them.

`remix` keeps a cache for each choice of compilers, and the `nimble` tasks one for each `CC`. Nimony itself does not notice a change of compiler, so give a direct `nimony c` its own `--nimcache:DIR` for each one, or pass `-f`. Changing `CC` selects a separate managed installation.

## How it works

`src/qremix/backend/target.nim` defines these options. It also names `src/qremix/compiler/remixlink.nim` in a `bundle` pragma, so Nimony runs that program as the link step. For a GPU, the link driver extracts the kernels from the compiled modules, has the device compiler compile them into one device image, and embeds that image in the program. Nimony's own linker does the rest. Run `nimony c -f` after editing `deviceclosure.nim`, which Nimony does not track.

## Working on QrEmiX

```sh
nimble test
nimble transport
nimble grid
```

`nimble test` runs the API tests on one rank and on several, including programs that must fail to compile or run. It builds every test before reporting the failures. `nimble transport` checks the shared-memory, MPI and mixed routes of the halo exchange. `nimble grid` compares results with an independent C++ Grid build, which it expects in the neighbouring `grid-nimony-experiment` directory. QrEmiX itself does not use Grid.

Set `BACKEND` and `RANKS` to change the target and the number of ranks, as in `BACKEND=hip RANKS=4 nimble test`. `MPIEXEC` selects the MPI launcher. GPU tests run real kernels and need a suitable device.

Two checks take further options when run directly. `python3 tests/comms/test_transport.py --backend hip --require-ipc` also requires a successful GPU IPC transfer, and `python3 tests/grid/compare.py --reference DIR` uses a Grid build from another directory. Both need `nimony` on `PATH`.
