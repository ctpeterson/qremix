<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Building QrEmiX applications

## Nimony

The default Makefile builds the Nimony example. Set `OMP_NUM_THREADS` to the number of CPU threads per MPI rank.

```sh
make ex0
OMP_NUM_THREADS=2 mpiexec -n 2 ./bin/ex0
make tests RANKS=2
make check-transport
```

Build an application with the driver from the source tree. It makes the QrEmiX modules available to `import qremix`, runs the Nimony plugins and selects the target runtime. For accelerator programs it collects reachable numerical procedures from compiled modules into a device translation unit.

```sh
tools/remix-build -o bin/my_solver my_solver.nim
tools/remix-build --backend hip --arch gfx1201 -o bin/my_solver my_solver.nim
tools/remix-build --backend cuda --arch sm_80 -o bin/my_solver my_solver.nim
tools/remix-build --backend sycl -o bin/my_solver my_solver.nim
```

| Argument or variable | Purpose |
| --- | --- |
| `BACKEND=cpu\|hip\|cuda\|sycl` | Select a backend for any Make target. |
| `--cpu-arch x86-64-v3` | Set the host C compiler's architecture for CPU kernels. |
| `--arch`, `REMIX_GPU_ARCH` | Select the GPU target for a build. HIP defaults to native, SYCL to generic. |
| `MPICC`, `MPICXX` | Select MPI compiler wrappers. |
| `HIPCC`, `CUDACXX`, `ACPP` | Select hipcc, nvcc or AdaptiveCpp. |
| `--check-discard` | Instrument discard views and detect incomplete writes. |
| `--define remixNoFusion` | Evaluate field arithmetic eagerly for comparison. |
| `--nimcache DIR` | Change the parent directory for target-specific intermediate files. |
| `MPIEXEC` | Select a launcher executable for the test suite. |

`make tests` runs the API tests on one and multiple ranks, including expected failures for invalid execution scopes. GPU tests run actual kernels and require a suitable device. `make check-transport` exercises shared-memory, global MPI and mixed routing. `make check-transport BACKEND=hip EXTRA_FLAGS=--require-ipc` also requires a successful GPU IPC transfer.

`make check-grid BACKEND=cpu RANKS=2` compares rank and lane maps, checkerboard shifts, projected spinor halos, tensor algebra, plane sums, the shifted Laplacian and its conjugate-gradient solution against an independent C++ Grid implementation. The oracle uses the AVX2/MPI Grid build from the neighbouring experiment. To change its location, run `python3 tests/grid/compare.py --reference DIR` with `--case solve|algebra|geometry|projected` selecting the oracle. The QrEmiX runtime itself builds without Grid.
