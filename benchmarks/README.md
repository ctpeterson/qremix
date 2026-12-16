<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Benchmarks

The same programs, written with QrEmiX, [Grid](https://github.com/paboyle/Grid) and [QEX](https://github.com/jcosborn/qex), for CPUs and GPUs. Each library does the work its own usual way. All read the same gauge field and print the numbers that they compute, so that a comparison counts only if they did the same thing.

| Program | What it times | What has to agree |
| --- | --- | --- |
| `links` | Plaquette, gauge force, link update, stout smearing, a step of Wilson flow, topological charge, a trajectory of pure gauge theory | Every result |
| `scalar` | Action, force and a trajectory of φ⁴ theory | Every result |
| `staggered` | Staggered and improved staggered operators, a conjugate gradient solve | Norms, iterations |
| `wilson` | Wilson operator, a conjugate gradient solve | Norms, iterations |
| `algebra` | Arithmetic on whole fields, sums, shifts | |
| `noise` | Gaussian fields | |
| `files` | Reading and writing gauge fields | |

## Running them

A file says how one computer builds and runs the programs of each library, and [run.py](run.py) does the rest, with no Python packages. Copy [example.ini](machines/example.ini) to `machines/local/desktop.ini`, or another name, and change its commands. Git leaves `machines/local` out, so that nothing about your machine gets published. A library without a section is left out.

```sh
benchmarks/run.py benchmarks/machines/local/desktop.ini build
benchmarks/run.py benchmarks/machines/local/desktop.ini run --lattice 8.8.8.8 16.16.16.16 --threads 8
benchmarks/run.py benchmarks/machines/local/desktop.ini run --lattice 16.16.16.16 --ranks 1.1.2.2 --threads 2
benchmarks/run.py benchmarks/machines/local/desktop.ini build --backend gpu
benchmarks/run.py benchmarks/machines/local/desktop.ini run --backend gpu --lattice 16.16.16.16 --threads 4
```

`run` prints a table of times in microseconds with the ratios to QrEmiX's, says whether the codes computed the same numbers, and fails if they did not. It adds every timing to a file, from which `report` prints the table again. `compare OLD NEW` shows how QrEmiX changed between two files. `--codes`, `--programs`, `--repeat` and the other options narrow things down, and `--show` prints the commands instead.

## Fair timings

- Build everything for production. For QrEmiX that is `-d:release --boundchecks:off -d:remixUnchecked` with `--passC:-march=native`, or `-d:RemixLanes=8` as well where there is AVX-512.
- Bind threads to cores and let them spin between loops, as `example.ini` does. All three libraries gain from that.
- A processor with two kinds of cores should be given one kind.
- Several ranks that share a GPU compete for it. Their times mean little.
- Each case runs for 0.3 s before its seven batches are timed. The table has the best batch. Cases with scattered batches are listed below it.
- On several ranks, QrEmiX and Grid overlap communication with computation.

Some comparisons need care:

- QEX fills its halos on the CPU. Its GPU programs here run on one rank and look up neighbours in a table instead.
- QEX has no conjugate gradient or matrix exponential for GPUs. The programs bring their own.
- QEX's CPU solvers apply the operator once more than the others.
- QrEmiX's Gaussian numbers do not depend on the number of ranks or on the backend. That costs more than what Grid does.

## QrEmiX alone

[qremix/force.nim](qremix/force.nim) times the fused gauge force from `links` against one matrix product per pass over the lattice. Both use the same stencil and one halo exchange. The unfused version reuses two matrix fields, allocated before timing. The program checks the difference of the two force fields. On a CPU, using a gauge field made by `run.py` in `DIRECTORY`, run

```sh
./remix build benchmarks/qremix/force.nim --cpu-arch native -d remixUnchecked -X=--boundchecks:off -o build/force
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_WAIT_POLICY=active build/force 16.16.16.16 1.1.1.1 DIRECTORY
```

[qremix/vendor.nim](qremix/vendor.nim) times the batched linear algebra of the GPU's vendor (rocBLAS and rocSOLVER, or cuBLAS and cuSOLVER) against QrEmiX's own site code, for complex matrices of size 3 to 64. Only QrEmiX has it, so run.py leaves it out. It takes the usual arguments and then the sizes, and prints the arithmetic of each call and how far the two results differ:

```sh
./remix build benchmarks/qremix/vendor.nim -b hip -a ARCHITECTURE -d remixUnchecked -X=--boundchecks:off -o build/vendor
build/vendor 16.16.16.16 1.1.1.1 . 3 8 16 32 64
```

[spills.py](spills.py) builds the QrEmiX benchmarks and the tests with clang, gcc or a GPU's compiler, and lists each kernel that spills registers to memory, with the statement that it comes from. For clang it reads the register allocator's remarks, for gcc it counts the stores to the stack and the loads from it, and for a GPU it reads the spills and scratch memory of each kernel's metadata. It builds for production and runs nothing. The tables go to `spills.md` in the directory given:

```sh
benchmarks/spills.py build/spills build --compilers clang gcc
benchmarks/spills.py build/spills build --compilers hip --arch ARCHITECTURE
benchmarks/spills.py build/spills report
```

## Clusters

[cluster-cpu.sh](machines/cluster-cpu.sh) and [cluster-gpu.sh](machines/cluster-gpu.sh) are Slurm jobs for CPU and GPU nodes, which use [cluster-cpu.ini](machines/cluster-cpu.ini) and [cluster-gpu.ini](machines/cluster-gpu.ini). Copy all of them to `machines/local`, and check the launcher and the sizes of nodes against your cluster's documentation before the first job. The commands for NVIDIA GPUs have not been run yet.

1. Write `~/benchmarks/environment.sh`, which loads the modules for the compiler, MPI, Nim 2.2.12 or later and, for GPUs, CUDA.
2. Install Grid in `~/benchmarks/grid`, configured with `--enable-simd=SKL --enable-comms=mpi-auto`. For GPUs install it in `~/benchmarks/grid-gpu`, with `--enable-simd=GPU --enable-accelerator=cuda --enable-setdevice --disable-unified --enable-comms=mpi-auto`.
3. Clone QEX in `~/benchmarks/qex-build/qex`, run its configuration in `~/benchmarks/qex-build`, and set `vlen = 8` and the processor's `cflagsSpeed` in `qexconfig.nims`. For GPUs do the same in `~/benchmarks/qex-build-gpu`, with nvcc as the C++ compiler and `nimargs = @["-d:Backend=CUDA"]`.
4. On a login node, build from the top of this repository:

   ```sh
   source ~/benchmarks/environment.sh
   benchmarks/run.py benchmarks/machines/local/cluster-cpu.ini build
   benchmarks/run.py benchmarks/machines/local/cluster-gpu.ini build --backend gpu
   ```

5. Submit, with the options that your cluster wants. The arguments are lattices and grids of ranks:

   ```sh
   sbatch --account=PROJECT --partition=NAME benchmarks/machines/local/cluster-cpu.sh
   sbatch --account=PROJECT --partition=NAME benchmarks/machines/local/cluster-gpu.sh "32.32.32.32 32.32.32.64" "1.1.1.2 1.1.2.2"
   ```

The results arrive in `build/cluster-cpu` and `build/cluster-gpu`. They do not name the hardware. Look through results before you share them all the same.

## Earlier results

[results](results) includes the [field expression, gauge force, Grid and GPU register comparisons](results/2026-12-15/README.md).
