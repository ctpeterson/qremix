<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Installation

QrEmiX needs Nim 2.2.12 or later, Git, an MPI installation and LLVM's clang. A GPU build also needs ROCm or the CUDA toolkit. The `remix` command and tests use Python 3. [Choosing compilers](build.md#choosing-compilers) describes how to use other compilers.

QrEmiX uses the stock Nimony revision pinned in [remix.py](../src/qremix/compiler/remix.py). From the project directory, run

```sh
./remix toolchain
export PATH="$(./remix toolchain --path)/bin:$PWD/src/qremix/compiler:$PATH"
```

`nimble toolchain` runs the same installer. Builds and tests install the compiler on first use. The installer checks out the supported revision in a temporary directory, builds with `CC` (clang by default) and moves the completed tree into `${XDG_CACHE_HOME:-$HOME/.cache}/qremix/toolchains`. Each revision and choice of C compiler has a separate directory. Other installations and local edits stay intact. `--path` prints the selected directory without building it.

Set `NIMONY_URL` to clone from a local repository or mirror containing the pinned commit. Set `NIMONY_ROOT` to use an existing compiler tree as is. The installer never builds in that tree. The second directory on `PATH` holds `remixcc`, which direct Nimony commands need.

## MPICH on Ubuntu 24.04

Ubuntu 24.04's MPICH 4.2.0 package uses PMIx. Its bundled Hydra launcher can start every process as rank 0 in a separate MPI world. Open MPI's launcher supports the PMIx interface this package expects. [MPICH issue 7064](https://github.com/pmodels/mpich/issues/7064)

These commands select MPICH as the system MPI compiler and Open MPI as the default launcher on that release.

```sh
sudo apt-get install mpich libmpich-dev openmpi-bin
sudo update-alternatives --set mpi /usr/bin/mpicc.mpich
sudo update-alternatives --set mpirun /usr/bin/mpirun.openmpi
```

If `mpicc` already selects MPICH and `mpiexec.openmpi` is installed, you can select the launcher for QrEmiX alone with `export MPIEXEC=mpiexec.openmpi`. Use `mpiexec.openmpi` explicitly when launching binaries directly. Run `nimble transport` to verify that two and four ranks exchange data.

Next: [building programs](build.md).
