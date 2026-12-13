<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Installation

QrEmiX needs Nim 2.2.12 or later, Git, an MPI installation and LLVM's clang. A GPU build also needs ROCm or the CUDA toolkit. The `remix` command and tests use Python 3. [Choosing compilers](build.md#choosing-compilers) describes how to use other compilers.

Build the Nimony compiler once, from the QrEmiX source directory:

```sh
nimble toolchain
export PATH="${XDG_CACHE_HOME:-$HOME/.cache}/qremix/nimony/bin:$PWD/src/qremix/compiler:$PATH"
```

This clones the pinned Nimony revision, applies the fixes in `patches/`, and builds it in `${XDG_CACHE_HOME:-$HOME/.cache}/qremix/nimony` with the C compiler that `CC` names, clang unless it names another. The second directory on `PATH` holds `remixcc`, the compiler driver of QrEmiX. The `remix` script and the `nimble` tasks run this step themselves when it is needed, including after the pin or a patch changes. Set `NIMONY_URL` to clone from somewhere else, such as a local checkout.

To use a Nimony you built yourself with the same fixes, set `NIMONY_ROOT` to its source tree. If you call `nimony` directly, also put its `bin` directory on `PATH`.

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
