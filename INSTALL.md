<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Installation

## Nimony toolchain

Install a Nim 2.2 bootstrap compiler, Python 3, Git, `patch`, Make, an MPI C/C++ toolchain and a C++ compiler with OpenMP support. QrEmiX uses MPI directly. The default build looks for a built Nimony checkout in the neighbouring `grid-nimony-experiment/nimony` directory. To provide a separate checkout, run the following from its intended parent directory.

```sh
git clone https://github.com/nim-lang/nimony.git
git -C nimony checkout 8510a6a58126017dbf261cf6d3d005e8ef0798fb
(cd nimony && nim c -r src/hastur/hastur build all)
export NIMONY_ROOT="$PWD/nimony"
```

From the QrEmiX source directory, run `make ex0`. The first build copies the pinned compiler to `${XDG_CACHE_HOME:-$HOME/.cache}/qremix/toolchains`, applies the patches in `compiler/patches` and rebuilds the affected compiler tools. Changing a patch selects a fresh cache. The bootstrap leaves the source checkout intact. To use an independently built compiler containing the same fixes, set `REMIX_NIMONY` to its `bin/nimony` executable before running `configure`, Make or `tools/remix-build`.

For a separate build directory, invoke the source tree's `configure` there, then run `make`. Set `--backend hip`, `--backend cuda` or `--backend sycl` at configuration time to select an accelerator by default. The backend-specific compiler must also be available. [Build commands](BUILD.md)
