<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Installation

QrEmiX needs Nim 2.2.12 or later, Git, an MPI C/C++ toolchain and a C++ compiler with OpenMP support. A GPU build also needs that GPU's compiler: hipcc, nvcc or AdaptiveCpp. The tests use Python 3.

Build the Nimony compiler once, from the QrEmiX source directory:

```sh
nimble toolchain
export PATH="$HOME/.cache/qremix/nimony/bin:$PATH"
```

This clones the pinned Nimony revision, applies the fixes in `patches/`, and builds it in `${XDG_CACHE_HOME:-$HOME/.cache}/qremix/nimony`. The `remix` script and the `nimble` tasks run this step themselves when it is needed, including after the pin or a patch changes. Set `NIMONY_URL` to clone from somewhere else, such as a local checkout.

To use a Nimony you built yourself with the same fixes, set `NIMONY_ROOT` to its source tree. If you call `nimony` directly, also put its `bin` directory on `PATH`.

Next: [building programs](BUILD.md).
