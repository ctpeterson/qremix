<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Tests

`make tests` runs the Nimony API tests in `nimony/` with one and multiple MPI ranks. Set `BACKEND` and `RANKS` to select an execution target and rank count. The runner also exercises eager arithmetic, compiler and runtime rejection cases, and alternative SIMD and tensor widths.

`make check-transport` runs explicit shared-memory, MPI and mixed-route exchange checks. `make check-grid` builds independent C++ Grid programs and compares their per-component results with the Nimony implementation.
