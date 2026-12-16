<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Continuous integration

The [test workflow](../.github/workflows/test.yml) runs the CPU suite on Ubuntu 24.04. Open MPI covers the full suite once. MPICH repeats the checks most sensitive to the MPI implementation. The [local test tasks](../tests/README.md) still run each program separately and support the device backends.

## Which checks run where

| Suite | MPI library | Coverage |
| --- | --- | --- |
| `core` | Open MPI | All `tests/*/t*.nim` programs outside `tests/linalg`, including the independent file format comparisons, then `nimble transport` |
| `linalg` | Open MPI | Every `tests/linalg/t*.nim` program |
| `variants` | Open MPI | Eager operators, one and eight SIMD lanes, packing with five colours, rebuilds after edits and diagnostics |
| `mpi` | MPICH | Backend, communications, layout, I/O and solver programs, plus `treductions`, `treduceloops`, `tslices`, `tgridengines` and `nimble transport` |

The compiler wrapper selects the MPI library. On [Ubuntu 24.04 with MPICH](install.md#mpich-on-ubuntu-2404), the Open MPI launcher provides PMIx. The rank checks catch a launcher that starts independent one-rank worlds.

Pull requests run on every update. A newer run cancels the previous run for the same pull request. Pushes run only on `main`, skipping changes confined to the root and test READMEs, Markdown under `docs/` and the two logos. Changes to `ATTRIBUTION.md` still run the source checks. Manual runs are available in Actions. Each job has a 60-minute limit and a failed suite leaves the other suites running.

## Reproduce a job

From the project root, with the [pinned toolchain](install.md) built and the job's MPI library selected, run the relevant commands below. The first three commands require only Python 3.9 or later.

```sh
python3 tests/check-source.py
python3 tests/check-ci.py
python3 tests/ci_run.py core --list

python3 tests/ci_run.py core --jobs 2
nimble transport
```

Replace `core` with any suite name in the table. Run `nimble transport` separately for `core` and `mpi`. The `mpi` argument selects tests. It does not switch the installed MPI library. Use `--jobs 1` for serial execution. Each result lists the source files, worker and elapsed time. A failure prints that group's output and the runner reports all failed groups at the end.

To isolate one original program or a variant, use its selector for one command. This skips the source checks and uses the regular local build directory.

```sh
REMIX_TEST_CASE=tests/field/tchoices.nim nimble test
REMIX_TEST_CASE=lanes8 nimble test
```

## Adding or changing tests

1. Put a standalone program directly under `tests/<area>/` with a name matching `t*.nim`. The runner discovers it automatically. Keep helper modules and fixtures outside that pattern. Keep special rank counts, environment settings and follow-up checks in [the Nimble test task](../qremix.nimble) so the local and CI invocations agree.
2. For a test that depends on MPI behavior outside the repeated areas, add its path to `MPI_EXTRA` in [ci_run.py](../tests/ci_run.py). For a new compiler configuration, give it a separate cache variant and test selector in the Nimble task and include the selector in the `variants` plan. Update the coverage assertions in [check-ci.py](../tests/check-ci.py) and the table above with any change to policy.
3. Keep new tests standalone until their behavior in a shared process has been checked. Only add programs to `GROUPS` in [ci_join.py](../tests/ci_join.py) when they use the ordinary one- and two-rank runs, have one top-level `remix.init()` and a final `remix.finalize()`, and can share the same session. Keep relative imports, mutable shared counters, allocator or session lifecycle checks, file fixtures and special launch modes separate.
4. Compare a candidate group's results with the individual programs on one and two ranks. Generated modules keep their own declarations and run their bodies in order between one shared initialization and finalization. If a program needs a fresh process, remove it from the group. It remains in its suite.
5. Run both Python checks and inspect the affected suite with `--list`. The checks verify coverage, generate the joined drivers and exercise concurrent scheduling and failure reporting. Run the affected suite to check compiled behavior.

## Build and cache rules

The preparation job runs the Python checks once. On a cache miss it verifies the Linux x64 Nim archive against the pinned SHA-256 and runs `nimble toolchain` once. A single compressed archive preserves executable permissions and supplies all four jobs, including on a cold run. Nimble runs with `-n` to decline package index downloads. The run artifact expires after one day. The Actions cache reuses the same archive across runs.

The key includes the runner image, architecture, clang version and contents of the workflow, `qremix.nimble` and `src/qremix/compiler/remix.py`. Update the Nim version and checksum together. Keep the Nimony revision in `src/qremix/compiler/remix.py`. Add any new compiler build input to the key. Use exact matches so a change to the compiler or installer cannot restore an older build.

Each suite has two workers. Workers take the next available group, starting with larger sources, and use private build, Nimble and compiler cache directories under `build/ci/`. They reuse modules within compatible builds. Each worker clears its test compiler cache between groups once it reaches 4 GiB, clears variant caches after each variant and removes its own directory on exit. Keep generated drivers, MPI binaries and test caches out of the shared toolchain archive. When a suite grows, use group timings to decide where to split work while preserving coverage.
