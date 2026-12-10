<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Attribution

QrEmiX builds on two lattice field theory libraries, Grid and QEX.

## Grid

[Grid](https://github.com/paboyle/Grid) is a C++ library by Peter Boyle, Azusa Yamaguchi, Guido Cossu, Antonin Portelli and other contributors. Much of QrEmiX's design, and many of its names, come from Grid:

| What QrEmiX takes from Grid | Where Grid has it | Where QrEmiX has it |
| --- | --- | --- |
| Dividing a rank's sites among virtual nodes, one for each SIMD lane, and the AoSoA storage this gives | `cartesian`, `lattice` | `layout/geometry.nim` |
| Checkerboarded lattices with a mask and a halved dimension | `cartesian/Cartesian_red_black.h` | `layout/geometry.nim` |
| `pickCheckerboard` and `setCheckerboard` | `lattice/Lattice_transfer.h` | `field/transfers.nim` |
| Nested vectors and matrices whose innermost elements are SIMD words | `tensors`, `simd` | `field/tensors.nim` |
| Deriving a site's scalar and packed types from one another | `tensors/Tensor_traits.h` | `compiler/typefn.nim` |
| Views that open a field for reading, writing or overwriting, and keep its host and device copies coherent | `lattice/Lattice_view.h`, `allocator` | `backend/execution.nim`, `backend/runtime.cpp` |
| Site loops with one body for CPUs and GPUs (`accelerator_for`) | `threads/Accelerator.h` | `compiler/parallel.nim`, `compiler/outline.nim` |
| Loops that handle whole SIMD words on a CPU and single lanes on a GPU (`coalescedRead`) | `tensors/Tensor_SIMT.h` | `compiler/parallel.nim`, `field/fieldaccess.nim` |
| Whole-field expressions evaluated in one loop | `lattice/Lattice_ET.h` | `field/expressions.nim`, `compiler/pointwise.nim` |
| `sum`, `norm2`, `innerProduct` and `sliceSum` | `lattice/Lattice_reduction.h` | `field/reductions.nim`, `field/slices.nim` |
| `Cshift` | `cshift` | `comms/neighbours.nim` |
| Reusable stencils, and compressors that project a site before it is sent | `stencil` | `comms/neighbours.nim` |
| Shared memory and device IPC between the ranks of a node | `communicator/SharedMemoryMPI.cc` | `comms/communicator.nim`, `comms/comms_runtime.cpp`, `comms/comms_kernels.inc` |

Paths are relative to `Grid` in Grid's repository and to `src/qremix` in this one.

Grid is described in P. Boyle, A. Yamaguchi, G. Cossu and A. Portelli, "Grid: A next generation data parallel C++ QCD library", PoS LATTICE2015 (2016) 023, [arXiv:1512.03487](https://arxiv.org/abs/1512.03487).

The QrEmiX library does not include Grid or link to it. The comparison programs in `tests/grid` and `benchmarks` do, so executables built from them are also subject to Grid's license, the GNU General Public License, version 2.

## QEX

[QEX](https://github.com/jcosborn/qex) (Quantum EXpressions) is a Nim library by James C. Osborn and other contributors. Files that contain code from QEX carry its copyright notice. Both libraries use the MIT License, reproduced in [LICENSE](LICENSE).
