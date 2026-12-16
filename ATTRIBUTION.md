<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Attribution

QrEmiX builds on two lattice field theory libraries, Grid and QEX. Its reduction loops take ideas from Kokkos, and its axial stencil construction draws on QUDA and PETSc.

## Grid

[Grid](https://github.com/paboyle/Grid) is a C++ library by Peter Boyle, Azusa Yamaguchi, Guido Cossu, Antonin Portelli and other contributors. Much of QrEmiX's design, and many of its names, come from Grid:

| What QrEmiX takes from Grid | Where Grid has it | Where QrEmiX has it |
| --- | --- | --- |
| Dividing a rank's sites among virtual nodes, one for each SIMD lane, and the AoSoA storage this gives | `cartesian`, `lattice` | `layout/geometry.nim` |
| Checkerboarded lattices with a mask and a halved dimension | `cartesian/Cartesian_red_black.h` | `layout/geometry.nim` |
| `pickCheckerboard` and `setCheckerboard` | `lattice/Lattice_transfer.h` | `field/transfers.nim` |
| Nested vectors and matrices whose innermost elements are SIMD words | `tensors`, `simd` | `field/tensors.nim` |
| Deriving a site's scalar and packed types from one another | `tensors/Tensor_traits.h` | `compiler/typefn.nim` |
| Views that open a field for reading, writing or overwriting, and keep its host and device copies coherent | `lattice/Lattice_view.h`, `allocator` | `backend/execution.nim`, `backend/memory.nim` |
| Keeping freed device memory for later allocations of the same size, and moving the fields unused for longest off a full device | `allocator` | `backend/memory.nim` |
| Site loops with one body for CPUs and GPUs (`accelerator_for`) | `threads/Accelerator.h` | `compiler/parallel.nim`, `compiler/outline.nim`, `backend/threads.nim` |
| Marking every function that kernels call to be inlined (`accelerator_inline`) | `threads/Accelerator.h` | `backend/accelerator.nim`, `compiler/acceleratorinline.nim`, `compiler/deviceclosure.nim` |
| Loops that handle whole SIMD words on a CPU and single lanes on a GPU (`coalescedRead`) | `tensors/Tensor_SIMT.h` | `compiler/parallel.nim`, `field/fieldaccess.nim` |
| Whole-field expressions evaluated in one loop | `lattice/Lattice_ET.h` | `field/expressions.nim`, `compiler/pointwise.nim` |
| Comparisons that give a mask for each site, taking each site's value by a mask as Grid's `where` does, and `LatticeCoordinate` | `lattice/Lattice_comparison.h`, `lattice/Lattice_where.h`, `lattice/Lattice_coordinate.h` | `field/tensors/masks.nim`, `field/expressions.nim`, `compiler/remixstatements.nim` |
| `sum`, `norm2`, `innerProduct` and `sliceSum` | `lattice/Lattice_reduction.h` | `field/reductions.nim`, `field/slices.nim` |
| `Cshift` | `cshift` | `comms/neighbours.nim` |
| Five-dimensional lattices made from four-dimensional ones, coarse lattices whose sites are blocks, and `blockSum`, `blockInnerProduct`, `blockProject` and `blockPromote` | `qcd/utils/SpaceTimeGrid.h`, `lattice/Lattice_transfer.h` | `layout/geometry.nim`, `field/mappedsites.nim`, `field/blockreductions.nim`, `field/blocks.nim` |
| The configured MT19937, RANLUX48, SITMO and MILC v7 engines | `lattice/Lattice_rng.h`, `sitmo_rng/sitmo_prng_engine.hpp`, `milc_rng/MilcRng.h` | `rng/generators/mt19937.nim`, `rng/generators/ranlux48.nim`, `rng/generators/sitmo.nim`, `rng/generators/milc.nim` |
| Storing an engine per lattice site and advancing it as tensor components are filled | `lattice/Lattice_rng.h` | `rng/randomfields.nim` |
| Testing both a single engine and round-robin lattice streams with TestU01 | `tests/testu01/Test_smallcrush.cc` | `tests/rng/testu01/words.nim`, `tests/rng/testu01/battery.c` |
| Device-resident per-outer-site stencil entries, local and halo offsets, and lane permutations | `stencil/Stencil.h`, `stencil/GeneralLocalStencil.h`, `tensors/Tensor_SIMT.h` | `comms/stencilaccess.nim`, `comms/routes.nim` |
| Reading SciDAC, ILDG and NERSC files with the headers and checksums that Grid gives them | `parallelIO` | `io/formats/scidac.nim`, `io/formats/nersc.nim` |
| Compressors that project a site before it is sent | `stencil` | `comms/neighbours.nim`, `comms/projections.nim` |
| Directional half-spinor projection | `qcd/spin/TwoSpinor.h` | `field/sitefields.nim` |
| Shared memory and device IPC between the ranks of a node | `communicator/SharedMemoryMPI.cc` | `comms/communicator.nim`, `comms/job.nim`, `comms/packets.nim`, `backend/device.nim` |
| Gauge groups and their representations as parameters of a type, and the compact symplectic group with its Ω | `qcd/utils/GaugeGroup.h`, `qcd/utils/GaugeGroupTwoIndex.h`, `qcd/utils/Sp2n.impl.h` | `field/groups/sets.nim` |
| The generators of SU(n) and Sp(2n), their order and normalization, and projection onto a Lie algebra | `qcd/utils/SUn.impl.h`, `qcd/utils/Sp2n.impl.h`, `qcd/utils/GaugeGroup.h`, `tensors/Tensor_Ta.h` | `linalg/algebrabases.nim`, `linalg/generators.nim`, `linalg/algebraprojections.nim` |
| The adjoint and two-index representations and their bases | `qcd/utils/SUnAdjoint.h`, `qcd/utils/GaugeGroupTwoIndex.h` | `linalg/representations.nim`, `linalg/representationmaps.nim`, `linalg/representationkernels.nim` |
| The indexing of SU(2) subgroups, and extracting and inserting them | `qcd/utils/SUn.impl.h` | `linalg/subgroups.nim` |
| Gaussian Lie algebra elements, the momenta of hybrid Monte Carlo, and their normalization | `qcd/utils/GaugeGroup.h` | `linalg/random.nim` |
| Hermitian eigenvalues in closed form, Jacobi eigensystems and singular values, Hermitian square roots, and the polar decomposition with its derivatives and the HISQ force filter, from Grid-HISQ's fork of Grid | `qcd/utils/MatrixMath.h` and `qcd/utils/UnitaryProjection.h` in Grid-HISQ | `linalg/eigensystems.nim`, `linalg/hermitian.nim`, `linalg/polar.nim`, `linalg/scalars.nim` |
| Projection onto a gauge group, SU(n) by removing the phase of the determinant, and the group tags that select it | `qcd/utils/GaugeGroup.h`, `qcd/utils/SUn.impl.h`, `qcd/utils/Sp2n.impl.h` | `linalg/groupprojections.nim` |
| One handle of the vendor's BLAS and its batched GEMM on lattice data | `algorithms/blas/BatchedBlas.h` | `linalg/vendor/batched.nim` |

Library paths are relative to `Grid` in Grid's repository and to `src/qremix` in this one. Test paths start at each repository’s root.

Grid is described in P. Boyle, A. Yamaguchi, G. Cossu and A. Portelli, "Grid: A next generation data parallel C++ QCD library", PoS LATTICE2015 (2016) 023, [arXiv:1512.03487](https://arxiv.org/abs/1512.03487).

The QrEmiX library does not include Grid or link to it. The comparison programs in `tests/grid`, `tests/rng/reference/grid_engines.cpp` and `benchmarks` do, so executables built from them are also subject to Grid's license, the GNU General Public License, version 2.

## QEX

[QEX](https://github.com/jcosborn/qex) (Quantum EXpressions) is a Nim library by James C. Osborn and other contributors. Files that contain code from QEX carry its copyright notice. Both libraries use the MIT License, reproduced in [LICENSE](LICENSE).

The derivatives of the exponential in `src/qremix/linalg/expderivatives.nim` are adapted from Xiao-Yong Jin's routines in QEX's `src/maths/groupOps.nim` (`diffExp`, `diffDiffExp`, `expProjMulLogJac`).

The following files carry the QEX notice. When moving or porting QEX code,
update its entry here along with the file header.

| Directory | Files with the QEX notice |
| --- | --- |
| `src` | `qremix.nim` |
| `src/qremix` | `base.nim`, `field.nim`, `io.nim`, `layout.nim`, `rng.nim` |
| `src/qremix/base` | `hyper.nim`, `parametertext.nim`, `params.nim`, `profile.nim`, `stdUtils.nim`, `xml.nim` |
| `src/qremix/base/deps` | `parambindings.nim` |
| `src/qremix/comms` | `comms.nim`, `gather.nim`, `node.nim` |
| `src/qremix/field` | `reductions.nim`, `sitefields.nim`, `tensors.nim` |
| `src/qremix/field/tensors` | `elementary.nim` |
| `src/qremix/io` | `crc32.nim` |
| `src/qremix/io/formats` | `arrays.nim`, `modfile.nim` |
| `src/qremix/linalg` | `expderivatives.nim`, `exponentials.nim`, `inverses.nim` |
| `src/qremix/layout` | `transfers.nim` |
| `src/qremix/rng` | `distribution.nim`, `randomfields.nim`, `sitestreams.nim`, `sitevalues.nim` |
| `src/qremix/rng/generators` | `adapters.nim`, `counterstream.nim`, `milc.nim`, `mrg32k3a.nim`, `philox4x64.nim`, `threefry4x64.nim` |
| `tests/base` | `tparams.nim` |
| `tests/io` | `tarrayvalidation.nim` |
| `tests/rng` | `tlegacyrng.nim`, `trandom.nim` |
| `tests/rng/reference` | `philox4x64_ref.cpp`, `threefry4x64_ref.cpp` |

## Kokkos

[Kokkos](https://github.com/kokkos/kokkos) is a C++ library for parallel programs that run on many kinds of processors, by Christian R. Trott, H. Carter Edwards, Daniel Sunderland and other contributors. Grid's views and site loops, which QrEmiX's follow, resemble those of Kokkos. What QrEmiX takes from its `parallel_reduce` is that a loop gives a result, that a reduction has a value to begin with and a way to join two results, and that one loop may have several results. `field/loopreductions.nim`, `compiler/parallel.nim` and `compiler/outline.nim` have no code from Kokkos.

## Axial stencils

Two designs informed the axial halo schedule in [QrEmiX's stencil routes](src/qremix/comms/routes.nim). QrEmiX computes the union of the physical planes requested from each peer for arbitrary periodic axial displacements. The implementation is original and contains no code from either project.

| Project | Design and upstream source | Where QrEmiX has it |
| --- | --- | --- |
| QUDA | The [QUDA developers](https://github.com/lattice/quda) use a shared face halo for hops of different lengths. The [improved staggered kernel](https://github.com/lattice/quda/blob/c1224c5881a3cd947952de7ebf817319b9a6af61/include/kernels/dslash_staggered.cuh#L195-L241) reads both one-hop and three-hop spinors from it. | `comms/routes.nim` |
| PETSc | The [PETSc Development Team](https://petsc.org/) distinguishes axial from diagonal communication. [DMDA_STENCIL_STAR](https://petsc.org/main/manualpages/DMDA/DMDA_STENCIL_STAR/) uses the faces of a subdomain and omits corner neighbours in the [distributed array setup](https://petsc.org/release/src/dm/impls/da/da3.c.html). | `comms/routes.nim` |

## Random number generators and statistical tests

- The QEX streams and counted/concatenated generator adapters follow James C. Osborn and the QEX contributors. Philox and Threefry are the Random123 algorithms of John K. Salmon, Mark A. Moraes, Ron O. Dror and David E. Shaw. The counter stream retains QEX's seed mapping and draw order. Pierre L’Ecuyer introduced MRG32k3a in *Good Parameter Sets for Combined Multiple Recursive Random Number Generators*, Operations Research 47 (1999), 159–164. [QEX RNG sources](https://github.com/jcosborn/qex/tree/3a8932762f621bfab722fb51b8c48586a1fca56f/src/rng) · [Random123](https://www.thesalmons.org/john/random123/)
- The Philox and Threefry C++ reference programs compile against D. E. Shaw Research’s Random123 headers. [Random123 notice and terms](licenses/Random123.txt) · [Upstream license](https://github.com/DEShawResearch/random123/blob/v1.14.0/LICENSE)
- MILC's generator is due to the MILC Developers and Contributors. The v7 stream follows the original MILC recurrence and is checked against Curtis Taylor Peterson's Grid-HISQ adapter. The source carries both the MILC and QEX notices. [MILC notice and terms](licenses/MILC.txt) · [Grid-HISQ reference](https://github.com/ctpeterson/Grid-HISQ/blob/02d708318158853a53f55814d3a62879d59bf0cf/Grid/milc_rng/MilcRng.h)
- The SITMO PRNG v5 is by M.A. (Thijs) van den Berg. QrEmiX uses its key packing, word order and Grid's high-counter site selection with the existing Threefry permutation. [SITMO notice and terms](licenses/SITMO.txt) · [Grid's SITMO engine](https://github.com/ctpeterson/Grid-HISQ/blob/02d708318158853a53f55814d3a62879d59bf0cf/Grid/sitmo_rng/sitmo_prng_engine.hpp)
- MT19937 is due to Makoto Matsumoto and Takuji Nishimura. RANLUX is due to Martin Lüscher and uses subtract-with-borrow arithmetic. The Nimony implementations follow the C++ standard's engine and discard-block definitions. The regression vectors use the C++ standard library and the two Grid-HISQ reference headers. [C++ engine parameters](https://eel.is/c++draft/rand.predef) · [C++ seed sequence](https://eel.is/c++draft/rand.util.seedseq)
- TestU01 is the statistical test library by Pierre L'Ecuyer and Richard Simard. The external test harness follows the standalone and round-robin site modes of Peter Boyle's Grid driver. The test batteries are supplied by a separately installed TestU01. [TestU01](https://github.com/umontreal-simul/TestU01-2009) · [Grid test driver](https://github.com/ctpeterson/Grid-HISQ/blob/02d708318158853a53f55814d3a62879d59bf0cf/tests/testu01/Test_smallcrush.cc)
