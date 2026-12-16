<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Evaluating field expressions and reducing register spills

## CPU expressions

The packed complex matrix product now writes each entry as soon as its dot product is complete, unless the destination overlaps an input. The latter case still needs a temporary. With clang, six threads and one rank, the best of seven batches of `c = a*b` in [algebra](../../qremix/algebra.nim) fell from 6.83 to 3.11 µs at 8⁴ and from 101 to 86 µs at 16⁴. These are separate builds of the same benchmark during a session with other builds running. They isolate the matrix-product change.

Packed updates such as `p = a*f + b*p` can also store one component at a time. In isolated momentum and Wilson vector updates, the generated loops went from 58 and 18 vector stores to the stack to zero with clang. At 16⁴ on one thread the best times went from 3920 to 3322 µs for momentum and from 640 to 594 µs for the Wilson vector. At 8⁴ the clang momentum time rose from 82.7 to 85.4 µs.

### Instruction scheduling

These are static counts of spills reported by clang on identical generated C, changing only the scheduler. The force and plaquette totals include the helpers called by each loop, counted once each. For example, the default force has 368 spills in the kernel body and another 19 in its callees. The product counts include the branch that handles overlapping inputs. Clang reported no spills in the separate direct-store routine.

| LLVM option passed with `-mllvm` | Product before | Product after | Force | Plaquette |
|---|---:|---:|---:|---:|
| Default | 34 | 35 | 387 | 200 |
| `-enable-misched=false` | 26 | 26 | 278 | 177 |
| `-misched-prera-direction=topdown` | 28 | 26 | 274 | 172 |
| `-misched-prera-direction=bidirectional` | 37 | 36 | 384 | 204 |
| `-misched=ilpmin` | 29 | 30 | 314 | 187 |
| `-pre-RA-sched=list-ilp` | 45 | 45 | 405 | 230 |

The force and plaquette counts were identical before and after the product change. The options were used only for diagnosis. For example, the top-down schedule reduced force spills but also changed the mix of reloads. The count alone cannot predict throughput.

## Gauge force

[The comparison](../../qremix/force.nim) uses the same shift order and a single halo exchange in both versions. Materializing intermediate matrix products takes two reusable fields and 56 passes over the lattice. The squared norm of the difference was zero in every run. Each time is the median of the best of seven batches in three independent runs, in microseconds.

| Threads | Volume | Fused | Unfused | Unfused / fused |
|---:|---:|---:|---:|---:|
| 1 | 8⁴ | 1124.74 | 1525.95 | 1.36 |
| 1 | 16⁴ | 23984.71 | 100303.84 | 4.18 |
| 6 | 8⁴ | 197.69 | 337.10 | 1.71 |
| 6 | 16⁴ | 4077.44 | 13600.39 | 3.34 |

## CPU comparison with Grid

All seven benchmark programs ran twice at 8⁴ and 16⁴, double precision, one MPI rank, six threads, clang and clang++ 21, AVX2. Grid used MPI, OpenMP, FMA and unrolled Dslash. The first pass linked the required Grid objects while the library was being built. The second linked the completed archive. All 17 shared numerical results agreed within the benchmark tolerances on both passes at both sizes.

With a 5% tie band, QrEmiX was faster in both passes for 23 of the 32 common timings at each size. Grid was faster in both passes for six at each size. The classification was stable for 30 timings at 8⁴ and 29 at 16⁴. These runs include packed products and componentwise updates and precede the clover change below.

## HIP clover

The topological charge uses the three complementary pairs of planes xy/zt, xz/yt and xt/yz with signs +, −, +. For the real Frobenius inner product and the four-plaquette sum C, the field strength is (C − C†)/8. Moving one projection onto the other factor gives

```
redot((A − A†)/8, (B − B†)/8) = redot(A − A†, B)/32.
```

Each row times the whole topological charge computation on 16⁴ with one rank. The counts are for its clover kernel alone. The times are the best of seven batches after warm-up. All variants used 192 vector registers per lane. No launch bounds changed.

| Variant | VGPR spills | Scratch bytes/lane | Shared bytes/block | µs |
|---|---:|---:|---:|---:|
| Original | 506 | 1740 | 0 | 1799 |
| Contract each pair immediately | 445 | 1440 | 0 | 1808 |
| Contract only the diagonal and upper triangle | 532 | 1836 | 0 | 1792 |
| Loop over all six planes | 430 | 1316 | 0 | 2144 |
| Loop over pairs | 247 | 808 | 0 | 1826 |
| Loop over pairs and use the upper triangle | 255 | 828 | 0 | 1813 |
| Loop over pairs and project once | 255 | 828 | 0 | 1794 |
| Also stage the first matrix in shared memory | 546 | 1240 | 36864 | 1861 |

[The benchmark](../../qremix/links.nim) now loops over pairs and projects once. The change roughly halved spills with little change in GPU time. Shared memory was tested only in generated device code. An initial baseline run with highly scattered batches was repeated alongside the pair loop.

A separate run of the final code took 1792 µs on the GPU. Its topological charge differed from the original by less than 10⁻¹⁷. On six CPU threads the charge took 319 µs at 8⁴ and 6108 µs at 16⁴, compared with 396 and 6915 µs before the clover change. Both final CPU charges were within 5 × 10⁻¹⁶ of Grid's.

## An 8×8 exponential across lanes

A separate HIP prototype divides a packed word of four complex single-precision matrices among 32 lanes. Lane 4i + s owns row i of matrix s. It gets row k of the right operand from lane 4k + s by a shuffle. Each matrix shares a norm and a squaring count across its eight lanes. The prototype uses the library's degree-nine polynomial for exp(x) − 1 followed by squaring.

The comparison uses the same packed inputs, a generated QrEmiX site kernel and the patched compiler below. Inputs are traceless antihermitian matrices of varying norms. Each GPU result was checked against the host site kernel at 256 and 65,536 sites, with no relative Frobenius errors over 10⁻⁴ in 16 runs. The table gives median kernel times at 65,536 sites after dropping the first pair. Launch order alternated, and transfers and host checks were outside the timing.

| Product loop | VGPRs | VGPR spills | Scratch bytes/lane | Site µs | Row µs | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Fully unrolled | 192 | 87 | 348 | 1544 | 664 | 2.33× |
| Rolled inner dimension | 101 | 0 | 0 | 1530 | 745 | 2.05× |

The site kernel used 192 VGPRs, spilled 997 and needed 2532 bytes of scratch per lane. The faster row kernel still spilled. These results cover one operation, size and precision. The prototype remains separate from the field dispatcher.

## GFX12 compiler check

A local build of ROCm clang with the scheduler change from [LLVM PR 248078](https://github.com/llvm/llvm-project/pull/248078) passed the upstream machine-instruction regression test. The compiler drops a last-use hint when scheduling moves that reload ahead of another overlapping one. An isolated QrEmiX build with the size guard lifted passed `texponentiallarge`, `texponentialtangents`, `texpderivatives` and `tlogarithmscenter`. The single-precision dense su(8) relative error per unit norm was 3.13 × 10⁻⁸ against a tolerance of 6 × 10⁻⁶. The installed compiler is unchanged. The normal GFX12 and unspecified-architecture HIP builds keep the 7 × 7 limit.
