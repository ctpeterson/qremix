<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Packed complex matrix multiplication

This benchmark evaluates one dense 3 × 3 double-complex product per lattice site. The fixture checks all nine components of the global sum against the integral input matrices. Grid uses its AVX2 lattice expression and QrEmiX uses an ordinary matrix product in a packed host kernel.

```sh
python3 benchmarks/axpy/compare.py --operation matmul --threads 1 --cpus 6
```

On an Intel Core Ultra 7 270K Plus with GCC 15.2, the pinned AVX2 Grid build and an x86-64-v3 QrEmiX build produced the following medians. Each run used one MPI rank and one OpenMP worker pinned to core 6. Seven batches were timed after calibration. The single-worker timer measures thread CPU time to exclude preemption on a shared machine. Multiworker runs use elapsed wall time. Throughput counts 198 real floating-point operations per site.

| Lattice | Three fields | Grid ns/site | QrEmiX ns/site | Grid GFLOP/s | QrEmiX GFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4⁴ | 108 KiB | 4.85 | 8.40 | 40.86 | 23.57 |
| 8⁴ | 1.69 MiB | 7.57 | 8.94 | 26.16 | 22.16 |

Both working sets fit in this core's 3 MiB L2 cache. The compiler recognizes the resolved packed matrix product in `z[n] = x[n] * y[n]` and passes the three site addresses to a contiguous SIMD contraction. View and site checks still run. An output that aliases either input uses a temporary so that every term sees the matrix as it was before the assignment. Scalar and alternate-layout indexing use their ordinary mathematical operations.

The earlier generic nested product took about 25 ns/site. A contiguous lane loop eliminated a packed-complex function call per contraction term but still copied two 576-byte arguments and a 576-byte result per packed site. The direct-output lowering removes those three copies for distinct storage. The QrEmiX medians below come from separate seven-batch runs on the same core.

| QrEmiX kernel | 4⁴ ns/site | 8⁴ ns/site |
| --- | ---: | ---: |
| Packed values | 20.91 | 20.50 |
| Packed values with GCC cross-module LTO | 19.70 | 19.81 |
| Direct output | 8.40 | 8.94 |
| Direct output with GCC cross-module LTO | 8.37 | 8.72 |

The LTO experiment passed `-flto -O3 -march=x86-64-v3` through both MPI compiler wrappers at compile and link time. QrEmiX's default build uses direct output with ordinary compilation. The file `2026-12-09.jsonl` records the seven batch averages per lattice and implementation variant. CPU frequency, shared cache pressure and concurrent jobs can still affect CPU-time measurements. For example, Grid's 8⁴ medians across the initial and final runs ranged from 4.92 to 7.57 ns/site.
