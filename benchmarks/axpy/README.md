<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Double-precision lattice AXPY

Both programs evaluate `z = 0.75*x + y` over the same four-dimensional lattice on one MPI rank. The QrEmiX program uses public Nimony field views and a packed OpenMP loop. Grid uses its lattice expression evaluator with `LatticeRealD`. Each program initializes two inputs to 1.25 and 0.5, warms up, doubles the batch size until a batch takes at least 60 ms, times seven batches, and checks the full result against 1.4375 times the site count. Timings include opening and closing views and dispatching the work.

Run from the qremix root with the sibling grid-nimony-experiment AVX2 MPI build installed. Select a CPU set appropriate to the machine.

```sh
benchmarks/axpy/compare.py --cpus 20-23 --threads 1 4
```

## Measurement on 2026-12-09

Intel Core Ultra 7 270K Plus, OpenMP workers bound close on cores 20–23 (one efficiency-core cluster), one MPI rank. Other MPI work occupied the performance cores during this run and shared the memory system. Grid commit `02d708318158853a53f55814d3a62879d59bf0cf` used GCC 15 with AVX2 and FMA. QrEmiX used the patched Nimony pin `8510a6a58126017dbf261cf6d3d005e8ef0798fb` with GCC 15 and `--cpu-arch x86-64-v3`. Both used four f64 lanes per word.

| Lattice | Workers | Grid ns/site | QrEmiX ns/site | Grid GB/s | QrEmiX GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16⁴ | 1 | 0.287 | 0.166 | 83.56 | 144.68 |
| 16⁴ | 4 | 0.129 | 0.121 | 185.90 | 198.00 |
| 48⁴ | 1 | 2.617 | 2.349 | 9.17 | 10.22 |
| 48⁴ | 4 | 1.432 | 1.294 | 16.76 | 18.55 |

Numbers use the median time per AXPY and count 24 logical bytes per site from two loads and one store. The three fields occupy 1.5 MiB for 16⁴ and 121.5 MiB for 48⁴. The machine's last-level cache is 36 MiB. The CPU runtime dispatches one contiguous range per OpenMP worker. The QrEmiX loop disassembles to a 256-bit `vmovupd` load, a `vfmadd213pd` with a memory operand, and a `vmovupd` store per four sites. All seven batch averages per case, in seconds per AXPY, are recorded in `2026-12-09.jsonl`.
