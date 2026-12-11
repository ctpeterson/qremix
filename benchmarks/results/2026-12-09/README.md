<!-- Copyright (c) 2026 Curtis Taylor Peterson. MIT License; see LICENSE. -->

# Measurements of 2026-12-09

The first measurements, of two programs that [algebra](../../qremix/algebra.nim) has replaced. Both ran on one rank with AVX2. Other work ran on the computer at the time. The files have every batch, in seconds per call.

`axpy.jsonl` has `z = 0.75*x + y` of real fields. The best of the four cases, 48⁴ on four cores, took 1.432 ns per site in Grid and 1.294 in QrEmiX.

`matmul.jsonl` has the product of two fields of 3×3 complex matrices on one core. It took 4.85 ns per site in Grid and 8.40 in QrEmiX at 4⁴, and 7.57 and 8.94 at 8⁴. QrEmiX has since become faster than Grid here.
