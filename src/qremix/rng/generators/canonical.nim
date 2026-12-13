#[
file: src/qremix/rng/generators/canonical.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
]#

## Floating-point draws from an engine with a power-of-two output range.
## Combine two words in the order of C++ generate_canonical<double, 53>.

import qremix/backend/devicemath

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

func canonicalUniform*[R](r: var R): float64 {.untyped, acceleratorInline.} =
  ## Two draws, the first the less significant, as a real in [0, 1)
  let
    base = float64(R.high) + 1.0
    low = float64(r.next())
    high = float64(r.next())
  result = (low/base + high)/base
  if result >= 1.0: result = deviceNextAfter(1.0, 0.0)

func canonicalGaussian*[R](r: var R): float64 {.untyped.} =
  ## A standard normal variate by the Box-Muller transform, from two canonical
  ## uniform reals
  let
    u = canonicalUniform(r)
    angle = canonicalUniform(r)*6.283185307179586476925286766559
  deviceSqrt(-2.0*deviceLog1p(-u))*deviceCos(angle)
