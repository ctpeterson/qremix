#[
file: src/qremix/rng/sitevalues.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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

## Sample one scalar or tensor from a mutable stream. Complex values draw
## their real component first. Nested arrays, vectors and matrices draw in
## index order, so stream position is independent of lattice storage layout.
## The component order follows QEX's rng/distributionUtils.nim.

import qremix/field/tensors

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

func drawInto[T: SomeFloat|Half; R](
  x: var T;
  r: var R;
  normal: bool
) {.untyped, acceleratorInline.} =
  if normal: x = convertPrecision(T, r.gaussian())
  else: x = convertPrecision(T, r.uniform())

func drawInto[P: static[int]; R](
  x: var Real[P];
  r: var R;
  normal: bool
) {.untyped, acceleratorInline.} =
  drawInto(x.value, r, normal)

func drawInto[P: static[int]; R](
  x: var Complex[P];
  r: var R;
  normal: bool
) {.untyped, acceleratorInline.} =
  drawInto(x.re, r, normal)
  drawInto(x.im, r, normal)

func drawInto[T, R; N: static[int]](
  x: var Vector[T, N];
  r: var R;
  normal: bool
) {.untyped, acceleratorInline.} =
  for i in 0..<N: drawInto(x.data[i], r, normal)

func drawInto[T, R; N: static[int]](
  x: var Matrix[T, N];
  r: var R;
  normal: bool
) {.untyped, acceleratorInline.} =
  for i in 0..<N:
    for j in 0..<N: drawInto(x.data[i][j], r, normal)

func drawInto[T, R; N: static[int]](
  x: var array[N, T];
  r: var R;
  normal: bool
) {.untyped, acceleratorInline.} =
  for i in 0..<N: drawInto(x[i], r, normal)

func uniform*[T, R](x: var T; r: var R) {.untyped, acceleratorInline.} =
  ## Fill one site value, drawing one uniform variate per real component.
  drawInto(x, r, false)

func gaussian*[T, R](x: var T; r: var R) {.untyped, acceleratorInline.} =
  ## Fill one site with Gaussian draws in the same component order as uniform.
  drawInto(x, r, true)
