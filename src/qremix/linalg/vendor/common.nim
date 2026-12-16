#[
file: src/qremix/linalg/vendor/common.nim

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

## What the vendor libraries of both GPU backends share: the numbers they
## compute with, how a product takes a matrix, and the stream that QrEmiX's
## kernels run in.

import qremix/backend/device
import qremix/field/tensors

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  MatrixForm* = enum
    ## How a product takes a matrix: as it is, transposed, or adjoined
    Plain, Transposed, Adjoined

type LibraryElement* = Real[S] | Real[D] | Complex[S] | Complex[D]
  ## The numbers that the vendor's routines compute with

func unit*[P: static[int]](
  t: typedesc[Real[P]]
): Real[P] {.acceleratorInline.} =
  ## The number one of type t
  makeReal[P](1)

func unit*[P: static[int]](
  t: typedesc[Complex[P]]
): Complex[P] {.acceleratorInline.} = makeComplex[P](1)

proc kernelStream*(): Address =
  ## The driver's handle of the stream that QrEmiX's kernels run in. A vendor
  ## routine started there runs after the kernels before it and before those
  ## after it.
  mainStream().driverHandle
