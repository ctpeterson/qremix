#[
file: src/qremix/backend/kernels.nim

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

## Kernels of the library's own. Each is a procedure that takes a pointer to
## its captures and an index. One whose exported name starts with
## `remix_device_` also runs on the device.

import qremix/backend/device
import qremix/backend/threads

export device, threads

const Grain* = 1024
  ## Fewer indices than this are not worth several threads.

template rangeOf*(T: typedesc; kernel: untyped): RangeBody {.untyped.} =
  ## A procedure that runs the kernel over a range of indices.
  block:
    proc runRange(env: ptr T; first, past: int) {.cdecl.} =
      var i = first
      while i < past:
        kernel(env, i)
        inc i
    cast[RangeBody](runRange)
