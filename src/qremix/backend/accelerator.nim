#[
file: src/qremix/backend/accelerator.nim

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

## The pragma of every procedure that a kernel for an accelerator calls:
##
##   proc dot(a, b: Vector[C, 3]): C {.acceleratorInline.} =
##
## A kernel for a GPU replaces each call of the procedure by its body, as
## with `accelerator_inline` of Grid (https://github.com/paboyle/Grid,
## Grid/threads/Accelerator.h; see ATTRIBUTION.md), which is a hint on GPUs
## and `always_inline` elsewhere. Here the device link step gives every
## procedure of a kernel but Nimony's small checks of indices `always_inline`,
## so that no device function grows to the size at which long branches can
## lose its return address on AMD GPUs. On a processor the
## pragma is Nimony's hint `inline`: forcing every call there copies whole
## algorithms into each of their callers, and makes building them some
## hundred times slower.
##
## A procedure that should stay a call on a processor adds `noinline`, which
## a kernel for a GPU ignores:
##
##   proc store[T](p: pointer; x: T) {.acceleratorInline, noinline.} =
##
## Building for a GPU fails at any procedure outside of Nimony's library,
## other than a hook such as `=destroy`, that a kernel calls without the
## pragma, or `inline`, which is the same to the compiler. Templates and
## iterators are inlined already and do not take it, and neither does a body
## so small that Nimony inlines it by itself, before the check.
##
## Nimony declares a procedure whose pragma is a template where it stands,
## after the other procedures of its module, so a procedure with this pragma
## comes after those with it that it calls. A module of QrEmiX, whose order
## is the reader's, declares the same pragma for itself instead:
##
##   {.pragma: acceleratorInline, inline.}

template acceleratorInline*(routine: untyped) {.
    plugin: "../compiler/acceleratorinline".}
  ## Replaces each call of the procedure by its body in kernels for GPUs
