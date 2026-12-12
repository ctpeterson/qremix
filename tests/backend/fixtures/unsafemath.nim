#[
file: tests/backend/fixtures/unsafemath.nim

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

## A stateful helper used by the kernel rejection tests.

type IntFunction* = proc(x: int): int {.nimcall, noSideEffect.}

var calls: int

proc countCall*(x: float64): float64 =
  ## Return x and count the call in a global variable, which kernels reject.
  {.cast(assumeSync).}: calls += 1
  x

# The process id, from a C function with no device implementation.
func hostProcess*(): int32 {.importc: "getpid", header: "<unistd.h>".}

func recursiveSum*(n: int): int {.noinline.} =
  ## The sum 0 + 1 + ... + n by recursion, which kernels reject.
  if n == 0: return 0
  n + recursiveSum(n - 1)

func successor*(x: int): int = x + 1

func invoke*(f: IntFunction; x: int): int =
  ## Call f through a procedure value. Kernels reject such indirect calls.
  f(x)
