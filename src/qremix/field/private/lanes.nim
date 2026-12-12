#[
file: src/qremix/field/private/lanes.nim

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

## Arithmetic on the lanes of a packed word. On a processor the lanes of a word
## stay together in a vector register. Compilers cannot be relied on to do that
## with loops over the lanes, because they decide what stays in registers before
## they unroll the loops.

import qremix/backend/target

# These set the n lanes from z on, lane by lane: z = x, z = -x, z = x + y and
# so on. The product forms are z = z + x*y and z = z - x*y.

proc fillLanes*[T](
  n: int;
  z: ptr T;
  x: T
) {.importc: "qremix_fill", header: "${path}/lanes.h", noSideEffect.}

proc negateLanes*[T](
  n: int;
  z: ptr T,
  x: ptr T
) {.importc: "qremix_negate", header: "${path}/lanes.h", noSideEffect.}

proc addLanes*[T](
  n: int;
  z: ptr T,
  x: ptr T,
  y: ptr T
) {.importc: "qremix_add", header: "${path}/lanes.h", noSideEffect.}

proc subtractLanes*[T](
  n: int;
  z: ptr T,
  x: ptr T,
  y: ptr T
) {.importc: "qremix_subtract", header: "${path}/lanes.h", noSideEffect.}

proc multiplyLanes*[T](
  n: int;
  z: ptr T,
  x: ptr T,
  y: ptr T
) {.importc: "qremix_multiply", header: "${path}/lanes.h", noSideEffect.}

proc divideLanes*[T](
  n: int;
  z: ptr T,
  x: ptr T,
  y: ptr T
) {.importc: "qremix_divide", header: "${path}/lanes.h", noSideEffect.}

proc addProductLanes*[T](
  n: int;
  z: ptr T,
  x: ptr T,
  y: ptr T
) {.importc: "qremix_add_product", header: "${path}/lanes.h", noSideEffect.}

proc subtractProductLanes*[T](
  n: int;
  z: ptr T,
  x: ptr T,
  y: ptr T
) {.
  importc: "qremix_subtract_product", header: "${path}/lanes.h", noSideEffect
.}

# Lane i of z is lane (i + offset) mod n of x if rotated, else lane i xor
# offset. n has to be a power of two.
proc permuteLanes*[T](
  n: int;
  z: ptr T,
  x: ptr T;
  offset: int;
  rotated: bool
) {.importc: "qremix_permute", header: "${path}/lanes.h", noSideEffect.}

template fillsRegisters*(n: static[int]): bool {.untyped.} =
  ## Whether the lanes are some number of vector registers
  remixBackend == "cpu" and n > 1 and (n and (n - 1)) == 0

template unrolled*(i: untyped; n: static[int]; body: untyped) {.untyped.} =
  ## The body for each i in 0..<n. In the first few i is a constant, so that
  ## the parts of small tensors can stay in registers too.
  when n > 0:
    block:
      const i = 0
      body
  when n > 1:
    block:
      const i = 1
      body
  when n > 2:
    block:
      const i = 2
      body
  when n > 3:
    block:
      const i = 3
      body
  for rest in 4..<n:
    let i = rest
    body
