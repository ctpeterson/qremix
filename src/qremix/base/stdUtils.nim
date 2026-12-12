#[
file: src/qremix/base/stdUtils.nim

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

## Integer factorization and grid construction for lattice setup.

import std/assertions

func factor*(n: int): seq[int] =
  ## Return prime factors in ascending order, preceded by -1 for negatives.
  ## Zero and one have singleton representations.
  var
    remaining = if n < 0: uint64(-(n + 1)) + 1 else: uint64(n)
    divisor = 2'u64
  result = @[]
  if n < 0: result.add(-1)
  if remaining < 2:
    result.add(int(remaining))
    return
  while divisor <= remaining div divisor:
    while remaining mod divisor == 0:
      result.add(int(divisor))
      remaining = remaining div divisor
    divisor = if divisor == 2: 3'u64 else: divisor + 2
  if remaining > 1: result.add(int(remaining))

func getDivisors*[T: SomeInteger](n: T): seq[T] {.untyped.} =
  ## List the positive divisors in numerical order.
  var
    large: seq[T] = @[]
    i = T(1)
  assert n > 0
  result = @[]
  while i <= n div i:
    if n mod i == 0:
      result.add(i)
      if i != n div i: large.add(n div i)
    inc i
  for j in countdown(large.len - 1, 0): result.add(large[j])

func product*[T](x: openArray[T]): T {.untyped.} =
  result = T(1)
  for v in x: result *= v

func latticeFromLocalLatticeImpl*[T: SomeInteger](
  gl: var openArray[T];
  ll: openArray[T];
  nrank: int
) {.untyped.} =
  ## Distribute the rank factors cyclically, starting with the largest
  ## factor on the last dimension.
  let factors = factor(nrank)
  var axis = ll.len - 1
  assert gl.len == ll.len and ll.len > 0 and nrank > 0
  for i in 0..<ll.len:
    assert ll[i] > 0
    gl[i] = ll[i]
  for i in countdown(factors.len - 1, 0):
    assert uint64(gl[axis]) <= uint64(high(T)) div uint64(factors[i])
    gl[axis] *= T(factors[i])
    if axis == 0: axis = ll.len - 1
    else: dec axis

func latticeFromLocalLattice*[N: static[int]; T: SomeInteger](
  ll: array[N, T];
  nrank: int
): array[N, T] {.untyped.} =
  ## The global lattice of nrank ranks with this local lattice each, as
  ## latticeFromLocalLatticeImpl lays them out
  result = default(array[N, T])
  latticeFromLocalLatticeImpl(result, ll, nrank)

func latticeFromLocalLattice*[T: SomeInteger](
  ll: seq[T];
  nrank: int
): seq[T] {.untyped.} =
  ## The same for a lattice of any number of dimensions
  result = newSeq[T](ll.len)
  latticeFromLocalLatticeImpl(result, ll, nrank)
