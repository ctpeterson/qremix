#[
file: src/qremix/base/hyper.nim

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

## Dimension-zero-fastest indexing for standalone coordinate buffers.

import std/assertions

func lexIndex*[T, U: SomeInteger](
  x: openArray[T];
  size: openArray[U]
): int {.untyped.} =
  ## Convert an in-bounds coordinate to its contiguous scalar index,
  ## x[0] + size[0]*(x[1] + size[1]*(x[2] + ...)).
  assert x.len == size.len
  result = 0
  for i in countdown(x.len - 1, 0):
    assert size[i] > 0 and x[i] >= 0 and uint64(x[i]) < uint64(size[i])
    assert uint64(size[i]) <= uint64(high(int))
    let
      extent = int(size[i])
      coord = int(x[i])
    assert result <= (high(int) - coord) div extent
    result = result*extent + coord

proc lexCoord*[T, U, I: SomeInteger](
  x: var openArray[T];
  k: I;
  size: openArray[U]
) {.untyped.} =
  ## Invert lexIndex in the supplied coordinate buffer.
  assert x.len == size.len and k >= 0
  var rest = uint64(k)
  for i in 0..<x.len:
    assert size[i] > 0
    let
      extent = uint64(size[i])
      coord = rest mod extent
    assert coord <= uint64(high(T))
    x[i] = T(coord)
    rest = rest div extent
  assert rest == 0
