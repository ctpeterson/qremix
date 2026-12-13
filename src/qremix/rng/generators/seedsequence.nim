#[
file: src/qremix/rng/generators/seedsequence.nim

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

## The C++ seed_seq mixing algorithm, [rand.util.seedseq]. The MT and RANLUX
## engines use four input words for a decomposition-independent site seed.

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

func siteWords*(seed, index: uint64): array[4, uint32] {.acceleratorInline.} =
  ## The low and high halves of the seed, then of the index
  [uint32(seed), uint32(seed shr 32), uint32(index), uint32(index shr 32)]

func expandSeed*[N, M: static[int]](
  words: var array[N, uint32];
  input: array[M, uint32]
) {.untyped, acceleratorInline.} =
  ## Fill the words from the input as std::seed_seq generates them.
  let
    t = if N >= 623: 11 elif N >= 68: 7 elif N >= 39: 5
        elif N >= 7: 3 else: (N - 1) div 2
    p = (N - t) div 2
    q = p + t
    rounds = max(N, M + 1)

  for i in 0..<N: words[i] = 0x8b8b8b8b'u32
  for k in 0..<rounds:
    let
      i = k mod N
      j = (i + p) mod N
      l = (i + q) mod N
      x = words[i] xor words[j] xor words[(i+N-1) mod N]
      a = 1664525'u32*(x xor (x shr 27))
    var b = a + uint32(i)
    if k == 0: b = a + uint32(M)
    elif k <= M: b += input[k-1]
    words[j] += a
    words[l] += b
    words[i] = b

  for k in rounds..<rounds+N:
    let
      i = k mod N
      j = (i + p) mod N
      l = (i + q) mod N
      x = words[i] + words[j] + words[(i+N-1) mod N]
      a = 1566083941'u32*(x xor (x shr 27))
      b = a - uint32(i)
    words[j] = words[j] xor a
    words[l] = words[l] xor b
    words[i] = b
