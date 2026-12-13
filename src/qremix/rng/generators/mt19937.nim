#[
file: src/qremix/rng/generators/mt19937.nim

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

## Matsumoto and Nishimura's 32-bit MT19937, specified by C++ [rand.eng.mers].
## Grid selects std::mt19937 (https://github.com/paboyle/Grid).
## See ATTRIBUTION.md for the algorithm and reference implementation.

import qremix/rng/generators/canonical
import qremix/rng/generators/seedsequence

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const
  Size = 624
  TopBit = 0x80000000'u32

type Mt19937* = object
  words: array[Size, uint32]
  pos: int

func seedScalar*(r: var Mt19937; seed: uint32) =
  ## Match construction of std::mt19937 from a single integer.
  r.words[0] = seed
  for i in 1..<Size:
    let x = r.words[i-1]
    r.words[i] = 1812433253'u32*(x xor (x shr 30)) + uint32(i)
  r.pos = Size

func seedSequence*[M: static[int]](
  r: var Mt19937;
  input: array[M, uint32]
) {.untyped.} =
  ## Match std::mt19937 seeded with a std::seed_seq of these words.
  expandSeed(r.words, input)
  var bits = r.words[0] and TopBit
  for i in 1..<Size: bits = bits or r.words[i]
  if bits == 0: r.words[0] = TopBit
  r.pos = Size

func seedIndep*[I, J: SomeInteger](
  r: var Mt19937;
  seed: I;
  index: J
) {.untyped.} =
  ## Seed the stream of a site with the seed_seq of `seed` and `index`.
  r.seedSequence(siteWords(uint64(seed), uint64(index)))

func high*(r: typedesc[Mt19937]): uint = uint(high(uint32))

func next*(r: var Mt19937): uint {.acceleratorInline.} =
  if r.pos == Size:
    for i in 0..<Size:
      let y = (r.words[i] and TopBit) or (r.words[(i+1) mod Size] and
              0x7fffffff'u32)
      var v = r.words[(i+397) mod Size] xor (y shr 1)
      if (y and 1) != 0: v = v xor 0x9908b0df'u32
      r.words[i] = v
    r.pos = 0
  var x = r.words[r.pos]
  inc r.pos
  x = x xor (x shr 11)
  x = x xor ((x shl 7) and 0x9d2c5680'u32)
  x = x xor ((x shl 15) and 0xefc60000'u32)
  uint(x xor (x shr 18))

func skip*(r: var Mt19937; count: uint64) =
  for i in 0'u64..<count: discard r.next()

func integer*(r: var Mt19937): int = int(r.next())
func uniform*(
  r: var Mt19937
): float64 {.acceleratorInline.} = canonicalUniform(r)
func gaussian*(
  r: var Mt19937
): float64 {.acceleratorInline.} = canonicalGaussian(r)
