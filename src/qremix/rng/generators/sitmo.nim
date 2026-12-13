#[
file: src/qremix/rng/generators/sitmo.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2012-2016 M.A. (Thijs) van den Berg, http://sitmo.com/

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

## M.A. (Thijs) van den Berg's SITMO PRNG engine v5 (2012–2016).
## Grid assigns each site a high counter word (https://github.com/paboyle/Grid).
## See ATTRIBUTION.md and licenses/SITMO.txt for the upstream notice.

import qremix/rng/generators/canonical
import qremix/rng/generators/seedsequence
import qremix/rng/generators/threefry4x64

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type Sitmo* = object
  key, counter, blockWords: array[4, uint64]
  part: int

func restart(r: var Sitmo; index: uint64) {.acceleratorInline.} =
  r.counter = [0'u64, 0, 0, index]
  r.blockWords = threefryBlock(r.counter, r.key)
  r.part = 0

func seedScalar*(r: var Sitmo; seed: uint32) =
  r.key = [uint64(seed), 0'u64, 0, 0]
  r.restart(0)

func seedSequence*[M: static[int]](
  r: var Sitmo;
  input: array[M, uint32];
  index: uint64 = 0
) {.untyped, acceleratorInline.} =
  ## Key the engine from a seed_seq of the input. The counter starts with
  ## `index` in its high word.
  var words = default(array[8, uint32])
  expandSeed(words, input)
  for i in 0..<4: r.key[i] = (uint64(words[2*i]) shl 32) or uint64(words[2*i+1])
  r.restart(index)

func seedIndep*[I, J: SomeInteger](
  r: var Sitmo;
  seed: I;
  index: J
) {.untyped.} =
  ## Key the engine from a seed_seq of `seed`. The site's counter starts with
  ## `index` in its high word.
  let s = uint64(seed)
  r.seedSequence([uint32(s), uint32(s shr 32)], uint64(index))

func high*(r: typedesc[Sitmo]): uint = uint(high(uint32))

func skip*(r: var Sitmo; count: uint64) {.acceleratorInline.} =
  let bits = uint64(r.part) + (count and 7)
  var carry = (count shr 3) + (bits shr 3)
  r.part = int(bits and 7)
  # A branch, not an early return: a kernel inlines this, and C++ forbids the
  # jump of a return over the declaration of the block's words.
  if carry != 0:
    for i in 0..<4:
      let old = r.counter[i]
      r.counter[i] = old + carry
      carry = uint64(r.counter[i] < old)
      if carry == 0: break
    r.blockWords = threefryBlock(r.counter, r.key)

func next*(r: var Sitmo): uint {.acceleratorInline.} =
  let word = r.blockWords[r.part shr 1]
  result = uint((word shr ((r.part and 1)*32)) and 0xffffffff'u64)
  if r.part == 7: r.skip(1)
  else: inc r.part

func integer*(r: var Sitmo): int = int(r.next())
func uniform*(r: var Sitmo): float64 {.acceleratorInline.} = canonicalUniform(r)
func gaussian*(
  r: var Sitmo
): float64 {.acceleratorInline.} = canonicalGaussian(r)
