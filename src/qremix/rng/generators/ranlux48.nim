#[
file: src/qremix/rng/generators/ranlux48.nim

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

## Martin Lüscher's luxury-level subtract-with-carry generator as specified
## for std::ranlux48 (C++ [rand.eng.sub], [rand.adapt.disc], [rand.predef]).
## Grid uses this engine (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/rng/generators/canonical
import qremix/rng/generators/seedsequence

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const Mask48 = (1'u64 shl 48) - 1

type Ranlux48* = object
  words: array[12, uint64]
  pos, used: int
  borrow: uint64

func reset(r: var Ranlux48) {.acceleratorInline.} =
  r.borrow = uint64(r.words[11] == 0)
  r.pos = 0
  r.used = 0

func seedScalar*(r: var Ranlux48; seed: uint64) =
  ## Match std::ranlux48(seed), including its special zero seed.
  const modulus = 2147483563'u64
  var x = (if seed == 0: 19780503'u64 else: seed) mod modulus
  if x == 0: x = 1
  for i in 0..<12:
    x = (40014'u64*x) mod modulus
    let low = x
    x = (40014'u64*x) mod modulus
    r.words[i] = (low or (x shl 32)) and Mask48
  r.reset()

func seedSequence*[M: static[int]](
  r: var Ranlux48;
  input: array[M, uint32]
) {.untyped.} =
  ## Match std::ranlux48 seeded with a std::seed_seq of these words.
  var words = default(array[24, uint32])
  expandSeed(words, input)
  for i in 0..<12:
    let hi = uint64(words[2*i+1]) shl 32
    r.words[i] = (uint64(words[2*i]) or hi) and Mask48
  r.reset()

func seedIndep*[I, J: SomeInteger](
  r: var Ranlux48;
  seed: I;
  index: J
) {.untyped.} =
  ## Seed the stream of a site with the seed_seq of `seed` and `index`.
  r.seedSequence(siteWords(uint64(seed), uint64(index)))

func step(r: var Ranlux48): uint64 {.acceleratorInline.} =
  let
    minuend = r.words[(r.pos+7) mod 12]
    subtrahend = r.words[r.pos] + r.borrow
  result = (minuend - subtrahend) and Mask48
  r.borrow = uint64(minuend < subtrahend)
  r.words[r.pos] = result
  r.pos = (r.pos + 1) mod 12

func high*(r: typedesc[Ranlux48]): uint = uint(Mask48)

func next*(r: var Ranlux48): uint {.acceleratorInline.} =
  if r.used == 11:
    for i in 11..<389: discard r.step()
    r.used = 0
  inc r.used
  uint(r.step())

func skip*(r: var Ranlux48; count: uint64) =
  for i in 0'u64..<count: discard r.next()

func integer*(r: var Ranlux48): int = int(r.next())
func uniform*(
  r: var Ranlux48
): float64 {.acceleratorInline.} = canonicalUniform(r)
func gaussian*(
  r: var Ranlux48
): float64 {.acceleratorInline.} = canonicalGaussian(r)
