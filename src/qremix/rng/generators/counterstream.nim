#[
file: src/qremix/rng/generators/counterstream.nim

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

## A stream of 32-bit draws from four-word Random123 blocks. Philox and
## Threefry share the counter, half-word order and skip-ahead arithmetic.
## Each subsequence spans 2^76 draws. The block transform is selected
## statically and the eight 32-bit results are consumed before refilling.
## Seed mapping and draw order come from QEX's Philox and Threefry streams.

import qremix/backend/devicemath
import qremix/rng/generators/philox4x64
import qremix/rng/generators/threefry4x64

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type Block = array[4, uint64]

type CounterRng*[Algorithm: static[int]] = object
  ## A Random123 stream: Philox if Algorithm is 0, Threefry if it is 1
  counter, output: Block
  key: uint64
  part: int

type
  Philox4x64* = CounterRng[0]
  Threefry4x64* = CounterRng[1]

func refresh[A: static[int]](
  r: var CounterRng[A]
) {.untyped, acceleratorInline.} =
  when CounterRng[A] is Philox4x64: r.output = philoxBlock(r.counter, r.key)
  elif CounterRng[A] is Threefry4x64: r.output = threefryBlock(r.counter, r.key)
  else: {.error: "unsupported counter generator".}

func seedIndep*[A: static[int]; I, J: SomeInteger](
  r: var CounterRng[A];
  seed: I;
  index: J
) {.untyped.} =
  ## Key the stream with `seed`, and start subsequence `index`.
  let sub = uint64(index)

  # 2^76 calls = 2^73 four-word blocks.
  r.counter = [0'u64, sub shl 9, sub shr 55, 0'u64]
  r.key = uint64(seed)
  r.part = 0
  refresh(r)

func addWord(
  counter: var Block;
  word: int;
  value: uint64
) {.acceleratorInline.} =
  var
    carry = value
    i = word

  while i < 4 and carry != 0:
    let old = counter[i]
    counter[i] = old + carry
    carry = uint64(counter[i] < old)
    inc i

func skip*[A: static[int]](
  r: var CounterRng[A];
  offset: uint64;
  base: Natural = 0
) {.untyped.} =
  ## Advance by offset * 2^base calls to next(), modulo the 259-bit period.
  if offset == 0 or base >= 259: return
  if base < 3:
    let
      part = uint64(r.part) + ((offset shl int(base)) and 7'u64)
      blocks = (offset shr (3 - base)) + (part shr 3)

    r.part = int(part and 7'u64)
    if blocks == 0: return
    addWord(r.counter, 0, blocks)
  else:
    let
      bit = base - 3
      word = bit div 64
      shift = bit mod 64

    addWord(r.counter, word, offset shl shift)
    if shift != 0: addWord(r.counter, word + 1, offset shr (64 - shift))

  refresh(r)

func next*[A: static[int]](
  r: var CounterRng[A]
): uint {.untyped, acceleratorInline.} =
  ## The next 32 bits of the block: the low half of each word, then the high
  result = uint(
    (r.output[r.part shr 1] shr ((r.part and 1) shl 5)) and 0xffffffff'u64
  )

  inc r.part
  if r.part == 8:
    r.part = 0
    addWord(r.counter, 0, 1)
    refresh(r)

func integer*[A: static[int]](r: var CounterRng[A]): int {.untyped.} =
  int(r.next())

func high*[A: static[int]](
  rng: typedesc[CounterRng[A]]
): uint {.acceleratorInline.} =
  uint(high(uint32))

func uniform*[A: static[int]](
  r: var CounterRng[A]
): float64 {.untyped, acceleratorInline.} =
  ## Random123 u01 mapping to (0,1], consuming two integers.
  let
    lo = uint64(r.next())
    hi = uint64(r.next())
  const unit = 1.0/18446744073709551616.0

  float64(lo or (hi shl 32))*unit + (0.5*unit)

func gaussian*[A: static[int]](
  r: var CounterRng[A]
): float64 {.untyped, acceleratorInline.} =
  ## A standard normal variate by the Box-Muller transform, from four draws
  const tau = 6.283185307179586476925286766559
  let
    u = r.uniform()
    phi = r.uniform()*tau

  deviceSqrt(-2.0*deviceLog(u))*deviceCos(phi)
