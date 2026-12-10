#[
file: src/qremix/rng/random.nim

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

## QrEmiX's Random123-compatible Philox4x64/10 and Threefry4x64/20 streams.
## Each global site receives a 2^76-draw subsequence. Stream position counts
## 32-bit integers, with each block read low half then high half of each word.

import qremix/backend/devicemath
import qremix/comms/communicator
import randomstreams

export randomstreams

type Block = array[4, uint64]

type CounterRng*[Algorithm: static[int]] = object
  counter, output: Block
  key: uint64
  part: int

type
  Philox4x64* = CounterRng[0]
  Threefry4x64* = CounterRng[1]

func highProduct(a, b: uint64): uint64 =
  # High 64 bits from four 32-bit partial products. Each sum fits in uint64.
  const mask = 0xffffffff'u64
  let
    low = (a and mask)*(b and mask)
    mid = (a shr 32)*(b and mask) + (low shr 32)
    carry = (a and mask)*(b shr 32) + (mid and mask)

  (a shr 32)*(b shr 32) + (mid shr 32) + (carry shr 32)

func philox(counter: Block; seed: uint64): Block =
  const
    m0 = 0xd2e7470ee14c6c93'u64
    m1 = 0xca5a826395121157'u64
    w0 = 0x9e3779b97f4a7c15'u64
    w1 = 0xbb67ae8584caa73b'u64

  result = counter
  var
    k0 = seed
    k1 = 0'u64

  for round in 0..<10:
    let a = result
    result = [
      highProduct(m1, a[2]) xor a[1] xor k0,
      m1*a[2],
      highProduct(m0, a[0]) xor a[3] xor k1,
      m0*a[0]
    ]
    k0 += w0
    k1 += w1

func rotate(x: uint64; n: int): uint64 = (x shl n) or (x shr (64 - n))

func threefry(counter: Block; seed: uint64): Block =
  const rotations = [
    [14, 16], [52, 57], [23, 40], [5, 37],
    [25, 33], [46, 12], [58, 22], [32, 32]
  ]
  let keys = [seed, 0'u64, 0'u64, 0'u64, seed xor 0x1bd11bdaa9fc1a22'u64]

  result = counter
  result[0] += seed

  for round in 0..<20:
    let
      r = rotations[round and 7]
      b0 = result[0] + result[1]
      b2 = result[2] + result[3]

    result = [b0, rotate(result[3], r[1]) xor b2,
              b2, rotate(result[1], r[0]) xor b0]

    if (round and 3) == 3:
      let s = (round + 1) div 4
      for i in 0..<4: result[i] += keys[(s+i) mod 5]
      result[3] += uint64(s)

func refresh[A: static[int]](r: var CounterRng[A]) {.untyped.} =
  when A == 0: r.output = philox(r.counter, r.key)
  elif A == 1: r.output = threefry(r.counter, r.key)
  else: {.error: "unsupported counter generator".}

func seedIndep*[A: static[int]; I, J: SomeInteger](
  r: var CounterRng[A];
  seed: I;
  index: J
) {.untyped.} =
  let sub = uint64(index)

  # 2^76 calls = 2^73 four-word blocks.
  r.counter = [0'u64, sub shl 9, sub shr 55, 0'u64]
  r.key = uint64(seed)
  r.part = 0
  refresh(r)

proc seed*[A: static[int]; I, J: SomeInteger](
  r: var CounterRng[A];
  seed: I;
  index: J
) {.untyped.} =
  ## Collective. Every rank uses the seed supplied by world rank zero.
  var shared = uint64(seed)

  broadcast(shared)
  r.seedIndep(shared, index)

func addWord(counter: var Block; word: int; value: uint64) =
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

func next*[A: static[int]](r: var CounterRng[A]): uint {.untyped.} =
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

func high*[A: static[int]](rng: typedesc[CounterRng[A]]): uint =
  uint(high(uint32))

func uniform*[A: static[int]](r: var CounterRng[A]): float64 {.untyped.} =
  ## Random123 u01 mapping to (0,1], consuming two integers.
  let
    lo = uint64(r.next())
    hi = uint64(r.next())
  const unit = 1.0/18446744073709551616.0

  float64(lo or (hi shl 32))*unit + (0.5*unit)

func gaussian*[A: static[int]](r: var CounterRng[A]): float64 {.untyped.} =
  let u = r.uniform()
  const tau = 6.283185307179586476925286766559
  let phi = r.uniform()*tau

  deviceSqrt(-2.0*deviceLog(u))*deviceCos(phi)

func siteStream*[R](
  algorithm: typedesc[R];
  seed: uint64,
  globalSite: uint64
): R {.untyped.} =
  ## Pass globalLinear(lattice, index, parity) as the site identifier.
  result = default(R)
  result.seedIndep(seed, globalSite)
