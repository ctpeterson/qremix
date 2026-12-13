#[
file: src/qremix/rng/generators/mrg32k3a.nim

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

## L'Ecuyer's MRG32k3a stream. A subsequence starts 2^76 draws after the
## preceding one. Modular matrix powers implement skip-ahead.
## The state and subsequence conventions come from QEX. See ATTRIBUTION.md.

import qremix/backend/devicemath

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const
  M1 = 4294967087'u64
  M2 = 4294944443'u64
  Tau = 6.283185307179586476925286766559

type
  State = array[3, uint32]
  Transition = array[3, State]

type
  MRG32k3a* = object
    first, second: State

# After Transition, which these use
const
  A1: Transition = [
    [0'u32, 1, 0],
    [0'u32, 0, 1],
    [4294156359'u32, 1403580, 0]
  ]
  A2: Transition = [
    [0'u32, 1, 0],
    [0'u32, 0, 1],
    [4293573854'u32, 0, 527612]
  ]

const
  # A1^(2^76) mod M1 and A2^(2^76) mod M2 from the baseline. Starting
  # here avoids 76 matrix squarings whenever a site selects a subsequence.
  Sub1: Transition = [
    [82758667'u32, 1871391091'u32, 4127413238'u32],
    [3672831523'u32, 69195019'u32, 1871391091'u32],
    [3672091415'u32, 3528743235'u32, 69195019'u32]
  ]
  Sub2: Transition = [
    [1511326704'u32, 3759209742'u32, 1610795712'u32],
    [4292754251'u32, 1511326704'u32, 3889917532'u32],
    [3859662829'u32, 4292754251'u32, 3708466080'u32]
  ]

func transform(
  a: Transition;
  x: State;
  m: uint64
): State {.acceleratorInline.} =
  result = default(State)
  for i in 0..<3:
    var v = 0'u64
    for j in 0..<3: v += (uint64(a[i][j])*uint64(x[j])) mod m
    result[i] = uint32(v mod m)

func square(a: Transition; m: uint64): Transition {.acceleratorInline.} =
  result = default(Transition)
  for j in 0..<3:
    let col = transform(a, [a[0][j], a[1][j], a[2][j]], m)
    for i in 0..<3: result[i][j] = col[i]

func advance(
  state: var State;
  m, count: uint64;
  base: Natural
) {.acceleratorInline.} =
  let extra = if base >= 76: base - 76 else: base
  var
    a = default(Transition)
    n = count
  if count == 0: return

  # A^(2^base), from A^(2^76) when that is nearer
  if m == M1:
    a = if base >= 76: Sub1 else: A1
  else:
    a = if base >= 76: Sub2 else: A2
  for i in 0..<extra: a = square(a, m)

  # Apply its power `count`, by repeated squaring
  while n != 0:
    if (n and 1'u64) != 0: state = transform(a, state, m)
    n = n shr 1
    if n != 0: a = square(a, m)

func skip*(
  r: var MRG32k3a;
  offset: uint64;
  base: Natural = 0
) {.acceleratorInline.} =
  ## Advance by offset * 2^base draws.
  advance(r.first, M1, offset, base)
  advance(r.second, M2, offset, base)

func seedIndep*[I, J: SomeInteger](
  r: var MRG32k3a;
  seed: I;
  index: J
) {.untyped, acceleratorInline.} =
  ## Seed both states from `seed`, then start subsequence `index`.
  let s = uint64(seed)

  if s == 0:
    r.first = [12345'u32, 12345, 12345]
    r.second = r.first
  else:
    let
      a = 12345'u64*((s and 0xffffffff'u64) xor 0x55555555'u64)
      b = 12345'u64*((s shr 32) xor 0xaaaaaaaa'u64)

    r.first = [uint32(a mod M1), uint32(b mod M1), uint32(a mod M1)]
    r.second = [uint32(b mod M2), uint32(a mod M2), uint32(b mod M2)]

  r.skip(uint64(index), 76)

func draw(r: var MRG32k3a): int64 {.acceleratorInline.} =
  var
    x = (1403580'i64*int64(r.first[1]) -
         810728'i64*int64(r.first[0])) mod int64(M1)
    y = (527612'i64*int64(r.second[2]) -
         1370589'i64*int64(r.second[0])) mod int64(M2)

  if x < 0: x += int64(M1)
  if y < 0: y += int64(M2)

  r.first = [r.first[1], r.first[2], uint32(x)]
  r.second = [r.second[1], r.second[2], uint32(y)]

  if x > y: x - y else: x - y + int64(M1)

func high*(t: typedesc[MRG32k3a]): uint {.acceleratorInline.} = uint(M1 - 1'u64)

func high*(r: MRG32k3a): uint = uint(M1 - 1'u64)

func maxInt*(t: typedesc[MRG32k3a]): int = int(M1 - 1'u64)

func numInts*(t: typedesc[MRG32k3a]): int = int(M1)

func next*(r: var MRG32k3a): uint {.acceleratorInline.} = uint(r.draw() - 1)

func integer*(r: var MRG32k3a): int = int(r.draw() - 1)

func uniform*(r: var MRG32k3a): float64 {.acceleratorInline.} =
  ## A real in (0, 1)
  float64(r.draw())*2.328306549295728e-10

func gaussian*(r: var MRG32k3a): float64 {.acceleratorInline.} =
  ## A standard normal variate by the Box-Muller transform, from two draws
  let
    u = r.uniform()
    angle = r.uniform()*Tau

  deviceSqrt(-2.0*deviceLog(u))*deviceCos(angle)
