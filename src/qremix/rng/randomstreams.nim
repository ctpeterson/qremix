#[
file: src/qremix/rng/randomstreams.nim

The MIT License (MIT)

Copyright (c) 2017 James C. Osborn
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

## QrEmiX's MILC v6 and L'Ecuyer MRG32k3a stateful streams.

import qremix/comms/communicator
import qremix/backend/devicemath

type
  RngMilcKind* = enum rmkV6, rmkFuel
  RngMilcV*[K: static[RngMilcKind]] = object
    feedback: array[7, uint32]
    congruential, multiplier: uint32
    cached: bool
    spare: float64

type
  RngMilcV6* = RngMilcV[rmkV6]
  RngFuel* = RngMilcV[rmkFuel]

when defined(FUELCompat):
  type RngMilc6* = RngFuel
else:
  type RngMilc6* = RngMilcV6

type MilcRng* = RngMilc6

const
  Mask24 = 0xffffff'u32
  Tau = 6.283185307179586476925286766559

func seedIndep*[K: static[RngMilcKind]; I, J: SomeInteger](
  r: var RngMilcV[K];
  seed: I;
  index: J
) {.untyped.} =
  var s = uint32(uint64(seed) and 0xffffffff'u64)
  let
    sub = uint32(uint64(index) and 0xffffffff'u64)
    a = 69607'u32 + 8'u32*sub

  for i in 0..<7:
    s = a*s + 12345'u32
    r.feedback[i] = s shr 8

  r.congruential = a*s + 12345'u32
  r.multiplier = 100005'u32 + 8'u32*sub
  r.cached = false
  r.spare = 0.0

func high*[K: static[RngMilcKind]](t: typedesc[RngMilcV[K]]): uint =
  uint(Mask24)

func high*[K: static[RngMilcKind]](r: RngMilcV[K]): uint = uint(Mask24)

func maxInt*[K: static[RngMilcKind]](t: typedesc[RngMilcV[K]]): int =
  int(Mask24)

func numInts*[K: static[RngMilcKind]](t: typedesc[RngMilcV[K]]): int =
  int(Mask24) + 1

func next*[K: static[RngMilcKind]](r: var RngMilcV[K]): uint {.untyped.} =
  let t = (((r.feedback[5] shr 7) or (r.feedback[6] shl 17)) xor
           ((r.feedback[4] shr 1) or (r.feedback[5] shl 23))) and Mask24

  for j in 0..<6: r.feedback[6-j] = r.feedback[5-j]
  r.feedback[0] = t
  r.congruential = r.congruential*r.multiplier + 12345'u32
  uint(t xor (r.congruential shr 8))

func integer*[K: static[RngMilcKind]](r: var RngMilcV[K]): int {.untyped.} =
  int(r.next())

func skip*[K: static[RngMilcKind]](
  r: var RngMilcV[K];
  count: int = 1
) {.untyped.} =
  for i in 0..<count: discard r.next()

func uniform*[K: static[RngMilcKind]](r: var RngMilcV[K]): float32 {.untyped.} =
  float32(r.next())*(1'f32/16777216'f32)

func gaussian*[K: static[RngMilcKind]](
  r: var RngMilcV[K]
): float32 {.untyped.} =
  when K == rmkV6:
    let
      u = float64(r.uniform())
      angle = float64(r.uniform())*Tau

    float32(deviceSqrt(-2.0*deviceLog(u + 1e-307))*deviceCos(angle))
  else:
    if r.cached:
      r.cached = false
      return float32(r.spare)

    var x, y, sq: float64
    while true:
      x = 2.0*float64(r.uniform()) - 1.0
      y = 2.0*float64(r.uniform()) - 1.0
      sq = x*x + y*y
      if sq > 0.0 and sq < 1.0: break

    let scale = deviceSqrt(-2.0*deviceLog(sq)/sq)
    r.spare = x*scale
    r.cached = true
    float32(y*scale)

proc seed*[K: static[RngMilcKind]; I, J: SomeInteger](
  r: var RngMilcV[K];
  seed: I;
  index: J
) {.untyped.} =
  var shared = uint64(seed)

  broadcast(shared)
  r.seedIndep(shared, index)

type
  State = array[3, uint32]
  Transition = array[3, State]
  MRG32k3a* = object
    first, second: State

const
  M1 = 4294967087'u64
  M2 = 4294944443'u64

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

func transform(a: Transition; x: State; m: uint64): State =
  result = default(State)
  for i in 0..<3:
    var v = 0'u64
    for j in 0..<3: v += (uint64(a[i][j])*uint64(x[j])) mod m
    result[i] = uint32(v mod m)

func square(a: Transition; m: uint64): Transition =
  result = default(Transition)
  for j in 0..<3:
    let col = transform(a, [a[0][j], a[1][j], a[2][j]], m)
    for i in 0..<3: result[i][j] = col[i]

func advance(state: var State; m, count: uint64; base: Natural) =
  if count == 0: return

  var a = default(Transition)
  if m == M1:
    a = if base >= 76: Sub1 else: A1
  else:
    a = if base >= 76: Sub2 else: A2

  let extra = if base >= 76: base - 76 else: base
  for i in 0..<extra: a = square(a, m)

  var n = count
  while n != 0:
    if (n and 1'u64) != 0: state = transform(a, state, m)
    n = n shr 1
    if n != 0: a = square(a, m)

func skip*(r: var MRG32k3a; offset: uint64; base: Natural = 0) =
  advance(r.first, M1, offset, base)
  advance(r.second, M2, offset, base)

func seedIndep*[I, J: SomeInteger](
  r: var MRG32k3a;
  seed: I;
  index: J
) {.untyped.} =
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

proc seed*[I, J: SomeInteger](r: var MRG32k3a; seed: I; index: J) {.untyped.} =
  var shared = uint64(seed)

  broadcast(shared)
  r.seedIndep(shared, index)

func draw(r: var MRG32k3a): int64 =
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

func high*(t: typedesc[MRG32k3a]): uint = uint(M1 - 1'u64)

func high*(r: MRG32k3a): uint = uint(M1 - 1'u64)

func maxInt*(t: typedesc[MRG32k3a]): int = int(M1 - 1'u64)

func numInts*(t: typedesc[MRG32k3a]): int = int(M1)

func next*(r: var MRG32k3a): uint = uint(r.draw() - 1)

func integer*(r: var MRG32k3a): int = int(r.draw() - 1)

func uniform*(r: var MRG32k3a): float64 =
  float64(r.draw())*2.328306549295728e-10

func gaussian*(r: var MRG32k3a): float64 =
  let
    u = r.uniform()
    angle = r.uniform()*Tau

  deviceSqrt(-2.0*deviceLog(u))*deviceCos(angle)
