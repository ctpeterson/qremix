#[
file: src/qremix/rng/generators/milc.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn
Copyright (c) 1998-2018 MILC Developers and Contributors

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

## MILC v6, v7 and FUEL share a 24-bit feedback register. V7 couples it to
## a 64-bit congruential state, following the MILC collaboration's ranstuff.c
## and Curtis Taylor Peterson's Grid engine (https://github.com/paboyle/Grid).
## See licenses/MILC.txt and ATTRIBUTION.md.
## The FUEL Gaussian sampler caches its second polar variate.

import qremix/backend/devicemath

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const
  Mask24 = 0xffffff'u32
  Tau = 6.283185307179586476925286766559

type
  RngMilcKind* = enum rmkV6, rmkFuel

type
  RngMilcV*[K: static[RngMilcKind]] = object
    ## MILC v6, or FUEL's variant, which keeps a spare Gaussian variate
    feedback: array[7, uint32]
    congruential, multiplier: uint32
    cached: bool
    spare: float64
  RngMilcV7* = object
    ## MILC v7, whose congruential state has 64 bits
    feedback: array[7, uint32]
    congruential: uint64
    multiplier: uint32

type
  RngMilcV6* = RngMilcV[rmkV6]
  RngFuel* = RngMilcV[rmkFuel]

when defined(FUELCompat):
  type RngMilc6* = RngFuel
else:
  type RngMilc6* = RngMilcV6

type MilcRng* = RngMilc6

func seedRegister(
  feedback: var array[7, uint32];
  seed, index: uint32
): uint32 {.acceleratorInline.} =
  let a = 69607'u32 + 8'u32*index
  var s = seed
  for i in 0..<7:
    s = a*s + 12345'u32
    feedback[i] = s shr 8
  a*s + 12345'u32

func seedIndep*[K: static[RngMilcKind]; I, J: SomeInteger](
  r: var RngMilcV[K];
  seed: I;
  index: J
) {.untyped.} =
  ## Seed the generator of `index` from `seed`, as MILC does.
  let sub = uint32(index)
  r.congruential = seedRegister(r.feedback, uint32(seed), sub)
  r.multiplier = 100005'u32 + 8'u32*sub
  r.cached = false
  r.spare = 0.0

func high*[K: static[RngMilcKind]](
  t: typedesc[RngMilcV[K]]
): uint {.acceleratorInline.} =
  uint(Mask24)

func high*[K: static[RngMilcKind]](r: RngMilcV[K]): uint = uint(Mask24)

func maxInt*[K: static[RngMilcKind]](t: typedesc[RngMilcV[K]]): int =
  int(Mask24)

func numInts*[K: static[RngMilcKind]](t: typedesc[RngMilcV[K]]): int =
  int(Mask24) + 1

func stepRegister(
  feedback: var array[7, uint32]
): uint32 {.acceleratorInline.} =
  result = (((feedback[5] shr 7) or (feedback[6] shl 17)) xor
            ((feedback[4] shr 1) or (feedback[5] shl 23))) and Mask24
  for j in 0..<6: feedback[6-j] = feedback[5-j]
  feedback[0] = result

func next*[K: static[RngMilcKind]](
  r: var RngMilcV[K]
): uint {.untyped, acceleratorInline.} =
  ## The register's output xor the top 24 bits of the congruential state
  let t = stepRegister(r.feedback)
  r.congruential = r.congruential*r.multiplier + 12345'u32
  uint(t xor (r.congruential shr 8))

func integer*[K: static[RngMilcKind]](r: var RngMilcV[K]): int {.untyped.} =
  int(r.next())

func skip*[K: static[RngMilcKind]](
  r: var RngMilcV[K];
  count: int = 1
) {.untyped.} =
  for i in 0..<count: discard r.next()

func uniform*[K: static[RngMilcKind]](
  r: var RngMilcV[K]
): float32 {.untyped, acceleratorInline.} =
  ## One draw as a real in [0, 1)
  float32(r.next())*(1'f32/16777216'f32)

func gaussian*[K: static[RngMilcKind]](
  r: var RngMilcV[K]
): float32 {.untyped, acceleratorInline.} =
  ## A standard normal variate. v6 takes the Box-Muller transform of two
  ## draws. FUEL uses Marsaglia's polar method, and keeps the other variate of
  ## the pair for the next call.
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

func seedIndep*[I, J: SomeInteger](
  r: var RngMilcV7;
  seed: I;
  index: J
) {.untyped.} =
  let x = seedRegister(r.feedback, uint32(seed), uint32(index))
  r.congruential = cast[uint64](int64(cast[int32](x)))
  r.multiplier = 100000005'u32 + 8'u32*uint32(index)

func high*(r: typedesc[RngMilcV7]): uint = uint(Mask24)

func next*(r: var RngMilcV7): uint =
  ## The register's output xor the top 24 bits of the congruential state
  let t = stepRegister(r.feedback)
  r.congruential = r.congruential*uint64(r.multiplier) + 12345'u64
  uint(t xor uint32(r.congruential shr 40))

func integer*(r: var RngMilcV7): int = int(r.next())
func uniform*(
  r: var RngMilcV7
): float64 {.acceleratorInline.} = float64(r.next())/16777216.0

func gaussian*(r: var RngMilcV7): float64 {.acceleratorInline.} =
  ## A standard normal variate by Marsaglia's polar method, which uses one
  ## variate of each pair
  while true:
    let
      x = 2.0*r.uniform() - 1.0
      y = 2.0*r.uniform() - 1.0
      radius = x*x + y*y
    if radius > 0.0 and radius < 1.0:
      return y*deviceSqrt(-2.0*deviceLog(radius)/radius)

func skip*(r: var RngMilcV7; count: uint64) =
  for i in 0'u64..<count: discard r.next()
