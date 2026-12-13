#[
file: src/qremix/field/tensors/half.nim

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

## IEEE 754 binary16 storage. Arithmetic widens to binary32 and rounds each
## result back to binary16, so the same operations work in a device closure.

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type Half* = object
  ## A binary16 number, as its bits
  bits*: uint16

func roundRight(x: uint64; shift: int): uint64 {.acceleratorInline.} =
  let halfway = 1'u64 shl (shift - 1)

  (x + halfway - 1'u64 + ((x shr shift) and 1'u64)) shr shift

func convertHalf(
  sign: uint16;
  exponent: int;
  fraction: uint64;
  special: bool;
  width: static[int]
): Half {.acceleratorInline.} =
  var magnitude = 0'u64

  if special:
    magnitude =
      if fraction == 0: 0x7c00'u64
      else: 0x7e00'u64 or (fraction shr (width - 10))
  elif exponent > 15: magnitude = 0x7c00'u64
  elif exponent >= -14:
    magnitude =
      (uint64(exponent + 15) shl 10) + roundRight(fraction, width - 10)
  elif exponent >= -25:
    magnitude = roundRight(fraction or (1'u64 shl width), width - exponent - 24)

  Half(bits: sign or uint16(magnitude))

func toHalf*(x: float32): Half {.acceleratorInline.} =
  ## x rounded to the nearest binary16, ties to even. Too large a number
  ## becomes an infinity.
  let
    raw = cast[uint32](x)
    exponent = int((raw shr 23) and 255'u32)

  convertHalf(
    uint16((raw shr 16) and 0x8000'u32),
    exponent - 127,
    uint64(raw and 0x7fffff'u32),
    exponent == 255,
    23
  )

func toHalf*(x: float64): Half {.acceleratorInline.} =
  ## Round the original binary64 once; conversion via float32 would change
  ## results just above or below binary16 rounding midpoints.
  let
    raw = cast[uint64](x)
    exponent = int((raw shr 52) and 2047'u64)

  convertHalf(
    uint16((raw shr 48) and 0x8000'u64),
    exponent - 1023,
    raw and 0xfffffffffffff'u64,
    exponent == 2047,
    52
  )

func toSingle*(x: Half): float32 {.acceleratorInline.} =
  ## x exactly, as every binary16 number is a binary32 number
  let sign = (uint32(x.bits) and 0x8000'u32) shl 16
  var
    exponent = int((x.bits shr 10) and 31'u16)
    fraction = uint32(x.bits and 1023'u16)
    raw = sign

  if exponent == 31: raw = sign or 0x7f800000'u32 or (fraction shl 13)
  elif exponent != 0:
    raw = sign or (uint32(exponent + 112) shl 23) or (fraction shl 13)
  elif fraction != 0:
    exponent = 113
    while (fraction and 1024'u32) == 0:
      fraction = fraction shl 1
      dec exponent
    raw = sign or (uint32(exponent) shl 23) or ((fraction and 1023'u32) shl 13)

  cast[float32](raw)

func `+`*(
  a, b: Half
): Half {.acceleratorInline.} = toHalf(toSingle(a) + toSingle(b))

func `-`*(
  a, b: Half
): Half {.acceleratorInline.} = toHalf(toSingle(a) - toSingle(b))

func `*`*(
  a, b: Half
): Half {.acceleratorInline.} = toHalf(toSingle(a)*toSingle(b))

func `/`*(
  a, b: Half
): Half {.acceleratorInline.} = toHalf(toSingle(a)/toSingle(b))

func `-`*(
  a: Half
): Half {.acceleratorInline.} = Half(bits: a.bits xor 0x8000'u16)

func `==`*(a, b: Half): bool = toSingle(a) == toSingle(b)
