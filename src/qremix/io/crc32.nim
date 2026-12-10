#[
file: src/qremix/io/crc32.nim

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

## IEEE CRC-32 in wire-byte order. A chunk computed with initial value zero
## can be combined by advancing its remainder to the end of the payload.

type Crc32* = uint32

const
  InitCrc32* = 0xffffffff'u32
  polynomial = 0xedb88320'u32

func crcTable(): array[256, Crc32] =
  result = default(array[256, Crc32])
  for i in 0..<256:
    var r = uint32(i)
    for j in 0..<8:
      if (r and 1) != 0: r = (r shr 1) xor polynomial
      else: r = r shr 1
    result[i] = r

const table = crcTable()

func updateCrc32*(crc: Crc32; b: uint8): Crc32 =
  (crc shr 8) xor table[(crc xor uint32(b)) and 255'u32]

func updateCrc32*(crc: Crc32; c: char): Crc32 = updateCrc32(crc, uint8(ord(c)))

func updateCrc32*(crc: Crc32; bytes: openArray[uint8]): Crc32 =
  result = crc
  for b in bytes: result = updateCrc32(result, b)

func finishCrc32*(crc: Crc32): Crc32 = not crc

func crc32Raw*(s: string; init: Crc32 = InitCrc32): Crc32 =
  result = init
  for c in s: result = updateCrc32(result, c)

func crc32*(s: string): Crc32 = finishCrc32(crc32Raw(s))

func mulRem(a, b: Crc32): Crc32 =
  var
    x = a
    y = uint64(b)
    product = 0'u64
  while x != 0:
    if (x and 1) != 0: product = product xor y
    y = y shl 1
    x = x shr 1
  product = product shl 1
  result = 0
  for i in 0..<4:
    result = updateCrc32(result, uint8(product and 255))
    product = product shr 8
  result = result xor uint32(product)

func zeroPadCrc32*(crc: Crc32; bytes: int): Crc32 =
  ## Advance the raw remainder by bytes zero octets in logarithmic time.
  var
    factor = 0x80000000'u32
    power = 0x00800000'u32
    n = bytes
  while n > 0:
    if (n and 1) != 0: factor = mulRem(factor, power)
    power = mulRem(power, power)
    n = n shr 1
  mulRem(factor, crc)
