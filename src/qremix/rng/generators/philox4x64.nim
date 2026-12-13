#[
file: src/qremix/rng/generators/philox4x64.nim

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

## Random123 Philox4x64-10. Each round mixes four words with two products.
## QEX's implementation follows Salmon, Moraes, Dror and Shaw's Random123.
## See ATTRIBUTION.md.

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

func highProduct(a, b: uint64): uint64 {.acceleratorInline.} =
  # High 64 bits from four 32-bit partial products. Each sum fits in uint64.
  const mask = 0xffffffff'u64
  let
    low = (a and mask)*(b and mask)
    mid = (a shr 32)*(b and mask) + (low shr 32)
    carry = (a and mask)*(b shr 32) + (mid and mask)

  (a shr 32)*(b shr 32) + (mid shr 32) + (carry shr 32)

func philoxBlock*(
  counter: array[4, uint64];
  seed: uint64
): array[4, uint64] {.acceleratorInline.} =
  ## Transform one counter block with the QEX seed-to-key convention.
  const
    m0 = 0xd2e7470ee14c6c93'u64
    m1 = 0xca5a826395121157'u64
    w0 = 0x9e3779b97f4a7c15'u64
    w1 = 0xbb67ae8584caa73b'u64
  var
    k0 = seed
    k1 = 0'u64

  result = counter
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
