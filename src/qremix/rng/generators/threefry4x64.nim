#[
file: src/qremix/rng/generators/threefry4x64.nim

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

## Random123 Threefry4x64-20. Its rounds alternate rotations and key additions.
## QEX's implementation follows Salmon, Moraes, Dror and Shaw's Random123.
## See ATTRIBUTION.md.

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

func rotate(
  x: uint64;
  n: int
): uint64 {.acceleratorInline.} = (x shl n) or (x shr (64 - n))

func threefryBlock*(
  counter: array[4, uint64];
  key: array[4, uint64]
): array[4, uint64] {.acceleratorInline.} =
  ## Transform one counter block using all four key words.
  const rotations = [
    [14, 16], [52, 57], [23, 40], [5, 37],
    [25, 33], [46, 12], [58, 22], [32, 32]
  ]
  let
    parity =
      key[0] xor key[1] xor key[2] xor key[3] xor 0x1bd11bdaa9fc1a22'u64
    keys = [key[0], key[1], key[2], key[3], parity]

  result = counter
  for i in 0..<4: result[i] += key[i]

  for round in 0..<20:
    let
      r = rotations[round and 7]
      b0 = result[0] + result[1]
      b2 = result[2] + result[3]

    result = [b0, rotate(result[3], r[1]) xor b2,
              b2, rotate(result[1], r[0]) xor b0]

    if (round and 3) == 3:
      let s = (round + 1) div 4
      for i in 0..<4: result[i] += keys[(s + i) mod 5]
      result[3] += uint64(s)

func threefryBlock*(
  counter: array[4, uint64];
  seed: uint64
): array[4, uint64] {.acceleratorInline.} =
  ## QEX places the scalar seed in the first key word.
  threefryBlock(counter, [seed, 0'u64, 0'u64, 0'u64])
