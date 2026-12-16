#[
file: tests/field/ttensors.nim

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

## Check scalar, matrix, and packed tensor operations.

import qremix/backend/session
import qremix/field/tensors

import std/assertions

proc testPrecision() =
  let
    phase = -3'i16
    r = makeReal[D](phase)
    z = makeComplex[S](0.5, phase)

  assert sizeof(Real[H]) == 2 and sizeof(Complex[H]) == 4
  assert sizeof(Real[S]) == 4 and sizeof(Complex[S]) == 8
  assert sizeof(Real[D]) == 8 and sizeof(Complex[D]) == 16
  assert toDouble(makeReal[H](1.5) + makeReal[H](0.25)) == 1.75
  assert makeComplex[H](1.5, 0.5)*makeComplex[H](1.5, -0.5) ==
    makeComplex[H](2.5)
  assert norm2(makeComplex[S](3, -4)) == makeReal[S](25)
  assert r.toDouble == -3.0 and z == makeComplex[S](0.5, -3.0)
  assert makeReal[D]() == makeReal[D](0) and
    makeComplex[S]() == makeComplex[S](0, 0)
  assert makeReal[D](r) == r and makeComplex[S](z) == z

  # Round-trip every finite binary16 value, both zero signs, and infinities.
  for i in 0..65535:
    let bits = uint16(i)

    if (bits and 0x7c00'u16) != 0x7c00'u16 or (bits and 1023'u16) == 0:
      assert toHalf(toSingle(Half(bits: bits))).bits == bits
  assert toHalf(1.00048828125'f32).bits == 0x3c00'u16
  assert toHalf(1.000488281250001).bits == 0x3c01'u16
  assert toHalf(1.000488281249999).bits == 0x3c00'u16
  assert toHalf(1.00146484375'f32).bits == 0x3c02'u16
  assert toHalf(65520.0'f32).bits == 0x7c00'u16
  assert toHalf(cast[float32](0x7fa12345'u32)).bits > 0x7c00'u16

proc testProducts() =
  let color = default(Matrix[Complex[D], nc])
  var vector: Vector[Complex[S], nc]

  when nc == 3:
    let explicit: Matrix[Complex[64], 3] = color
    assert sizeof(explicit) == sizeof(color)
  assert sizeof(color) == nc*nc*16
  assert sizeof(vector) == nc*8

  let
    a = Matrix[Real[D], 2](data: [
      [makeReal[D](1), makeReal[D](2)], [makeReal[D](3), makeReal[D](4)]
    ])
    b = a + makeReal[D](7)

  assert b[0, 0] == makeReal[D](8) and b[1, 1] == makeReal[D](11)
  assert b[1, 0] == makeReal[D](3)
  assert (a*b)[1, 0] == makeReal[D](36)

  # Equal-size inner and outer axes. Multiplication acts on the outer axis.
  let
    v = Vector[Vector[Real[D], 2], 2](data: [
      Vector[Real[D], 2](data: [makeReal[D](5), makeReal[D](7)]),
      Vector[Real[D], 2](data: [makeReal[D](1), makeReal[D](2)])
    ])
    y = a*v

  assert y[0][1] == makeReal[D](11) and y[1][1] == makeReal[D](29)

  let inner = applyAt(a, v, 1)
  assert inner[0][0] == makeReal[D](19) and inner[1][1] == makeReal[D](11)
  assert applyAt(a, v, 0)[0][1] == makeReal[D](11)

  let
    independent: Matrix[Matrix[Real[D], 2], 2] = tensorProduct(a, a)
    three = default(Matrix[Real[D], 3])
    heterogeneous: Matrix[Matrix[Real[D], 3], 2] = tensorProduct(a, three)

  assert independent[1, 0][0, 1] == makeReal[D](6)
  assert sizeof(heterogeneous) == 2*2*3*3*8

  var m = default(Matrix[Complex[D], 2])

  m[1, 0] = makeComplex[D](3, -7)
  assert adj(m)[0, 1] == makeComplex[D](3, 7)
  assert trace(m) == makeComplex[D](0)

  var nested = default(Matrix[Matrix[Complex[D], 2], 2])

  nested[0, 1][0, 1] = makeComplex[D](2, 7)
  assert adj(nested)[1, 0][1, 0] == makeComplex[D](2, -7)
  assert (makeReal[D](2) + m)[0, 0] == makeComplex[D](2)

  let shifted = makeComplex[D](1) + broadcast(m, 4)
  assert laneValue(shifted[0, 0], 0) == makeComplex[D](1)
  assert laneValue(shifted[1, 0], 1) == m[1, 0]

  var small = default(Vector[Complex[H], 2])
  small[0] = makeComplex[H](1.5, -0.5)

  let precise: Vector[Complex[D], 2] = widen(small)
  assert precise[0] == makeComplex[D](1.5, -0.5)

  let whole: int64 = widen(207'i16)
  assert whole == 207

proc testPacking() =
  const L = 4
  type Site = Vector[Matrix[Complex[D], 2], 3]
  var site = default(Site)

  site[2][1, 0] = makeComplex[D](4, -1)

  var packed = broadcast(site, L)
  assert sizeof(packed) == sizeof(site)*L
  site[2][1, 0] = makeComplex[D](7, -2)
  putLane(packed, 1, site)
  let
    scaled = -2.0*packed
    unscaled = laneValue(scaled, 1)

  assert unscaled[2][1, 0] == makeComplex[D](-14, 4)

  let
    v = default(Vector[Real[S], nc])
    single: Vector[Real[S], nc] = 2.5*v

  assert single[0] == makeReal[S](0)

  let product = packed[2][1, 0]*conj(packed[2][1, 0])
  assert laneValue(product, 0) == makeComplex[D](17)
  assert laneValue(product, 1) == makeComplex[D](53)

  let restored: Site = laneValue(packed, 1)
  assert restored[2][1, 0] == makeComplex[D](7, -2)

  var halfMatrix = default(Matrix[Complex[H], 2])

  halfMatrix[0, 1] = makeComplex[H](2, -3)
  halfMatrix[1, 0] = makeComplex[H](0.25, 0.5)
  let
    hm = broadcast(halfMatrix, L)
    hh = laneValue(hm*hm, 1)

  assert hh[0, 0] == (halfMatrix*halfMatrix)[0, 0]
  assert hh[1, 1] == hh[0, 0]

  let
    z = makeComplex[H](1, 2)
    h = broadcast(z, L)
  var factors = broadcast(makeReal[H](3), L)

  factors[1] = makeReal[H](-2)
  assert laneValue(factors*h, 1) == makeComplex[H](-2, -4)
  assert laneValue(h*factors, 2) == makeComplex[H](3, 6)
  assert laneValue(z*h, 0) == makeComplex[H](-3, 4)
  assert laneValue(h*z, 1) == laneValue(z*h, 1)
  assert laneValue(makeReal[H](2)*h, 0) == makeComplex[H](2, 4)
  assert laneValue(h*makeReal[H](-1), 1) == makeComplex[H](-1, -2)
  assert laneValue(z - (h + z), 1) == -z

  let word = Word[float64, L](data: [1.0, 2.0, 3.0, 4.0])
  assert rotate(word, -1).data[0] == 4.0
  assert horizontalSum(word*word) == 30.0
  assert permute(word, 0)[0] == 3 and permute(word, 1)[0] == 2

  var buf = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
  let loaded = loadWord(Word[float64, L], buf, 1)

  storeWord(buf, 2, loaded)
  assert buf[2] == 1 and buf[5] == 4

  let
    close = splat(Word[float32, L], 1.0001220703125'f32)
    subtract = splat(Word[float32, L], -1.000244140625'f32)

  assert fma(close, close, subtract)[0] == 1.490116119384765625e-8'f32

when defined(invalidPrecision):
  var invalid: Complex[17]
elif defined(invalidExtent):
  var invalid: Matrix[Real[D], 0]
else:
  remix.init()
  testPrecision()
  testProducts()
  testPacking()
  print "tensor values, precision and packing passed"
  remix.finalize()
