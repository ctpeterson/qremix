#[
file: tests/field/telementary.nim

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

## Exercise elementary functions on portable SIMD words and scalar
## and packed complex values, including oppositely scaled components.

import qremix/backend/accelerator
import qremix/backend/execution
import qremix/comms/communicator

import std/assertions

func combo[L: static[int]](
  w: Word[float64, L]
): Word[float64, L] {.untyped, acceleratorInline.} =
  let
    a = sqrt(w) + rsqrt(w) + inv(w) + cos(w) + sin(w) + acos(w) + tanh(w)
    b = exp(w) + expm1(w) + ln(w) + ln1p(w) + erfc(w) + arctan(w) + trunc(w)

  a + b + atan2(w, -w) + min(w, -w) + max(w, -w) + copySign(w, -w) + abs(-w)

proc testPacked() =
  let grid = newLattice([8*worldSize(), 4])
  var
    realField = grid.newField(Real[D])
    roots = grid.newField(Complex[D])
    quotients = grid.newField(Complex[D])

  within Accelerator:
    var
      r = realField.view(WriteDiscard)
      s = roots.view(WriteDiscard)
      q = quotients.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      let
        a = broadcast(makeComplex[D](3.0e250, -4.0e250), RemixLanes)
        b = broadcast(makeComplex[D](1.0e250, 1.0e250), RemixLanes)
        w = splat(Word[float64, RemixLanes], 0.25)
        lane = n.slot mod RemixLanes

      r[n] = makeReal[D](combo(w)[lane])
      s[n] = laneValue(sqrt(a), lane)
      q[n] = laneValue(a/b, lane)

  within Host:
    let
      r = realField.view(Read)
      s = roots.view(Read)
      q = quotients.view(Read)

    for n in grid.sites(Dense):
      require(abs(r[n].toDouble - 13.00909790174247) < 1e-12,
              "packed elementary math")
      require(abs(s[n].re/1e125 - 2.0) < 1e-13, "scaled complex root real")
      require(abs(s[n].im/1e125 + 1.0) < 1e-13, "scaled complex root imag")
      require(abs(q[n].re + 0.5) < 1e-14, "scaled complex divide real")
      require(abs(q[n].im + 3.5) < 1e-14, "scaled complex divide imag")

proc testValues() =
  let
    narrow = sqrt(splat(Word[Real[H], 4], makeReal[H](4.0)))
    a = makeComplex[D](1e300, 1e-290)
    unit = makeComplex[D](1)
    tiny = makeComplex[D](1e-300, -1e-300)
    cut = sqrt(makeComplex[D](-9.0, -0.0))

  assert narrow[1] == makeReal[H](2.0)
  assert a/unit == a
  assert tiny/tiny == unit
  assert cut == makeComplex[D](0.0, -3.0)
  assert inv(makeComplex[S](0.0, 0.5)) == makeComplex[S](0.0, -2.0)

  # Complex modulus, argument, exponential and logarithm, against values
  # from numpy 2.3 (abs, angle, exp, log of complex128)
  let
    z = makeComplex[D](3.0e300, -4.0e300)
    w = makeComplex[D](-1.5, 0.75)
    e = exp(w)
    l = ln(w)
    pz = broadcast(w, 4)

  assert abs(abs(z).toDouble/5.0e300 - 1.0) < 1e-15
  assert abs(makeComplex[D](3e-310, 4e-310)).toDouble > 0.0
  assert abs(arg(makeComplex[D](-1.0, 0.0)).toDouble -
    3.141592653589793) < 1e-15
  assert abs(arg(makeComplex[D](-1.0, -0.0)).toDouble +
    3.141592653589793) < 1e-15
  assert abs(e.re - 0.16326185449063912) < 1e-15
  assert abs(e.im - 0.15209416568738365) < 1e-15
  assert abs(l.re - 0.5170368837652692) < 1e-15
  assert abs(l.im - 2.677945044588987) < 1e-15
  assert laneValue(exp(pz), 3) == e and laneValue(ln(pz), 2) == l
  assert abs(pz)[1] == abs(w) and arg(pz)[0] == arg(w)
  let back = ln(exp(makeComplex[S](0.25, -1.0)))
  assert abs(float64(back.re) - 0.25) < 1e-6
  assert abs(float64(back.im) + 1.0) < 1e-6

remix.init()
testPacked()
testValues()
remix.finalize()
