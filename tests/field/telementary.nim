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

import qremix/backend/execution
import qremix/comms/communicator

import std/assertions

func combo[L: static[int]](w: Word[float64, L]): Word[float64, L] {.untyped.} =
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
        a = broadcast(Complex[D](3.0e250, -4.0e250), RemixLanes)
        b = broadcast(Complex[D](1.0e250, 1.0e250), RemixLanes)
        w = splat(Word[float64, RemixLanes], 0.25)
        lane = n.slot mod RemixLanes

      r[n] = Real[D](combo(w)[lane])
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
    narrow = sqrt(splat(Word[Real[H], 4], Real[H](4.0)))
    a = Complex[D](1e300, 1e-290)
    unit = Complex[D](1)
    tiny = Complex[D](1e-300, -1e-300)
    cut = sqrt(Complex[D](-9.0, -0.0))

  assert narrow[1] == Real[H](2.0)
  assert a/unit == a
  assert tiny/tiny == unit
  assert cut == Complex[D](0.0, -3.0)
  assert inv(Complex[S](0.0, 0.5)) == Complex[S](0.0, -2.0)

remix.init()
testPacked()
testValues()
remix.finalize()
