#[
file: src/qremix/rng/distribution.nim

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

## Integer, real and normal distributions for the QrEmiX random streams.

from qremix/layout/geometry import require
import qremix/backend/devicemath

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  UniformInt* = object
    lo, hi: int
  UniformRealClosedClosed* = object
    lo, hi: float64
  UniformRealClosedOpen* = object
    lo, hi: float64
  UniformRealOpenOpen* = object
    lo, hi: float64

type
  NormalAlgorithm* = enum naBoxMuller, naPolar, naCDF

type
  NormalDistribution* = object
    mean, stddev: float64
    alg: NormalAlgorithm

proc uniformInt*(min, max: int): UniformInt =
  ## Integers from min to max, both included
  require(min <= max, "uniform integer interval is empty")
  UniformInt(lo: min, hi: max)

func fullWord[R](r: var R): uint {.untyped, acceleratorInline.} =
  # Reject the incomplete power-of-two range before joining independent draws.
  if R.high == high(uint): return r.next()
  let alphabet = R.high + 1'u
  var
    limit = 1'u
    width = 0
    filled = 0

  while limit <= alphabet div 2:
    limit = limit shl 1
    inc width

  result = 0
  while filled < sizeof(uint)*8:
    var digit = r.next()
    while digit >= limit: digit = r.next()
    result = (result shl width) or digit
    filled += width

func generate*[R](d: UniformInt; r: var R): int {.untyped, acceleratorInline.} =
  ## Sample without modulo bias, including a full machine-width signed interval.
  let
    span = cast[uint](d.hi) - cast[uint](d.lo) + 1'u
    alphabet = R.high + 1'u
  var offset = 0'u

  if span == 0: offset = fullWord(r)
  elif span <= alphabet:
    let limit = alphabet - alphabet mod span
    var digit = r.next()

    while digit >= limit: digit = r.next()
    offset = digit mod span
  else:
    let threshold = (0'u - span) mod span
    var digit = fullWord(r)

    while digit < threshold: digit = fullWord(r)
    offset = digit mod span
  cast[int](cast[uint](d.lo) + offset)

proc uniformRealClosedClosed*(min, max: float64): UniformRealClosedClosed =
  require(min <= max and min > -Inf and max < Inf, "invalid closed interval")
  UniformRealClosedClosed(lo: min, hi: max)

proc uniformRealClosedOpen*(min, max: float64): UniformRealClosedOpen =
  require(min < max and min > -Inf and max < Inf, "invalid half-open interval")
  UniformRealClosedOpen(lo: min, hi: max)

proc uniformRealOpenOpen*(min, max: float64): UniformRealOpenOpen =
  require(
    min < max and min > -Inf and max < Inf and deviceNextAfter(min, max) < max,
    "no representable open interval"
  )
  UniformRealOpenOpen(lo: min, hi: max)

func interpolate(lo, hi, t: float64): float64 =
  if t == 0.0: lo
  elif t == 1.0: hi
  elif lo < 0.0 and hi > 0.0: (1.0 - t)*lo + t*hi
  else: lo + (hi - lo)*t

func generate*[R](d: UniformRealClosedClosed; r: var R): float64 {.untyped.} =
  interpolate(d.lo, d.hi, float64(r.next())/float64(R.high))

func generate*[R](d: UniformRealClosedOpen; r: var R): float64 {.untyped.} =
  result = interpolate(d.lo, d.hi, float64(r.next())/(float64(R.high) + 1.0))
  if result >= d.hi: result = deviceNextAfter(d.hi, d.lo)

func generate*[R](d: UniformRealOpenOpen; r: var R): float64 {.untyped.} =
  let t = (float64(r.next()) + 0.5)/(float64(R.high) + 1.0)

  result = interpolate(d.lo, d.hi, t)
  if result <= d.lo: result = deviceNextAfter(d.lo, d.hi)
  elif result >= d.hi: result = deviceNextAfter(d.hi, d.lo)

proc normalDistribution*(
  mean: float64 = 0.0;
  stddev: float64 = 1.0;
  alg: NormalAlgorithm = naBoxMuller
): NormalDistribution =
  ## Normal variates of this mean and standard deviation, by the algorithm
  require(mean > -Inf and mean < Inf, "invalid normal mean")
  require(stddev >= 0.0 and stddev < Inf, "invalid normal standard deviation")
  NormalDistribution(mean: mean, stddev: stddev, alg: alg)

func gaussianBoxMuller*[R](r: var R): float64 {.untyped.} =
  ## A standard normal variate by the Box-Muller transform, from two draws
  let
    h = float64(R.high)
    v = (-1.0/(h + 1.0))*(0.5 + float64(r.next()))
    radius = deviceSqrt(-2.0*deviceLog1p(v))
    phi = (3.141592653589793/(h + 1.0))*(float64(r.next()) - 0.5*h)

  radius*deviceSin(phi)

func gaussianPolar*[R](r: var R): float64 {.untyped.} =
  ## A standard normal variate by Marsaglia's polar method. It draws pairs
  ## until one is inside the unit circle, and returns one variate of two.
  let
    h = float64(R.high)
    scale = 2.0/(h + 1.0)
    bias = 0.5*h

  while true:
    let
      x = scale*(float64(r.next()) - bias)
      y = scale*(float64(r.next()) - bias)
      s = x*x + y*y

    if s > 0.0 and s < 1.0: return x*deviceSqrt(-2.0*deviceLog(s)/s)

func gaussianCDF*[R](r: var R): float64 {.untyped, acceleratorInline.} =
  ## Invert erfc for a midpoint probability. Even end draws are finite.
  let
    quantile = (2.0/(float64(R.high) + 1.0))*(0.5 + float64(r.next()))
    y = if quantile > 1.0: 2.0 - quantile else: quantile
  var x = 0.0

  for i in 0..<48:
    let delta = 0.886226925452758*deviceExp(x*x)*(y - deviceErfc(x))
    x -= delta
    if delta > -1e-14 and delta < 1e-14: break

  if quantile > 1.0: -1.4142135623730951*x
  else: 1.4142135623730951*x

func generate*[R](
  d: NormalDistribution;
  r: var R
): float64 {.untyped, acceleratorInline.} =
  let z = case d.alg
    of naBoxMuller: gaussianBoxMuller(r)
    of naPolar: gaussianPolar(r)
    of naCDF: gaussianCDF(r)

  d.mean + d.stddev*z
