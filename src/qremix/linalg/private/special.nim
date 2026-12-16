#[
file: src/qremix/linalg/private/special.nim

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

## Special functions of the real numbers of one site, or of one SIMD word of
## sites, evaluated lane by lane in double precision, and the numbers of
## squarings that scaling and squaring takes in each lane. Included by the
## modules of matrix functions, so that these stay private to each of them.
##
## A real site value is `Real[P]` for one site and `Word[Real[P], L]` for a
## word of L sites. Lanes never look at each other except in `largestLane`,
## which gives the number of steps a masked loop over the lanes of a word
## takes. Lanes compute both sides of each choice and select, so there are no
## branches on values.

import qremix/backend/devicemath

{.push noinit.}

# The parts of site numbers, and numbers made from them

func reOf[P: static[int]](x: Real[P]): Real[P] {.acceleratorInline.} = x

func reOf[P, L: static[int]](
  x: Word[Real[P], L]
): Word[Real[P], L] {.acceleratorInline.} = x

func reOf[P: static[int]](
  z: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: z.re)

func reOf[P, L: static[int]](
  z: PackedComplex[P, L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = Real[P](value: z.re.data[i])

func imOf[P: static[int]](
  z: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: z.im)

func imOf[P, L: static[int]](
  z: PackedComplex[P, L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = Real[P](value: z.im.data[i])

func entryOf[P: static[int]](
  t: typedesc[Real[P]];
  re: Real[P]
): Real[P] {.acceleratorInline.} =
  ## The number of type t with real part re, and imaginary part im if given
  re

func entryOf[P: static[int]](
  t: typedesc[Complex[P]];
  re, im: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: re.value, im: im.value)

func entryOf[P: static[int]](
  t: typedesc[Complex[P]];
  re: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: re.value, im: (0.0*re).value)

func entryOf[P, L: static[int]](
  t: typedesc[Word[Real[P], L]];
  re: Word[Real[P], L]
): Word[Real[P], L] {.acceleratorInline.} =
  re

func entryOf[P, L: static[int]](
  t: typedesc[PackedComplex[P, L]];
  re, im: Word[Real[P], L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  for i in 0..<L:
    result.re.data[i] = re.data[i].value
    result.im.data[i] = im.data[i].value

func entryOf[P, L: static[int]](
  t: typedesc[PackedComplex[P, L]];
  re: Word[Real[P], L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  entryOf(PackedComplex[P, L], re, 0.0*re)

func expi[P: static[int]](
  x: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  ## e^(ix) for a real x
  entryOf(Complex[P], cos(x), sin(x))

func expi[P, L: static[int]](
  x: Word[Real[P], L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  entryOf(PackedComplex[P, L], cos(x), sin(x))

# Special functions of real site values, lane by lane in double precision

func cardinalSine(x: float64): float64 {.acceleratorInline.} =
  ## sin(x)/x, and its series where x is too small to divide by
  let
    series = 1.0 - x*x/6.0
    quotient = deviceSin(x)/x
  if abs(x) < 1.0e-4: series else: quotient

func xiOne(x: float64): float64 {.acceleratorInline.} =
  ## (x cos x - sin x)/x³ = Σ_k (-1)^k 2k x^(2k-2)/(2k+1)!, k ≥ 1, the ξ₁ of
  ## Morningstar and Peardon, by its series where the formula cancels
  let y = x*x
  var
    term = -1.0/3.0
    series = term
  for k in 2..10:
    let j = float64(k)
    term = -term*y*j/((j - 1.0)*(2.0*j)*(2.0*j + 1.0))
    series = series + term
  result = (x*deviceCos(x) - deviceSin(x))/(x*y)
  if abs(x) < 1.0: result = series

func sinc[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](cardinalSine(toDouble(x)))

func sinc[P, L: static[int]](
  x: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = sinc(x.data[i])

func xi1[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](xiOne(toDouble(x)))

func xi1[P, L: static[int]](
  x: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = xi1(x.data[i])

# Scaling and squaring. A matrix of norm n is scaled by 2^-s, with s the
# smallest count that brings it within theta, and squared s times. For one
# site s is a number; for a word it is a number in each lane, and a loop over
# the squarings runs to the largest of them, each lane taking only its own.

func squaringCount(n, theta: float64; most: int): int {.acceleratorInline.} =
  ## The smallest s ≥ 0 with n/2^s < theta, at most `most`. ilogb takes the
  ## exponent without a branch; NaN and infinity give `most`.
  let
    e = int64(deviceIlogb(n/theta)) + 1
    s = int(min(int64(most), max(0'i64, e)))
  if n != n: most else: s

func squarings[P: static[int]](
  n: Real[P];
  theta: float64;
  most: int
): int {.untyped, acceleratorInline.} =
  squaringCount(toDouble(n), theta, most)

func squarings[P, L: static[int]](
  n: Word[Real[P], L];
  theta: float64;
  most: int
): Word[int, L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = squarings(n.data[i], theta, most)

func largestLane(s: int): int {.acceleratorInline.} = s

func largestLane[L: static[int]](
  s: Word[int, L]
): int {.untyped, acceleratorInline.} =
  result = s.data[0]
  for i in 1..<L: result = max(result, s.data[i])

func halvings[P: static[int]](
  s: int;
  n: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## 2^-s, exactly
  makeReal[P](deviceScalbn(1.0, int32(-s)))

func halvings[P, L: static[int]](
  s: Word[int, L];
  n: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = halvings(s.data[i], n.data[i])

func doublings[P: static[int]](
  s: int;
  n: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## 2^s, exactly
  makeReal[P](deviceScalbn(1.0, int32(s)))

func doublings[P, L: static[int]](
  s: Word[int, L];
  n: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = doublings(s.data[i], n.data[i])

func nearestWhole(x: float64): float64 {.acceleratorInline.} =
  ## The integer nearest x, halves away from zero
  deviceTrunc(x + deviceCopySign(0.5, x))

func nearest[P: static[int]](
  x: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](nearestWhole(toDouble(x)))

func nearest[P, L: static[int]](
  x: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = nearest(x.data[i])

# The eigenphases of a matrix of SU(3) from its trace t: by Cayley and
# Hamilton its eigenvalues are the roots of λ³ - t λ² + t̄ λ - 1, which
# Cardano's formula gives (Higham, "Accuracy and Stability of Numerical
# Algorithms", 2nd ed. (SIAM, 2002), section 1.8, for the choice of the
# larger root). Near a double or triple root they are accurate to the square
# or cube root of the rounding, which is ample for finding the largest gap
# between them on the unit circle, the only use made of them.

func cubeRootCut(tr, ti: float64): float64 {.acceleratorInline.} =
  ## The middle of the largest gap between the eigenphases of a matrix of
  ## SU(3) of trace tr + i ti, less π
  let
    s2r = tr*tr - ti*ti
    s2i = 2.0*tr*ti
    s3r = s2r*tr - s2i*ti
    s3i = s2r*ti + s2i*tr
    pr = tr - s2r/3.0
    pi = -ti - s2i/3.0
    qr = -2.0*s3r/27.0 + (tr*tr + ti*ti)/3.0 - 1.0
    qi = -2.0*s3i/27.0
    p2r = pr*pr - pi*pi
    p2i = 2.0*pr*pi
    p3r = (p2r*pr - p2i*pi)/27.0
    p3i = (p2r*pi + p2i*pr)/27.0
    dr = 0.25*(qr*qr - qi*qi) + p3r
    di = 0.5*qr*qi + p3i
    dm = deviceSqrt(dr*dr + di*di)
    sr = deviceSqrt(0.5*max(dm + dr, 0.0))
    si = deviceCopySign(deviceSqrt(0.5*max(dm - dr, 0.0)), di)
    ar = -0.5*qr + sr
    ai = -0.5*qi + si
    br = -0.5*qr - sr
    bi = -0.5*qi - si
    first = ar*ar + ai*ai >= br*br + bi*bi
    cr = (if first: ar else: br)
    ci = (if first: ai else: bi)
    size = deviceExp(deviceLog(deviceSqrt(cr*cr + ci*ci))/3.0)
    angle = deviceAtan2(ci, cr)/3.0
  var phases = [0.0, 0.0, 0.0]
  for k in 0..<3:
    let
      turn = angle + float64(k)*2.0943951023931957
      ur = size*deviceCos(turn)
      ui = size*deviceSin(turn)
      scale = 1.0/(3.0*size*size + 1e-300)
      mr = ur - (pr*ur + pi*ui)*scale
      mi = ui - (pi*ur - pr*ui)*scale
    phases[k] = deviceAtan2(mi + ti/3.0, mr + tr/3.0)
  let
    low = min(min(phases[0], phases[1]), phases[2])
    high = max(max(phases[0], phases[1]), phases[2])
    middle = phases[0] + phases[1] + phases[2] - low - high
    below = middle - low
    above = high - middle
    around = low + 6.283185307179586 - high
    centre = (if below >= above: low + 0.5*below else: middle + 0.5*above)
    widest = max(below, above)
  (if widest >= around: centre else: high + 0.5*around) - 3.141592653589793

func su3Cut[P: static[int]](
  t: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](cubeRootCut(t.re, t.im))

func su3Cut[P, L: static[int]](
  t: PackedComplex[P, L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L:
    result.data[i] = makeReal[P](cubeRootCut(t.re.data[i], t.im.data[i]))

{.pop.}
