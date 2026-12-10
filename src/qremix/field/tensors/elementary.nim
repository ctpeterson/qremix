#[
file: src/qremix/field/tensors/elementary.nim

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

## Elementary functions on scalar and SIMD site values. Included by tensors
## so that scalar and packed overloads share the same mathematical interface.

func working[T: SomeFloat](x: T): float64 = float64(x)
func working(x: Half): float64 = float64(toSingle(x))
func working[P: static[int]](x: Real[P]): float64 {.untyped.} = toDouble(x)

func rounded[T: SomeFloat|Half](t: typedesc[T]; x: float64): T {.untyped.} =
  convertPrecision(T, x)

func rounded[P: static[int]](
  t: typedesc[Real[P]];
  x: float64
): Real[P] {.untyped.} = real[P](x)

template unaryWord(fn, x: untyped) {.untyped.} =
  result = default(typeof(x))
  for i in 0..<x.data.len:
    result.data[i] = rounded(typeof(x.data[i]), fn(working(x.data[i])))

template binaryWord(fn, x, y: untyped) {.untyped.} =
  result = default(typeof(x))
  for i in 0..<x.data.len:
    let z = fn(working(x.data[i]), working(y.data[i]))
    result.data[i] = rounded(typeof(x.data[i]), z)

func reciprocal(x: float64): float64 = 1.0/x
func reciprocalSqrt(x: float64): float64 = 1.0/deviceSqrt(x)

func abs*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(abs, x)

func inv*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(reciprocal, x)

func rsqrt*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(reciprocalSqrt, x)

func sqrt*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceSqrt, x)

func sin*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceSin, x)

func cos*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceCos, x)

func acos*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceAcos, x)

func tanh*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceTanh, x)

func exp*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceExp, x)

func expm1*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceExpm1, x)

func ln*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceLog, x)

func ln1p*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceLog1p, x)

func erfc*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceErfc, x)

func arctan*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceAtan, x)

func trunc*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped.} =
  unaryWord(deviceTrunc, x)

func atan2*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L],
  y: Word[T, L]
): Word[T, L] {.untyped.} =
  binaryWord(deviceAtan2, x, y)

func copySign*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L],
  y: Word[T, L]
): Word[T, L] {.untyped.} =
  binaryWord(deviceCopySign, x, y)

func min*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L],
  y: Word[T, L]
): Word[T, L] {.untyped.} =
  binaryWord(min, x, y)

func max*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L],
  y: Word[T, L]
): Word[T, L] {.untyped.} =
  binaryWord(max, x, y)

func sqrt*[P: static[int]](z: Complex[P]): Complex[P] {.untyped.} =
  ## Principal square root. The sign of imaginary zero selects the branch cut.
  let
    x = working(z.re)
    y = working(z.im)
    scale = max(abs(x), abs(y))

  if abs(y) == Inf: return complex[P](Inf, y)
  if x == Inf:
    return complex[P](Inf, if y == y: deviceCopySign(0.0, y) else: NaN)
  if x == -Inf:
    return complex[P](if y == y: 0.0 else: NaN, deviceCopySign(Inf, y))
  if x != x or y != y: return complex[P](NaN, NaN)
  if scale == 0.0: return complex[P](0.0, y)

  let
    u = x/scale
    v = y/scale
    t = deviceSqrt(0.5*(deviceSqrt(u*u + v*v) + abs(u)))*deviceSqrt(scale)

  if x >= 0.0: complex[P](t, y/(2.0*t))
  else: complex[P](abs(y)/(2.0*t), deviceCopySign(t, y))

func scaledQuotient(
  a, b, c, d: float64;
  norm: float64;
  exponent: int32
): float64 =
  # Compute (ab+cd)/(norm*2^exponent). Scale each product separately so a
  # small component can survive even when the other component is near overflow.
  let
    p = a != 0.0 and b != 0.0
    q = c != 0.0 and d != 0.0

  if not p and not q: return (a*b+c*d)/norm
  let
    ea = if p: deviceIlogb(a) else: 0'i32
    eb = if p: deviceIlogb(b) else: 0'i32
    ec = if q: deviceIlogb(c) else: 0'i32
    ed = if q: deviceIlogb(d) else: 0'i32
    e = if not p: ec+ed elif not q: ea+eb else: max(ea+eb, ec+ed)
    x = if p:
      deviceScalbn(deviceScalbn(a, -ea)*deviceScalbn(b, -eb), ea+eb-e)
    else: a*b
    y = if q:
      deviceScalbn(deviceScalbn(c, -ec)*deviceScalbn(d, -ed), ec+ed-e)
    else: c*d

  deviceScalbn((x+y)/norm, e-exponent)

func `/`*[P: static[int]](a, b: Complex[P]): Complex[P] {.untyped.} =
  ## Scale the denominator and cross products by exact powers of two.
  let
    ar = working(a.re)
    ai = working(a.im)
    br = working(b.re)
    bi = working(b.im)
    na = max(abs(ar), abs(ai))
    nb = max(abs(br), abs(bi))

  if nb == 0.0:
    let infinity = deviceCopySign(Inf, br)
    return complex[P](infinity*ar, infinity*ai)

  if na == Inf and nb < Inf:
    let
      x = deviceCopySign(float64(abs(ar) == Inf), ar)
      y = deviceCopySign(float64(abs(ai) == Inf), ai)
    return complex[P](Inf*(x*br+y*bi), Inf*(y*br-x*bi))
  if nb == Inf and na < Inf:
    let
      x = deviceCopySign(float64(abs(br) == Inf), br)
      y = deviceCopySign(float64(abs(bi) == Inf), bi)
    return complex[P](0.0*(ar*x+ai*y), 0.0*(ai*x-ar*y))

  if not (na < Inf and nb < Inf): return complex[P](NaN, NaN)
  let
    eb = deviceIlogb(nb)
    u = deviceScalbn(br, -eb)
    v = deviceScalbn(bi, -eb)
    norm = u*u + v*v

  complex[P](scaledQuotient(ar, br, ai, bi, norm, 2*eb),
             scaledQuotient(ai, br, -ar, bi, norm, 2*eb))

func inv*[P: static[int]](z: Complex[P]): Complex[P] {.untyped.} =
  complex[P](1.0)/z

func sqrt*[P, L: static[int]](
  z: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, sqrt(laneValue(z, i)))

func `/`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, laneValue(a, i)/laneValue(b, i))

func inv*[P, L: static[int]](
  z: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, inv(laneValue(z, i)))

func realPart[T: SomeNumber|Real|Word](x: T): T = x

func realPart[P: static[int]](x: Complex[P]): Real[P] {.untyped.} =
  Real[P](value: x.re)

func realPart[P, L: static[int]](
  x: PackedComplex[P, L]
): Word[Real[P], L] {.untyped.} =
  result = default(Word[Real[P], L])
  for i in 0..<L: result.data[i] = Real[P](value: x.re.data[i])

template redot*[T: SomeNumber|Real|Complex|Word|PackedComplex|Vector|Matrix](
  a: T,
  b: T
): untyped {.untyped.} =
  ## Real part of the Hermitian site inner product, with SIMD lanes independent.
  realPart(dot(a, b))

template norm2*[T: SomeNumber|Real|Word|PackedComplex|Vector|Matrix](
  x: T
): untyped {.untyped.} = redot(x, x)
