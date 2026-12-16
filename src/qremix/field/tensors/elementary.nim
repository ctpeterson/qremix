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

func working[T: SomeFloat](x: T): float64 {.acceleratorInline.} = float64(x)
func working(x: Half): float64 {.acceleratorInline.} = float64(toSingle(x))
func working[P: static[int]](
  x: Real[P]
): float64 {.untyped, acceleratorInline.} = toDouble(x)

func rounded[T: SomeFloat|Half](
  t: typedesc[T];
  x: float64
): T {.untyped, acceleratorInline.} =
  convertPrecision(T, x)

func rounded[P: static[int]](
  t: typedesc[Real[P]];
  x: float64
): Real[P] {.untyped, acceleratorInline.} = makeReal[P](x)

template unaryWord(fn, x: untyped) {.untyped.} =
  result = default(typeof(x))
  for i in 0..<x.data.len:
    result.data[i] = rounded(typeof(x.data[i]), fn(working(x.data[i])))

template binaryWord(fn, x, y: untyped) {.untyped.} =
  result = default(typeof(x))
  for i in 0..<x.data.len:
    let z = fn(working(x.data[i]), working(y.data[i]))
    result.data[i] = rounded(typeof(x.data[i]), z)

func reciprocal(x: float64): float64 {.acceleratorInline.} = 1.0/x
func reciprocalSqrt(
  x: float64
): float64 {.acceleratorInline.} = 1.0/deviceSqrt(x)

# Lane by lane, each evaluated in double precision and rounded back to its own.

func abs*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(abs, x)

func inv*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(reciprocal, x)

func rsqrt*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(reciprocalSqrt, x)

func sqrt*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceSqrt, x)

func sin*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceSin, x)

func cos*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceCos, x)

func acos*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceAcos, x)

func tanh*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceTanh, x)

func exp*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceExp, x)

func expm1*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceExpm1, x)

func ln*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceLog, x)

func ln1p*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceLog1p, x)

func erfc*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceErfc, x)

func arctan*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceAtan, x)

func trunc*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  unaryWord(deviceTrunc, x)

func atan2*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L],
  y: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  binaryWord(deviceAtan2, x, y)

func copySign*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L],
  y: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  binaryWord(deviceCopySign, x, y)

func min*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L],
  y: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  binaryWord(min, x, y)

func max*[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L],
  y: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  binaryWord(max, x, y)

# The same for a single real number, which is what a kernel of a GPU gets.

func abs*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](abs(toDouble(x)))

func inv*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](reciprocal(toDouble(x)))

func rsqrt*[P: static[int]](
  x: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](reciprocalSqrt(toDouble(x)))

func sqrt*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceSqrt(toDouble(x)))

func sin*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceSin(toDouble(x)))

func cos*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceCos(toDouble(x)))

func acos*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceAcos(toDouble(x)))

func tanh*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceTanh(toDouble(x)))

func exp*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceExp(toDouble(x)))

func expm1*[P: static[int]](
  x: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceExpm1(toDouble(x)))

func ln*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceLog(toDouble(x)))

func ln1p*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceLog1p(toDouble(x)))

func erfc*[P: static[int]](x: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceErfc(toDouble(x)))

func arctan*[P: static[int]](
  x: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceAtan(toDouble(x)))

func trunc*[P: static[int]](
  x: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceTrunc(toDouble(x)))

func atan2*[P: static[int]](
  x, y: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceAtan2(toDouble(x), toDouble(y)))

func copySign*[P: static[int]](
  x, y: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](deviceCopySign(toDouble(x), toDouble(y)))

func min*[P: static[int]](
  x, y: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](min(toDouble(x), toDouble(y)))

func max*[P: static[int]](
  x, y: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](max(toDouble(x), toDouble(y)))

func `<`*[P: static[int]](x, y: Real[P]): bool {.untyped, acceleratorInline.} =
  toDouble(x) < toDouble(y)

func `<`*[P: static[int]](
  x: Real[P];
  y: float64
): bool {.untyped, acceleratorInline.} =
  toDouble(x) < y

func `<`*[P: static[int]](
  x: float64;
  y: Real[P]
): bool {.untyped, acceleratorInline.} =
  x < toDouble(y)

func `<=`*[P: static[int]](x, y: Real[P]): bool {.untyped, acceleratorInline.} =
  toDouble(x) <= toDouble(y)

func `<=`*[P: static[int]](
  x: Real[P];
  y: float64
): bool {.untyped, acceleratorInline.} =
  toDouble(x) <= y

func `<=`*[P: static[int]](
  x: float64;
  y: Real[P]
): bool {.untyped, acceleratorInline.} =
  x <= toDouble(y)

func sqrt*[P: static[int]](
  z: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  ## Principal square root. The sign of imaginary zero selects the branch cut.
  let
    x = working(z.re)
    y = working(z.im)
    scale = max(abs(x), abs(y))

  if abs(y) == Inf: return makeComplex[P](Inf, y)
  if x == Inf:
    return makeComplex[P](Inf, if y == y: deviceCopySign(0.0, y) else: NaN)
  if x == -Inf:
    return makeComplex[P](if y == y: 0.0 else: NaN, deviceCopySign(Inf, y))
  if x != x or y != y: return makeComplex[P](NaN, NaN)
  if scale == 0.0: return makeComplex[P](0.0, y)

  let
    u = x/scale
    v = y/scale
    t = deviceSqrt(0.5*(deviceSqrt(u*u + v*v) + abs(u)))*deviceSqrt(scale)

  if x >= 0.0: makeComplex[P](t, y/(2.0*t))
  else: makeComplex[P](abs(y)/(2.0*t), deviceCopySign(t, y))

func scaledQuotient(
  a: float64,
  b: float64,
  c: float64,
  d: float64;
  norm: float64;
  exponent: int32
): float64 {.acceleratorInline.} =
  # Compute (ab+cd)/(norm*2^exponent). Scale each product separately so a
  # small component can survive even when the other component is near overflow.
  let
    p = a != 0.0 and b != 0.0
    q = c != 0.0 and d != 0.0

  if not p and not q: return (a*b + c*d)/norm
  let
    ea = if p: deviceIlogb(a) else: 0'i32
    eb = if p: deviceIlogb(b) else: 0'i32
    ec = if q: deviceIlogb(c) else: 0'i32
    ed = if q: deviceIlogb(d) else: 0'i32
    e = if not p: ec+ed elif not q: ea+eb else: max(ea+eb, ec+ed)
    x = if p: deviceScalbn(deviceScalbn(a, -ea)*deviceScalbn(b, -eb), ea+eb-e)
    else: a*b
    y = if q: deviceScalbn(deviceScalbn(c, -ec)*deviceScalbn(d, -ed), ec+ed-e)
    else: c*d

  deviceScalbn((x+y)/norm, e-exponent)

func `/`*[P: static[int]](
  a, b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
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
    return makeComplex[P](infinity*ar, infinity*ai)

  if na == Inf and nb < Inf:
    let
      x = deviceCopySign(float64(abs(ar) == Inf), ar)
      y = deviceCopySign(float64(abs(ai) == Inf), ai)
    return makeComplex[P](Inf*(x*br + y*bi), Inf*(y*br - x*bi))
  if nb == Inf and na < Inf:
    let
      x = deviceCopySign(float64(abs(br) == Inf), br)
      y = deviceCopySign(float64(abs(bi) == Inf), bi)
    return makeComplex[P](0.0*(ar*x + ai*y), 0.0*(ai*x - ar*y))

  if not (na < Inf and nb < Inf): return makeComplex[P](NaN, NaN)
  let
    eb = deviceIlogb(nb)
    u = deviceScalbn(br, -eb)
    v = deviceScalbn(bi, -eb)
    norm = u*u + v*v

  makeComplex[P](scaledQuotient(ar, br, ai, bi, norm, 2*eb),
             scaledQuotient(ai, br, -ar, bi, norm, 2*eb))

func `/`*[P: static[int]](
  a: Real[P];
  b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  makeComplex[P](toDouble(a))/b

func `/`*[P: static[int]](
  a: float64;
  b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  makeComplex[P](a)/b

func inv*[P: static[int]](
  z: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  makeComplex[P](1.0)/z

func modulus(x, y: float64): float64 {.acceleratorInline.} =
  # |x + iy|, scaled so that neither square overflows or underflows
  let
    a = abs(x)
    b = abs(y)
    big = max(a, b)
    small = min(a, b)

  if big == 0.0 or big == Inf or small != small: return big + small
  let r = small/big
  big*deviceSqrt(1.0 + r*r)

func abs*[P: static[int]](
  z: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## The modulus |z|, without overflow or underflow in between
  makeReal[P](modulus(working(z.re), working(z.im)))

func arg*[P: static[int]](
  z: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## The argument of z, in (-π, π]. The sign of imaginary zero selects the
  ## side of the cut along the negative real axis.
  makeReal[P](deviceAtan2(working(z.im), working(z.re)))

func exp*[P: static[int]](
  z: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  ## e^z = e^x (cos y + i sin y)
  let
    y = working(z.im)
    r = deviceExp(working(z.re))

  makeComplex[P](r*deviceCos(y), r*deviceSin(y))

func ln*[P: static[int]](
  z: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  ## The principal logarithm, ln |z| + i arg z, with its cut along the
  ## negative real axis
  let
    x = working(z.re)
    y = working(z.im)

  makeComplex[P](deviceLog(modulus(x, y)), deviceAtan2(y, x))

# Packed complex numbers, one lane at a time

func sqrt*[P, L: static[int]](
  z: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, sqrt(laneValue(z, i)))

func `/`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, laneValue(a, i)/laneValue(b, i))

func `/`*[P, L: static[int]](
  a: PackedComplex[P, L];
  b: Complex[P]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  a/broadcast(b, L)

func `/`*[A: SomeNumber|Real|Complex; P, L: static[int]](
  a: A;
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, a/laneValue(b, i))

func inv*[P, L: static[int]](
  z: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, inv(laneValue(z, i)))

func abs*[P, L: static[int]](
  z: PackedComplex[P, L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  result = default(Word[Real[P], L])
  for i in 0..<L: result.data[i] = abs(laneValue(z, i))

func arg*[P, L: static[int]](
  z: PackedComplex[P, L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  result = default(Word[Real[P], L])
  for i in 0..<L: result.data[i] = arg(laneValue(z, i))

func exp*[P, L: static[int]](
  z: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, exp(laneValue(z, i)))

func ln*[P, L: static[int]](
  z: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, ln(laneValue(z, i)))

func realPart[T: SomeNumber|Real|Word](x: T): T {.acceleratorInline.} = x

func realPart[P: static[int]](
  x: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: x.re)

func realPart[P, L: static[int]](
  x: PackedComplex[P, L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  result = default(Word[Real[P], L])
  for i in 0..<L: result.data[i] = Real[P](value: x.re.data[i])

template redot*[
  T: SomeNumber|Real|Complex|Word|PackedComplex|Vector|TaggedMatrix
](
  a: T,
  b: T
): untyped {.untyped.} =
  ## Real part of the Hermitian site inner product, with SIMD lanes independent.
  realPart(dot(a, b))

template norm2*[T: SomeNumber|Real|Word|PackedComplex|Vector|TaggedMatrix](
  x: T
): untyped {.untyped.} =
  ## The sum of the squared moduli of the components, lane by lane
  redot(x, x)
