#[
file: src/qremix/linalg/scalars.nim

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

## The numbers that the site algorithms of qremix/linalg are made of, and the
## few operations on them that tensors does not give. A matrix holds Real[P]
## or Complex[P] at one site, and Word[Real[P], L] or PackedComplex[P, L] for
## the L sites of a SIMD word. The real counterpart of each, which eigenvalues,
## singular values and norms have, is Real[P] or Word[Real[P], L]; a
## comparison of two gives a bool or a mask, `Word[bool, L]`, for
## `remixChoose`. Everything here is branch-free on words.

import qremix/field/tensors

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

# The real and imaginary parts of a number

func realComponent*[P: static[int]](
  x: Real[P]
): Real[P] {.acceleratorInline.} = x

func realComponent*[P: static[int]](
  x: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## The real part, as the real counterpart of x
  Real[P](value: x.re)

func realComponent*[P, L: static[int]](
  x: Word[Real[P], L]
): Word[Real[P], L] {.acceleratorInline.} =
  x

func realComponent*[P, L: static[int]](
  x: PackedComplex[P, L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = Real[P](value: x.re.data[i])

func imagPart*[P: static[int]](
  x: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## The imaginary part, zero for a real number
  default(Real[P])

func imagPart*[P: static[int]](
  x: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: x.im)

func imagPart*[P, L: static[int]](
  x: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  default(Word[Real[P], L])

func imagPart*[P, L: static[int]](
  x: PackedComplex[P, L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = Real[P](value: x.im.data[i])

# Numbers made from their parts, and constants, of the type of a matrix's
# numbers

func element*[P: static[int]](
  t: typedesc[Real[P]];
  re: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## The number of type t with real part re and no imaginary part
  re

func element*[P: static[int]](
  t: typedesc[Complex[P]];
  re: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: re.value, im: default(Real[P]).value)

func element*[P, L: static[int]](
  t: typedesc[Word[Real[P], L]];
  re: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  re

func element*[P, L: static[int]](
  t: typedesc[PackedComplex[P, L]];
  re: Word[Real[P], L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: result.re.data[i] = re.data[i].value

func element*[P: static[int]](
  t: typedesc[Real[P]];
  re, im: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## re + i im as a number of type t; a real t keeps re
  re

func element*[P: static[int]](
  t: typedesc[Complex[P]];
  re, im: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: re.value, im: im.value)

func element*[P, L: static[int]](
  t: typedesc[Word[Real[P], L]];
  re, im: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  re

func element*[P, L: static[int]](
  t: typedesc[PackedComplex[P, L]];
  re, im: Word[Real[P], L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  for i in 0..<L:
    result.re.data[i] = re.data[i].value
    result.im.data[i] = im.data[i].value

func constant*[P: static[int]](
  t: typedesc[Real[P]];
  x: float64
): Real[P] {.untyped, acceleratorInline.} =
  ## x as a number of type t
  Real[P](x)

func constant*[P: static[int]](
  t: typedesc[Complex[P]];
  x: float64
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](x)

func constant*[P, L: static[int]](
  t: typedesc[Word[Real[P], L]];
  x: float64
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  splat(Word[Real[P], L], Real[P](x))

func constant*[P, L: static[int]](
  t: typedesc[PackedComplex[P, L]];
  x: float64
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  broadcast(Complex[P](x), L)

func realConstant*[P: static[int]](
  t: typedesc[Real[P]];
  x: float64
): Real[P] {.untyped, acceleratorInline.} =
  ## x as the real counterpart of the numbers of type t
  Real[P](x)

func realConstant*[P: static[int]](
  t: typedesc[Complex[P]];
  x: float64
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](x)

func realConstant*[P, L: static[int]](
  t: typedesc[Word[Real[P], L]];
  x: float64
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  splat(Word[Real[P], L], Real[P](x))

func realConstant*[P, L: static[int]](
  t: typedesc[PackedComplex[P, L]];
  x: float64
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  splat(Word[Real[P], L], Real[P](x))

func complexified*[P: static[int]](
  x: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  ## x as a complex number, unchanged if it is one
  Complex[P](re: x.value, im: default(Real[P]).value)

func complexified*[P: static[int]](
  x: Complex[P]
): Complex[P] {.acceleratorInline.} = x

func complexified*[P, L: static[int]](
  x: Word[Real[P], L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: result.re.data[i] = x.data[i].value

func complexified*[P, L: static[int]](
  x: PackedComplex[P, L]
): PackedComplex[P, L] {.acceleratorInline.} =
  x

template isComplexType*(t: typedesc): bool {.untyped.} =
  ## Whether the numbers of type t, Real, Complex, Word or PackedComplex,
  ## are complex
  wideType(laneType(t)) is Complex[D]

# Masks

func allLanes*[P: static[int]](
  x: Real[P];
  value: bool
): bool {.acceleratorInline.} = value

func allLanes*[P, L: static[int]](
  x: Word[Real[P], L];
  value: bool
): Word[bool, L] {.untyped, acceleratorInline.} =
  ## A mask with value in every lane, of the shape that comparing x gives
  for i in 0..<L: result.data[i] = value

func anyLane*(mask: bool): bool {.acceleratorInline.} = mask

func anyLane*[L: static[int]](
  mask: Word[bool, L]
): bool {.untyped, acceleratorInline.} =
  ## Whether any lane of a mask is true
  result = false
  for i in 0..<L: result = result or mask.data[i]

# Sites that a closed form fails

func laneValue*(x: float64; lane: int): float64 {.acceleratorInline.} =
  ## A number that is the same in every lane, as fallBack passes it on
  x

template fallBack*(ok, target, compute, x: untyped) {.untyped.} =
  ## Where ok is false, target = compute(x), computed for those sites alone:
  ## a branch at one site, as on a GPU, and on a CPU a loop over the lanes of
  ## the word whose ok is false, each computed as one site. This is how a
  ## fast closed form hands its rare failures to a reliable general method,
  ## as the unitary projection of Grid-HISQ, a fork of Grid
  ## (https://github.com/paboyle/Grid), does, without the cost of the
  ## general method at every site. See ATTRIBUTION.md.
  when typeof(ok) is bool:
    if not ok: target = compute(x)
  else:
    for lane in 0..<ok.data.len:
      if not ok.data[lane]:
        putLane(target, lane, compute(laneValue(x, lane)))

template fallBack*(ok, target, compute, x, y: untyped) {.untyped.} =
  ## The same with two arguments
  when typeof(ok) is bool:
    if not ok: target = compute(x, y)
  else:
    for lane in 0..<ok.data.len:
      if not ok.data[lane]:
        putLane(target, lane,
                compute(laneValue(x, lane), laneValue(y, lane)))

template fallBack*(ok, target, compute, x, y, z: untyped) {.untyped.} =
  ## The same with three arguments
  when typeof(ok) is bool:
    if not ok: target = compute(x, y, z)
  else:
    for lane in 0..<ok.data.len:
      if not ok.data[lane]:
        putLane(target, lane, compute(laneValue(x, lane), laneValue(y, lane),
                                      laneValue(z, lane)))

# Real functions that elementary.nim leaves out

func clamp*[R](x, lo, hi: R): R {.untyped, acceleratorInline.} =
  ## x, or the nearer of lo and hi when it is outside [lo, hi]
  min(max(x, lo), hi)

func sign*[R](x: R): R {.untyped, acceleratorInline.} =
  ## 1 with the sign of x, which is +1 for +0
  copySign(realConstant(typeof(x), 1.0), x)

func roundToInteger*[R](x: R): R {.untyped, acceleratorInline.} =
  ## The nearest whole number, with halves away from zero
  trunc(x + copySign(realConstant(typeof(x), 0.5), x))

{.pop.}

func precisionEpsilon*(p: int): float64 {.acceleratorInline.} =
  ## The unit roundoff 2^-t of precision p (H, S or D): the spacing of the
  ## numbers just above one
  case p
  of 16: 9.765625e-4
  of 32: 1.1920928955078125e-7
  else: 2.220446049250313e-16

func epsilonOf*[P: static[int]](
  t: typedesc[Real[P]]
): float64 {.acceleratorInline.} =
  ## precisionEpsilon of the numbers of type t
  precisionEpsilon(P)

func epsilonOf*[P: static[int]](
  t: typedesc[Complex[P]]
): float64 {.acceleratorInline.} =
  precisionEpsilon(P)

func epsilonOf*[P, L: static[int]](t: typedesc[Word[Real[P], L]]): float64 =
  precisionEpsilon(P)

func epsilonOf*[P, L: static[int]](t: typedesc[PackedComplex[P, L]]): float64 =
  precisionEpsilon(P)

template realPart*(x: untyped): untyped {.untyped.} =
  ## realComponent(x). A template of an untyped argument, so that inside the
  ## templates of tensors, which call a private realPart of their own, the
  ## two never compete.
  realComponent(x)

# Counts of real floating-point operations, for the flop counts of the site
# algorithms: a real add or multiply counts 1, a complex add 2, a complex
# multiply 6 and a complex multiply-add 8.

func addFlops*(complex: bool): int =
  ## The operations of one add of numbers that are complex or real
  if complex: 2 else: 1

func multiplyFlops*(complex: bool): int =
  ## The operations of one multiply
  if complex: 6 else: 1

func multiplyAddFlops*(complex: bool): int =
  ## The operations of one multiply and add
  if complex: 8 else: 2

func realTimesFlops*(complex: bool): int =
  ## The operations of a real number times one of these
  if complex: 2 else: 1

func modulusSquaredFlops*(complex: bool): int =
  ## The operations of |x|², added to a sum
  if complex: 4 else: 2

func matrixProductFlops*(n: int; complex: bool): int =
  ## The operations of an n by n matrix product
  n*n*(n*multiplyFlops(complex) + (n - 1)*addFlops(complex))
