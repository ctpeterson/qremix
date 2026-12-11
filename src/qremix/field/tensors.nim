#[
file: src/qremix/field/tensors.nim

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

## Precision and tensor values for lattice sites. The leading tensor index is
## always the contraction axis. SIMD lanes represent independent sites.
##
## Nested tensors whose innermost elements are SIMD words come from Grid
## (https://github.com/paboyle/Grid), as do the lane permutations and the
## treatment of a scalar as a multiple of the identity. See ATTRIBUTION.md.

import qremix/backend/devicemath
import qremix/field/tensors/half
import qremix/field/tensors/precision
import qremix/field/private/packedcontract

export half, precision

type TensorNames = object

template storageType*(
  p: static[int];
  halfStorage: typedesc[Half] = Half
): typedesc {.plugin: "../compiler/typefn".}

template checkedExtent(n: static[int]): int {.plugin: "../compiler/typefn".}

template packedType*[T](
  t: typedesc[T];
  lanes: static[int];
  owner: typedesc[TensorNames] = TensorNames
): typedesc {.plugin: "../compiler/typefn".}

template scalarType*[T](
  t: typedesc[T];
  owner: typedesc[TensorNames] = TensorNames
): typedesc {.plugin: "../compiler/typefn".}

template wideType*[T](
  t: typedesc[T];
  owner: typedesc[TensorNames] = TensorNames
): typedesc {.plugin: "../compiler/typefn".}

template laneType*[T](
  t: typedesc[T];
  owner: typedesc[TensorNames] = TensorNames
): typedesc {.plugin: "../compiler/typefn".}

type
  Real*[P: static[int]] = object
    value*: storageType(P)
  Complex*[P: static[int]] = object
    re*, im*: storageType(P)

type
  Vector*[T; N: static[int] = nc] = object
    data*: array[checkedExtent(N), T]
  Matrix*[T; N: static[int] = nc] = object
    data*: array[checkedExtent(N), array[checkedExtent(N), T]]

type
  Word*[T; L: static[int]] = object
    data*: array[checkedExtent(L), T]
  PackedComplex*[P, L: static[int]] = object
    re*, im*: Word[storageType(P), L]

# The original float64 procedures also serve existing callers that take
# a constructor as a procedure value.
func real*[P: static[int]](x: float64): Real[P] {.untyped.} =
  when P == H: Real[P](value: toHalf(x))
  else: Real[P](value: storageType(P)(x))

template Real*[P: static[int]](x: SomeNumber = 0): untyped {.untyped.} =
  ## Construct a real scalar at precision P from a number or site coordinate.
  real[P](float64(x))

func Real*[P: static[int]](x: Real[P]): Real[P] = x

func complex*[P: static[int]](
  re: float64;
  im: float64 = 0.0
): Complex[P] {.untyped.} =
  Complex[P](re: Real[P](re).value, im: Real[P](im).value)

template Complex*[P: static[int]](
  re: SomeNumber = 0;
  im: SomeNumber = 0
): untyped {.untyped.} =
  ## Construct a complex scalar at precision P. The imaginary part defaults
  ## to zero. Each component is rounded to the requested precision.
  complex[P](float64(re), float64(im))

func Complex*[P: static[int]](x: Complex[P]): Complex[P] = x

func toDouble*[P: static[int]](x: Real[P]): float64 {.untyped.} =
  when P == H: float64(toSingle(x.value))
  else: float64(x.value)

func `+`*[P: static[int]](a, b: Real[P]): Real[P] {.untyped.} =
  Real[P](value: a.value + b.value)

func `-`*[P: static[int]](a, b: Real[P]): Real[P] {.untyped.} =
  Real[P](value: a.value - b.value)

func `*`*[P: static[int]](a, b: Real[P]): Real[P] {.untyped.} =
  Real[P](value: a.value*b.value)

func `/`*[P: static[int]](a, b: Real[P]): Real[P] {.untyped.} =
  Real[P](value: a.value/b.value)

func `-`*[P: static[int]](a: Real[P]): Real[P] {.untyped.} =
  Real[P](value: -a.value)

func `==`*[P: static[int]](a, b: Real[P]): bool {.untyped.} = a.value == b.value

func `+`*[P: static[int]](a, b: Complex[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.re + b.re, im: a.im + b.im)

func `-`*[P: static[int]](a, b: Complex[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.re - b.re, im: a.im - b.im)

func `-`*[P: static[int]](a: Complex[P]): Complex[P] {.untyped.} =
  Complex[P](re: -a.re, im: -a.im)

func `*`*[P: static[int]](a, b: Complex[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.re*b.re - a.im*b.im, im: a.re*b.im + a.im*b.re)

func `*`*[P: static[int]](a: Real[P]; b: Complex[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.value*b.re, im: a.value*b.im)

func `*`*[P: static[int]](a: Complex[P]; b: Real[P]): Complex[P] {.untyped.} =
  b*a

# A native real coefficient is rounded once to the site's declared precision.
func `*`*[P: static[int]](a: float64; b: Real[P]): Real[P] {.untyped.} =
  Real[P](a)*b

func `*`*[P: static[int]](a: Real[P]; b: float64): Real[P] {.untyped.} =
  a*Real[P](b)

func `*`*[P: static[int]](a: float64; b: Complex[P]): Complex[P] {.untyped.} =
  Real[P](a)*b

func `*`*[P: static[int]](a: Complex[P]; b: float64): Complex[P] {.untyped.} =
  a*Real[P](b)

func `+`*[P: static[int]](a: Complex[P]; b: Real[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.re + b.value, im: a.im)

func `+`*[P: static[int]](a: Real[P]; b: Complex[P]): Complex[P] {.untyped.} =
  b + a

func `-`*[P: static[int]](a: Complex[P]; b: Real[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.re - b.value, im: a.im)

func `-`*[P: static[int]](a: Real[P]; b: Complex[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.value - b.re, im: -b.im)

func `/`*[P: static[int]](a: Complex[P]; b: Real[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.re/b.value, im: a.im/b.value)

func `==`*[P: static[int]](a, b: Complex[P]): bool {.untyped.} =
  a.re == b.re and a.im == b.im

func conj*[P: static[int]](a: Complex[P]): Complex[P] {.untyped.} =
  Complex[P](re: a.re, im: -a.im)

func norm2*[P: static[int]](a: Complex[P]): Real[P] {.untyped.} =
  Real[P](value: a.re*a.re + a.im*a.im)

template `[]`*[T; N: static[int]](
  a: Vector[T, N];
  i: int
): untyped {.untyped.} =
  a.data[i]

func `[]=`*[T; N: static[int]](a: var Vector[T, N]; i: int; x: T) {.untyped.} =
  a.data[i] = x

template `[]`*[T; N: static[int]](
  a: Matrix[T, N];
  i: int,
  j: int
): untyped {.untyped.} =
  a.data[i][j]

func `[]=`*[T; N: static[int]](
  a: var Matrix[T, N];
  i: int,
  j: int;
  x: T
) {.untyped.} =
  a.data[i][j] = x

func `+`*[T; N: static[int]](a, b: Vector[T, N]): Vector[T, N] {.untyped.} =
  result = default(Vector[T, N])
  for i in 0..<N: result.data[i] = a.data[i] + b.data[i]

func `-`*[T; N: static[int]](a, b: Vector[T, N]): Vector[T, N] {.untyped.} =
  result = default(Vector[T, N])
  for i in 0..<N: result.data[i] = a.data[i] - b.data[i]

func `-`*[T; N: static[int]](v: Vector[T, N]): Vector[T, N] {.untyped.} =
  result = default(Vector[T, N])
  for i in 0..<N: result.data[i] = -v.data[i]

func `*`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  a: A;
  v: Vector[T, N]
): Vector[T, N] {.untyped.} =
  result = default(Vector[T, N])
  for i in 0..<N:
    when T is SomeFloat and A is SomeNumber: result.data[i] = T(a)*v.data[i]
    else: result.data[i] = a*v.data[i]

func `*`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  v: Vector[T, N];
  a: A
): Vector[T, N] {.untyped.} =
  result = default(Vector[T, N])
  for i in 0..<N:
    when T is SomeFloat and A is SomeNumber: result.data[i] = v.data[i]*T(a)
    else: result.data[i] = v.data[i]*a

func `+`*[T; N: static[int]](a, b: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = a.data[i][j] + b.data[i][j]

func `-`*[T; N: static[int]](a, b: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = a.data[i][j] - b.data[i][j]

func `-`*[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = -a.data[i][j]

func `+`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  a: Matrix[T, N];
  b: A
): Matrix[T, N] {.untyped.} =
  ## A scalar represents a multiple of the identity at this matrix level.
  result = a
  for i in 0..<N: result.data[i][i] = a.data[i][i] + b

func `+`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  b: A;
  a: Matrix[T, N]
): Matrix[T, N] {.untyped.} =
  result = a
  for i in 0..<N: result.data[i][i] = b + a.data[i][i]

func `*`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  a: Matrix[T, N];
  b: A
): Matrix[T, N] {.untyped.} =
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N:
      when T is SomeFloat and A is SomeNumber:
        result.data[i][j] = a.data[i][j]*T(b)
      else: result.data[i][j] = a.data[i][j]*b

func `*`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  b: A;
  a: Matrix[T, N]
): Matrix[T, N] {.untyped.} =
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N:
      when T is SomeFloat and A is SomeNumber:
        result.data[i][j] = T(b)*a.data[i][j]
      else: result.data[i][j] = b*a.data[i][j]

func `*`*[T; N: static[int]](a, b: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N:
      var sum = a.data[i][0]*b.data[0][j]
      for k in 1..<N: sum = sum + a.data[i][k]*b.data[k][j]
      result.data[i][j] = sum

func `*`*[P, L, N: static[int]](
  a: Matrix[PackedComplex[P, L], N],
  b: Matrix[PackedComplex[P, L], N]
): Matrix[PackedComplex[P, L], N] {.
  untyped,
  semantics: "remix.packedMatrixProduct"
.} =
  result = default(Matrix[PackedComplex[P, L], N])
  contractPacked[Matrix[PackedComplex[P, L], N], L, N](result, addr a, addr b)

func `*`*[T, U; N: static[int]](
  a: Matrix[T, N];
  v: Vector[U, N]
): Vector[U, N] {.untyped.} =
  result = default(Vector[U, N])
  for i in 0..<N:
    var sum = a.data[i][0]*v.data[0]
    for k in 1..<N: sum = sum + a.data[i][k]*v.data[k]
    result.data[i] = sum

type TensorAxis[I: static[int]] = object

func applyAlong[T, U; N, K, axis: static[int]](
  a: Matrix[T, N];
  v: Vector[U, K];
  index: typedesc[TensorAxis[axis]]
): Vector[U, K] {.untyped.} =
  ## Vector axes count outwards to inwards. Their extents may coincide.
  when axis < 0: {.error: "negative contraction axis".}
  elif axis == 0:
    when N != K: {.error: "matrix extent differs from selected vector extent".}
    else: result = a*v
  else:
    result = default(Vector[U, K])
    for i in 0..<K:
      result.data[i] = applyAlong(a, v.data[i], TensorAxis[axis-1])

template applyAt*(a, v: typed; axis: static[int]): untyped {.untyped.} =
  applyAlong(a, v, TensorAxis[axis])

func tensorProduct*[T; N, K: static[int]](
  a: Matrix[T, N];
  b: Matrix[T, K]
): Matrix[Matrix[T, K], N] {.untyped.} =
  ## Independent spaces, in left-outer, right-inner order.
  result = default(Matrix[Matrix[T, K], N])
  for i in 0..<N:
    for j in 0..<N:
      for k in 0..<K:
        for m in 0..<K: result.data[i][j].data[k][m] = a.data[i][j]*b.data[k][m]

func trace*[T; N: static[int]](a: Matrix[T, N]): T {.untyped.} =
  result = a.data[0][0]
  for i in 1..<N: result = result + a.data[i][i]

func conj*[T: SomeNumber](a: T): T = a

func conj*[P: static[int]](a: Real[P]): Real[P] = a

func adj*[T: SomeNumber|Real|Complex|Word|PackedComplex](a: T): T {.untyped.} =
  conj(a)

func adj*[T; N: static[int]](a: Matrix[T, N]): Matrix[T, N] {.untyped.} =
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = adj(a.data[j][i])

func dot*[T: SomeNumber|Real|Complex|Word|PackedComplex](
  a: T,
  b: T
): T {.untyped.} =
  conj(a)*b

func dot*[T; N: static[int]](
  a: Vector[T, N],
  b: Vector[T, N]
): scalarType(T) {.untyped.} =
  result = dot(a.data[0], b.data[0])
  for i in 1..<N: result = result + dot(a.data[i], b.data[i])

func dot*[T; N: static[int]](
  a: Matrix[T, N],
  b: Matrix[T, N]
): scalarType(T) {.untyped.} =
  result = default(scalarType(T))
  for i in 0..<N:
    for j in 0..<N: result = result + dot(a.data[i][j], b.data[i][j])

func `[]`*[T; L: static[int]](a: Word[T, L]; i: int): T {.untyped.} = a.data[i]

func `[]=`*[T; L: static[int]](a: var Word[T, L]; i: int; x: T) {.untyped.} =
  a.data[i] = x

func splat*[T; L: static[int]](
  shape: typedesc[Word[T, L]];
  x: T
): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L: result.data[lane] = x

func `+`*[T; L: static[int]](a, b: Word[T, L]): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L: result.data[lane] = a.data[lane] + b.data[lane]

func `-`*[T; L: static[int]](a, b: Word[T, L]): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L: result.data[lane] = a.data[lane] - b.data[lane]

func `*`*[T; L: static[int]](a, b: Word[T, L]): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L: result.data[lane] = a.data[lane]*b.data[lane]

func `/`*[T; L: static[int]](a, b: Word[T, L]): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L: result.data[lane] = a.data[lane]/b.data[lane]

func `-`*[T; L: static[int]](a: Word[T, L]): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L: result.data[lane] = -a.data[lane]

func `+`*[T; L: static[int]](a: Word[T, L]; b: T): Word[T, L] {.untyped.} =
  a + splat(Word[T, L], b)

func `-`*[T; L: static[int]](a: Word[T, L]; b: T): Word[T, L] {.untyped.} =
  a - splat(Word[T, L], b)

func `*`*[T; A: SomeNumber|Real|Complex; L: static[int]](
  a: Word[T, L];
  b: A
): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L:
    when T is SomeFloat and A is SomeNumber:
      result.data[lane] = a.data[lane]*T(b)
    else: result.data[lane] = a.data[lane]*b

func `+`*[T; L: static[int]](a: T; b: Word[T, L]): Word[T, L] {.untyped.} =
  splat(Word[T, L], a) + b

func `-`*[T; L: static[int]](a: T; b: Word[T, L]): Word[T, L] {.untyped.} =
  splat(Word[T, L], a) - b

func `*`*[T; A: SomeNumber|Real|Complex; L: static[int]](
  a: A;
  b: Word[T, L]
): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L:
    when T is SomeFloat and A is SomeNumber:
      result.data[lane] = T(a)*b.data[lane]
    else: result.data[lane] = a*b.data[lane]

func horizontalSum*[T; L: static[int]](a: Word[T, L]): T {.untyped.} =
  result = a.data[0]
  for i in 1..<L: result = result + a.data[i]

func rotate*[T; L: static[int]](
  a: Word[T, L];
  displacement: int
): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  let d = (displacement mod L + L) mod L

  for i in 0..<L: result.data[i] = a.data[(i+d) mod L]

func loadWord*[T; L: static[int]](
  shape: typedesc[Word[T, L]];
  src: openArray[T];
  first: int
): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for i in 0..<L: result.data[i] = src[first+i]

proc storeWord*[T; L: static[int]](
  dst: var openArray[T];
  first: int;
  a: Word[T, L]
) {.untyped.} =
  for i in 0..<L: dst[first+i] = a.data[i]

func permuteWord[T; L, level: static[int]](
  a: Word[T, L];
  index: typedesc[TensorAxis[level]]
): Word[T, L] {.untyped.} =
  ## As in Grid, exchange logical lanes i and i xor (L shr (level+1)).
  when (L and (L - 1)) != 0 or level < 0 or (L shr (level + 1)) == 0:
    {.error: "invalid permutation level for this lane count".}
  result = default(Word[T, L])
  for i in 0..<L: result.data[i] = a.data[i xor (L shr (level+1))]

template permute*[T; L: static[int]](
  a: Word[T, L];
  level: static[int]
): untyped {.untyped.} =
  permuteWord(a, TensorAxis[level])

func conj*[T; L: static[int]](a: Word[T, L]): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for i in 0..<L: result.data[i] = conj(a.data[i])

func nativeFma32(
  a: float32,
  b: float32,
  c: float32
): float32 {.importc: "fmaf", header: "<math.h>".}

func nativeFma64(
  a: float64,
  b: float64,
  c: float64
): float64 {.importc: "fma", header: "<math.h>".}

func fma*(a, b, c: float32): float32 = nativeFma32(a, b, c)

func fma*(a, b, c: float64): float64 = nativeFma64(a, b, c)

func fma*(a, b, c: Half): Half =
  toHalf(nativeFma64(
    float64(toSingle(a)),
    float64(toSingle(b)),
    float64(toSingle(c))
  ))

func fma*[P: static[int]](a, b, c: Real[P]): Real[P] {.untyped.} =
  Real[P](value: fma(a.value, b.value, c.value))

func fma*[T; L: static[int]](a, b, c: Word[T, L]): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for i in 0..<L: result.data[i] = fma(a.data[i], b.data[i], c.data[i])

func `+`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](re: a.re + b.re, im: a.im + b.im)

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](re: a.re - b.re, im: a.im - b.im)

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](re: -a.re, im: -a.im)

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](re: a.re*b.re - a.im*b.im, im: a.re*b.im + a.im*b.re)

func conj*[P, L: static[int]](
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](re: a.re, im: -a.im)

func permuteComplex[P, L, level: static[int]](
  a: PackedComplex[P, L];
  index: typedesc[TensorAxis[level]]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](
    re: permuteWord(a.re, index),
    im: permuteWord(a.im, index)
  )

template permute*[P, L: static[int]](
  a: PackedComplex[P, L];
  level: static[int]
): untyped {.untyped.} =
  permuteComplex(a, TensorAxis[level])

func rotate*[P, L: static[int]](
  a: PackedComplex[P, L];
  displacement: int
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](
    re: rotate(a.re, displacement),
    im: rotate(a.im, displacement)
  )

func horizontalSum*[P, L: static[int]](
  a: PackedComplex[P, L]
): Complex[P] {.untyped.} =
  Complex[P](re: horizontalSum(a.re), im: horizontalSum(a.im))

func laneValue*[T; L: static[int]](a: Word[T, L]; lane: int): T {.untyped.} =
  a.data[lane]

func putLane*[T; L: static[int]](
  a: var Word[T, L];
  lane: int;
  v: T
) {.untyped.} =
  a.data[lane] = v

func laneValue*[P, L: static[int]](
  a: PackedComplex[P, L];
  lane: int
): Complex[P] {.untyped.} =
  Complex[P](re: a.re.data[lane], im: a.im.data[lane])

func putLane*[P, L: static[int]](
  a: var PackedComplex[P, L];
  lane: int;
  v: Complex[P]
) {.untyped.} =
  a.re.data[lane] = v.re
  a.im.data[lane] = v.im

func laneValue*[T; N: static[int]](
  a: Vector[T, N];
  lane: int
): Vector[laneType(T), N] {.untyped.} =
  result = default(Vector[laneType(T), N])
  for i in 0..<N: result.data[i] = laneValue(a.data[i], lane)

func laneValue*[T; N: static[int]](
  a: Matrix[T, N];
  lane: int
): Matrix[laneType(T), N] {.untyped.} =
  result = default(Matrix[laneType(T), N])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = laneValue(a.data[i][j], lane)

func putLane*[T, U; N: static[int]](
  a: var Vector[T, N];
  lane: int;
  v: Vector[U, N]
) {.untyped.} =
  for i in 0..<N: putLane(a.data[i], lane, v.data[i])

func putLane*[T, U; N: static[int]](
  a: var Matrix[T, N];
  lane: int;
  v: Matrix[U, N]
) {.untyped.} =
  for i in 0..<N:
    for j in 0..<N: putLane(a.data[i][j], lane, v.data[i][j])

func broadcastValue[T; L: static[int]](value: T): packedType(T, L) {.untyped.} =
  result = default(packedType(T, L))
  for i in 0..<L: putLane(result, i, value)

template broadcast*[T](value: T; lanes: static[int]): untyped {.untyped.} =
  broadcastValue[T, lanes](value)

func widen*[T: SomeNumber](x: T): wideType(T) {.untyped.} = wideType(T)(x)

func widen*[P: static[int]](x: Real[P]): Real[D] {.untyped.} =
  Real[D](toDouble(x))

func widen*[P: static[int]](x: Complex[P]): Complex[D] {.untyped.} =
  when P == H: Complex[D](float64(toSingle(x.re)), float64(toSingle(x.im)))
  else: Complex[D](float64(x.re), float64(x.im))

func widen*[T; N: static[int]](
  x: Vector[T, N]
): Vector[wideType(T), N] {.untyped.} =
  result = default(Vector[wideType(T), N])
  for i in 0..<N: result.data[i] = widen(x.data[i])

func widen*[T; N: static[int]](
  x: Matrix[T, N]
): Matrix[wideType(T), N] {.untyped.} =
  result = default(Matrix[wideType(T), N])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = widen(x.data[i][j])

func widen*[T; L: static[int]](
  x: Word[T, L]
): Word[wideType(T), L] {.untyped.} =
  result = default(Word[wideType(T), L])
  for i in 0..<L: result.data[i] = widen(x.data[i])

func widen*[P, L: static[int]](
  x: PackedComplex[P, L]
): PackedComplex[D, L] {.untyped.} =
  result = default(PackedComplex[D, L])
  for i in 0..<L: putLane(result, i, widen(laneValue(x, i)))

# Keep complex lanes in separate real and imaginary words for mixed arithmetic.
func `*`*[P, L: static[int]](
  alpha: Real[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  let scale = splat(Word[storageType(P), L], alpha.value)

  PackedComplex[P, L](re: scale*a.re, im: scale*a.im)

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: Real[P]
): PackedComplex[P, L] {.untyped.} =
  alpha*a

func `*`*[P, L: static[int]](
  alpha: float64;
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  Real[P](alpha)*a

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: float64
): PackedComplex[P, L] {.untyped.} =
  alpha*a

func `*`*[P, L: static[int]](
  alpha: Complex[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  broadcast(alpha, L)*a

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: Complex[P]
): PackedComplex[P, L] {.untyped.} =
  a*broadcast(alpha, L)

func `*`*[P, L: static[int]](
  alpha: Word[Real[P], L];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L:
    result.re.data[i] = alpha.data[i].value*a.re.data[i]
    result.im.data[i] = alpha.data[i].value*a.im.data[i]

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: Word[Real[P], L]
): PackedComplex[P, L] {.untyped.} =
  alpha*a

func `+`*[P, L: static[int]](
  z: Complex[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  broadcast(z, L) + a

func `+`*[P, L: static[int]](
  a: PackedComplex[P, L];
  z: Complex[P]
): PackedComplex[P, L] {.untyped.} =
  a + broadcast(z, L)

func `-`*[P, L: static[int]](
  z: Complex[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  broadcast(z, L) - a

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L];
  z: Complex[P]
): PackedComplex[P, L] {.untyped.} =
  a - broadcast(z, L)

func `+`*[P, L: static[int]](
  r: Real[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](re: a.re + r.value, im: a.im)

func `+`*[P, L: static[int]](
  a: PackedComplex[P, L];
  r: Real[P]
): PackedComplex[P, L] {.untyped.} =
  r + a

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L];
  r: Real[P]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](re: a.re - r.value, im: a.im)

func `-`*[P, L: static[int]](
  r: Real[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped.} =
  PackedComplex[P, L](re: r.value - a.re, im: -a.im)

func row*[T; N: static[int]](
  a: Matrix[T, N];
  i: int
): Vector[T, N] {.untyped.} =
  ## Return an owned row, including when the matrix came from a lane view.
  Vector[T, N](data: a.data[i])

func column*[T; N: static[int]](
  a: Matrix[T, N];
  j: int
): Vector[T, N] {.untyped.} =
  result = default(Vector[T, N])
  for i in 0..<N: result.data[i] = a.data[i][j]

func setRow*[T; N: static[int]](
  a: var Matrix[T, N];
  v: Vector[T, N];
  i: int
) {.untyped.} =
  a.data[i] = v.data

func setColumn*[T; N: static[int]](
  a: var Matrix[T, N];
  v: Vector[T, N];
  j: int
) {.untyped.} =
  for i in 0..<N: a.data[i][j] = v.data[i]

func outerProduct*[T; N: static[int]](
  x: Vector[T, N],
  y: Vector[T, N]
): Matrix[T, N] {.untyped.} =
  ## Return x y†, with conjugation on the right operand.
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = x.data[i]*adj(y.data[j])

func convertPrecision*[T: SomeFloat; U: SomeFloat](
  target: typedesc[T];
  x: U
): T {.untyped.} = T(x)

func convertPrecision*[T: SomeFloat](target: typedesc[T]; x: Half): T =
  T(toSingle(x))

func convertPrecision*[T: SomeFloat](
  target: typedesc[Half];
  x: T
): Half {.untyped.} =
  toHalf(x)

func convertPrecision*(target: typedesc[Half]; x: Half): Half = x

func convertPrecision*[P, Q: static[int]](
  target: typedesc[Real[P]];
  x: Real[Q]
): Real[P] {.untyped.} =
  Real[P](value: convertPrecision(storageType(P), x.value))

func convertPrecision*[P, Q: static[int]](
  target: typedesc[Complex[P]];
  x: Complex[Q]
): Complex[P] {.untyped.} =
  Complex[P](re: convertPrecision(storageType(P), x.re),
             im: convertPrecision(storageType(P), x.im))

func convertPrecision*[T, U; N: static[int]](
  target: typedesc[Word[T, N]];
  x: Word[U, N]
): Word[T, N] {.untyped.} =
  result = default(Word[T, N])
  for i in 0..<N: result.data[i] = convertPrecision(T, x.data[i])

func convertPrecision*[T, U; N: static[int]](
  target: typedesc[Vector[T, N]];
  x: Vector[U, N]
): Vector[T, N] {.untyped.} =
  result = default(Vector[T, N])
  for i in 0..<N: result.data[i] = convertPrecision(T, x.data[i])

func convertPrecision*[T, U; N: static[int]](
  target: typedesc[Matrix[T, N]];
  x: Matrix[U, N]
): Matrix[T, N] {.untyped.} =
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N:
      result.data[i][j] = convertPrecision(T, x.data[i][j])

func convertPrecision*[P, Q, L: static[int]](
  target: typedesc[PackedComplex[P, L]];
  x: PackedComplex[Q, L]
): PackedComplex[P, L] {.untyped.} =
  type W = Word[storageType(P), L]
  PackedComplex[P, L](re: convertPrecision(W, x.re),
                      im: convertPrecision(W, x.im))

include tensors/elementary
