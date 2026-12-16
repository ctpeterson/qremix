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
import qremix/field/private/lanes

export half
export precision except nc

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  TensorNames = object
  TensorAxis[I: static[int]] = object

# Type functions, which a compiler plugin evaluates. storageType(P) is the
# number type of precision P, and checkedExtent a positive extent; the types
# below use them, so this group comes first. packedType gives a site's type with
# SIMD lanes, scalarType the scalar that a tensor is made of, wideType the same
# tensor at double precision or with 64-bit integers, laneType the type of one
# lane, and generalType the same tensor with every matrix General.

template storageType*(
  p: static[int];
  halfStorage: typedesc[Half] = Half
): typedesc {.plugin: "../compiler/typefn".}

template checkedExtent(n: static[int]): int {.plugin: "../compiler/typefn".}

# A folded integer constant carries an integer suffix in Nimony. Use the
# literal extent for the type so that it matches a handwritten dimension.
template tensorExtent[K: static[int]](
  axis: typedesc[TensorAxis[K]]
): int {.untyped.} = checkedExtent(K)

template tensorExtent*(n: static[int]): int {.untyped.} =
  tensorExtent(TensorAxis[n])

template nc*: int = tensorExtent(precision.nc)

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

template generalType*[T](
  t: typedesc[T];
  owner: typedesc[TensorNames] = TensorNames
): typedesc {.plugin: "../compiler/typefn".}

type
  Real*[P: static[int]] = object
    ## A real number at precision P, which is H, S or D
    value*: storageType(P)
  Complex*[P: static[int]] = object
    ## A complex number at precision P
    re*, im*: storageType(P)

type
  Vector*[T; N: static[int]] = object
    ## N components, one per color for N = nc
    data*: array[checkedExtent(N), T]
  General* = object
    ## The tag of a matrix that need not be in any group or algebra
  TaggedMatrix*[T; N: static[int]; G] = object
    ## N by N components, row by row. G names the set that the matrix is in,
    ## such as a group of field/groups.nim, or General.
    data*: array[checkedExtent(N), array[checkedExtent(N), T]]

type
  Matrix*[T; N: static[int]] = TaggedMatrix[T, N, General]

  Word*[T; L: static[int]] = object
    ## One number for each of L SIMD lanes, which are independent sites
    data*: array[checkedExtent(L), T]
  PackedComplex*[P, L: static[int]] = object
    ## L complex numbers, with real and imaginary parts in separate words
    re*, im*: Word[storageType(P), L]

# Clearing a result that is about to be assigned keeps it in memory. With noinit
# the compiler does not notice one that is read first: a result to which a
# function adds has to start from something.
{.push noinit.}

# The original float64 procedures also serve existing callers that take
# a constructor as a procedure value.
func real*[P: static[int]](x: float64): Real[P] {.untyped, acceleratorInline.} =
  ## x rounded to precision P
  when P == H: Real[P](value: toHalf(x))
  else: Real[P](value: storageType(P)(x))

template makeReal*[P: static[int]](x: SomeNumber = 0): untyped {.untyped.} =
  ## Construct a real scalar at precision P from a number or site coordinate.
  real[P](float64(x))

func makeReal*[P: static[int]](x: Real[P]): Real[P] {.acceleratorInline.} = x

func complex*[P: static[int]](
  re: float64;
  im: float64 = 0.0
): Complex[P] {.untyped, acceleratorInline.} =
  ## re + i im, with each part rounded to precision P
  Complex[P](re: makeReal[P](re).value, im: makeReal[P](im).value)

template makeComplex*[P: static[int]](
  re: SomeNumber = 0;
  im: SomeNumber = 0
): untyped {.untyped.} =
  ## Construct a complex scalar at precision P. The imaginary part defaults
  ## to zero. Each component is rounded to the requested precision.
  complex[P](float64(re), float64(im))

func makeComplex*[P: static[int]](
  x: Complex[P]
): Complex[P] {.acceleratorInline.} = x

func toDouble*[P: static[int]](
  x: Real[P]
): float64 {.untyped, acceleratorInline.} =
  ## The same number as a float64, which holds every precision exactly
  when P == H: float64(toSingle(x.value))
  else: float64(x.value)

func `+`*[P: static[int]](
  a, b: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: a.value + b.value)

func `-`*[P: static[int]](
  a, b: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: a.value - b.value)

func `*`*[P: static[int]](
  a, b: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: a.value*b.value)

func `/`*[P: static[int]](
  a, b: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: a.value/b.value)

func `-`*[P: static[int]](a: Real[P]): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: -a.value)

func `==`*[P: static[int]](
  a, b: Real[P]
): bool {.untyped, acceleratorInline.} = a.value == b.value

func `+`*[P: static[int]](
  a, b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.re + b.re, im: a.im + b.im)

func `-`*[P: static[int]](
  a, b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.re - b.re, im: a.im - b.im)

func `-`*[P: static[int]](
  a: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: -a.re, im: -a.im)

func `*`*[P: static[int]](
  a, b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.re*b.re - a.im*b.im, im: a.re*b.im + a.im*b.re)

func `*`*[P: static[int]](
  a: Real[P];
  b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.value*b.re, im: a.value*b.im)

func `*`*[P: static[int]](
  a: Complex[P];
  b: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  b*a

# A native real coefficient is rounded once to the site's declared precision.
func `*`*[P: static[int]](
  a: float64;
  b: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](a)*b

func `*`*[P: static[int]](
  a: Real[P];
  b: float64
): Real[P] {.untyped, acceleratorInline.} =
  a*makeReal[P](b)

func `+`*[P: static[int]](
  a: Real[P];
  b: float64
): Real[P] {.untyped, acceleratorInline.} =
  a + makeReal[P](b)

func `+`*[P: static[int]](
  a: float64;
  b: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](a) + b

func `-`*[P: static[int]](
  a: Real[P];
  b: float64
): Real[P] {.untyped, acceleratorInline.} =
  a - makeReal[P](b)

func `-`*[P: static[int]](
  a: float64;
  b: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](a) - b

func `/`*[P: static[int]](
  a: Real[P];
  b: float64
): Real[P] {.untyped, acceleratorInline.} =
  a/makeReal[P](b)

func `/`*[P: static[int]](
  a: float64;
  b: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  makeReal[P](a)/b

func `*`*[P: static[int]](
  a: float64;
  b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  makeReal[P](a)*b

func `*`*[P: static[int]](
  a: Complex[P];
  b: float64
): Complex[P] {.untyped, acceleratorInline.} =
  a*makeReal[P](b)

func `+`*[P: static[int]](
  a: Complex[P];
  b: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.re + b.value, im: a.im)

func `+`*[P: static[int]](
  a: Real[P];
  b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  b + a

func `-`*[P: static[int]](
  a: Complex[P];
  b: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.re - b.value, im: a.im)

func `-`*[P: static[int]](
  a: Real[P];
  b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.value - b.re, im: -b.im)

func `/`*[P: static[int]](
  a: Complex[P];
  b: Real[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.re/b.value, im: a.im/b.value)

func `+`*[P: static[int]](
  a: Complex[P];
  b: float64
): Complex[P] {.untyped, acceleratorInline.} =
  a + makeReal[P](b)

func `+`*[P: static[int]](
  a: float64;
  b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  makeReal[P](a) + b

func `-`*[P: static[int]](
  a: Complex[P];
  b: float64
): Complex[P] {.untyped, acceleratorInline.} =
  a - makeReal[P](b)

func `-`*[P: static[int]](
  a: float64;
  b: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  makeReal[P](a) - b

func `/`*[P: static[int]](
  a: Complex[P];
  b: float64
): Complex[P] {.untyped, acceleratorInline.} =
  a/makeReal[P](b)

func `==`*[P: static[int]](
  a, b: Complex[P]
): bool {.untyped, acceleratorInline.} =
  a.re == b.re and a.im == b.im

func conj*[P: static[int]](
  a: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.re, im: -a.im)

func norm2*[P: static[int]](
  a: Complex[P]
): Real[P] {.untyped, acceleratorInline.} =
  ## The squared modulus, re² + im²
  Real[P](value: a.re*a.re + a.im*a.im)

template `[]`*[T; N: static[int]](
  a: Vector[T, N];
  i: int
): untyped {.untyped.} =
  a.data[i]

func `[]=`*[T; N: static[int]](
  a: var Vector[T, N];
  i: int;
  x: T
) {.untyped, acceleratorInline.} =
  a.data[i] = x

template `[]`*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  i: int,
  j: int
): untyped {.untyped.} =
  a.data[i][j]

func `[]=`*[T; N: static[int]; G](
  a: var TaggedMatrix[T, N, G];
  i: int,
  j: int;
  x: T
) {.untyped, acceleratorInline.} =
  a.data[i][j] = x

func `+`*[T; N: static[int]](
  a, b: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = a.data[i] + b.data[i]

func `-`*[T; N: static[int]](
  a, b: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = a.data[i] - b.data[i]

func `-`*[T; N: static[int]](
  v: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = -v.data[i]

func `*`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  a: A;
  v: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    when T is SomeFloat and A is SomeNumber: result.data[i] = T(a)*v.data[i]
    else: result.data[i] = a*v.data[i]

func `*`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  v: Vector[T, N];
  a: A
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    when T is SomeFloat and A is SomeNumber: result.data[i] = v.data[i]*T(a)
    else: result.data[i] = v.data[i]*a

func `/`*[T; A: SomeNumber|Real|Complex|Word|PackedComplex; N: static[int]](
  v: Vector[T, N];
  a: A
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    when T is SomeFloat and A is SomeNumber: result.data[i] = v.data[i]/T(a)
    else: result.data[i] = v.data[i]/a

func general*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## m as a matrix in no particular set. The operations of this module take a
  ## matrix of any set and give a General one, since a sum or a product with
  ## another matrix leaves a group or an algebra. field/groups.nim gives those
  ## that stay in one their set.
  Matrix[T, N](data: m.data)

func `+`*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = a.data[i][j] + b.data[i][j]

func `-`*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = a.data[i][j] - b.data[i][j]

func `-`*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = -a.data[i][j]

func `+`*[
  T;
  A: SomeNumber|Real|Complex|Word|PackedComplex;
  N: static[int];
  G
](
  a: TaggedMatrix[T, N, G];
  b: A
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## A scalar represents a multiple of the identity at this matrix level.
  result.data = a.data
  unrolled(i, N): result.data[i][i] = a.data[i][i] + b

func `+`*[
  T;
  A: SomeNumber|Real|Complex|Word|PackedComplex;
  N: static[int];
  G
](
  b: A;
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  result.data = a.data
  unrolled(i, N): result.data[i][i] = b + a.data[i][i]

func `-`*[
  T;
  A: SomeNumber|Real|Complex|Word|PackedComplex;
  N: static[int];
  G
](
  a: TaggedMatrix[T, N, G];
  b: A
): Matrix[T, N] {.untyped, acceleratorInline.} =
  result.data = a.data
  unrolled(i, N): result.data[i][i] = a.data[i][i] - b

func `-`*[
  T;
  A: SomeNumber|Real|Complex|Word|PackedComplex;
  N: static[int];
  G
](
  b: A;
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  result = -a
  unrolled(i, N): result.data[i][i] = b - a.data[i][i]

func `*`*[
  T;
  A: SomeNumber|Real|Complex|Word|PackedComplex;
  N: static[int];
  G
](
  a: TaggedMatrix[T, N, G];
  b: A
): Matrix[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N):
      when T is SomeFloat and A is SomeNumber:
        result.data[i][j] = a.data[i][j]*T(b)
      else: result.data[i][j] = a.data[i][j]*b

func `/`*[
  T;
  A: SomeNumber|Real|Complex|Word|PackedComplex;
  N: static[int];
  G
](
  a: TaggedMatrix[T, N, G];
  b: A
): Matrix[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N):
      when T is SomeFloat and A is SomeNumber:
        result.data[i][j] = a.data[i][j]/T(b)
      else: result.data[i][j] = a.data[i][j]/b

func `*`*[
  T;
  A: SomeNumber|Real|Complex|Word|PackedComplex;
  N: static[int];
  G
](
  b: A;
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N):
      when T is SomeFloat and A is SomeNumber:
        result.data[i][j] = T(b)*a.data[i][j]
      else: result.data[i][j] = b*a.data[i][j]

# Add a*b to a sum. Fused operations do the complex ones in four steps.

func accumulate[S, T, U](
  sum: var S;
  a: T;
  b: U
) {.untyped, acceleratorInline.} = sum = sum + a*b

func accumulate[P: static[int]](
  sum: var Complex[P];
  a: Complex[P],
  b: Complex[P]
) {.untyped, acceleratorInline.} =
  sum.re = sum.re + a.re*b.re - a.im*b.im
  sum.im = sum.im + a.re*b.im + a.im*b.re

func accumulate[P, L: static[int]](
  sum: var PackedComplex[P, L];
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
) {.untyped, acceleratorInline.} =
  addProduct(sum.re, a.re, b.re)
  subtractProduct(sum.re, a.im, b.im)
  addProduct(sum.im, a.re, b.im)
  addProduct(sum.im, a.im, b.re)

func `*`*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N):
      var sum = a.data[i][0]*b.data[0][j]
      unrolled(k, N - 1): accumulate(sum, a.data[i][k + 1], b.data[k + 1][j])
      result.data[i][j] = sum

func remixPackedProduct[P, L, N: static[int]; G, H](
  a: TaggedMatrix[PackedComplex[P, L], N, G];
  b: TaggedMatrix[PackedComplex[P, L], N, H]
): Matrix[PackedComplex[P, L], N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N):
      var sum = a.data[i][0]*b.data[0][j]
      unrolled(k, N - 1): accumulate(sum, a.data[i][k + 1], b.data[k + 1][j])
      result.data[i][j] = sum

# Keep the packed overload visible in the typed loop before outlining.
template `*`*[P, L, N: static[int]; G, H](
  a: TaggedMatrix[PackedComplex[P, L], N, G];
  b: TaggedMatrix[PackedComplex[P, L], N, H]
): Matrix[PackedComplex[P, L], N] {.untyped.} =
  remixPackedProduct(a, b)

func multiplyInto*[P, L, N: static[int]; F, G, H](
  c: var TaggedMatrix[PackedComplex[P, L], N, F];
  a: TaggedMatrix[PackedComplex[P, L], N, G];
  b: TaggedMatrix[PackedComplex[P, L], N, H]
) {.untyped, acceleratorInline.} =
  ## c = a*b, rounded as `*` rounds it, for c that is neither a nor b, and
  ## whose set the caller has checked
  # Each element goes to c as soon as it is summed. A product that is held
  # whole until it is stored can need more registers than there are: the
  # eighteen words of a 3 × 3 complex product against the sixteen vector
  # registers of AVX2, which clang then spills.
  unrolled(i, N):
    unrolled(j, N):
      var sum = a.data[i][0]*b.data[0][j]
      unrolled(k, N - 1): accumulate(sum, a.data[i][k + 1], b.data[k + 1][j])
      c.data[i][j] = sum

func `*`*[T, U; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  v: Vector[U, N]
): Vector[U, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    var sum = a.data[i][0]*v.data[0]
    unrolled(k, N - 1): accumulate(sum, a.data[i][k + 1], v.data[k + 1])
    result.data[i] = sum

func applyAlong[T, U; N, K, axis: static[int]; G](
  a: TaggedMatrix[T, N, G];
  v: Vector[U, K];
  index: typedesc[TensorAxis[axis]]
): Vector[U, K] {.untyped, acceleratorInline.} =
  ## Vector axes count outwards to inwards. Their extents may coincide.
  when axis < 0: {.error: "negative contraction axis".}
  elif axis == 0:
    when N != K: {.error: "matrix extent differs from selected vector extent".}
    else: result = a*v
  else:
    unrolled(i, K):
      result.data[i] = applyAlong(a, v.data[i], TensorAxis[axis-1])

template applyAt*(a, v: typed; axis: static[int]): untyped {.untyped.} =
  ## a applied to one vector axis of v, where 0 is the outermost
  applyAlong(a, v, TensorAxis[axis])

func tensorProduct*[T; N, K: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, K, H]
): Matrix[Matrix[T, K], N] {.untyped, acceleratorInline.} =
  ## Independent spaces, in left-outer, right-inner order.
  unrolled(i, N):
    unrolled(j, N):
      unrolled(k, K):
        unrolled(m, K): result.data[i][j].data[k][m] = a.data[i][j]*b.data[k][m]

func trace*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): T {.untyped, acceleratorInline.} =
  result = a.data[0][0]
  unrolled(i, N - 1): result = result + a.data[i + 1][i + 1]

func conj*[T: SomeNumber](a: T): T {.acceleratorInline.} = a

func conj*[P: static[int]](a: Real[P]): Real[P] {.acceleratorInline.} = a

func adj*[T: SomeNumber|Real|Complex|Word|PackedComplex](
  a: T
): T {.untyped, acceleratorInline.} =
  conj(a)

func adj*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## The conjugate transpose, a†, which is in the set of a
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = adj(a.data[j][i])

func dot*[T: SomeNumber|Real|Complex|Word|PackedComplex](
  a: T,
  b: T
): T {.untyped, acceleratorInline.} =
  ## conj(a)*b, conjugate-linear in a
  conj(a)*b

func accumulateDot[S, T](sum: var S; a, b: T) {.untyped, acceleratorInline.} =
  ## Add conj(a)*b to a sum.
  sum = sum + dot(a, b)

func accumulateDot[P: static[int]](
  sum: var Complex[P];
  a: Complex[P],
  b: Complex[P]
) {.untyped, acceleratorInline.} =
  sum.re = sum.re + a.re*b.re + a.im*b.im
  sum.im = sum.im + a.re*b.im - a.im*b.re

func accumulateDot[P, L: static[int]](
  sum: var PackedComplex[P, L];
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
) {.untyped, acceleratorInline.} =
  addProduct(sum.re, a.re, b.re)
  addProduct(sum.re, a.im, b.im)
  addProduct(sum.im, a.re, b.im)
  subtractProduct(sum.im, a.im, b.re)

func dot*[T; N: static[int]](
  a: Vector[T, N],
  b: Vector[T, N]
): scalarType(T) {.untyped, acceleratorInline.} =
  ## The sum of dot over the components. Lanes stay separate.
  result = dot(a.data[0], b.data[0])
  unrolled(i, N - 1): accumulateDot(result, a.data[i + 1], b.data[i + 1])

func dot*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): scalarType(T) {.untyped, acceleratorInline.} =
  result = default(scalarType(T))
  unrolled(i, N):
    unrolled(j, N): accumulateDot(result, a.data[i][j], b.data[i][j])

func `[]`*[T; L: static[int]](
  a: Word[T, L];
  i: int
): T {.untyped, acceleratorInline.} = a.data[i]

func `[]=`*[T; L: static[int]](
  a: var Word[T, L];
  i: int;
  x: T
) {.untyped, acceleratorInline.} =
  a.data[i] = x

template inRegisters(T: untyped; n: static[int]): bool {.untyped.} =
  fillsRegisters(n) and
    (T is float64 or T is float32 or T is Real[D] or T is Real[S])

template start[T; L: static[int]](a: Word[T, L]): untyped {.untyped.} =
  ## Where the numbers of a word are
  when T is SomeFloat: addr a.data[0]
  else: addr a.data[0].value

func splat*[T; L: static[int]](
  shape: typedesc[Word[T, L]];
  x: T
): Word[T, L] {.untyped, acceleratorInline.} =
  ## A word with x in every lane
  when inRegisters(T, L):
    when T is SomeFloat: fillLanes(L, start(result), x)
    else: fillLanes(L, start(result), x.value)
  else:
    for lane in 0..<L: result.data[lane] = x

func addProduct[T; L: static[int]](
  z: var Word[T, L];
  a: Word[T, L],
  b: Word[T, L]
) {.untyped, acceleratorInline.} =
  ## Add a*b to z.
  when inRegisters(T, L): addProductLanes(L, start(z), start(a), start(b))
  else:
    for lane in 0..<L: z.data[lane] = z.data[lane] + a.data[lane]*b.data[lane]

func subtractProduct[T; L: static[int]](
  z: var Word[T, L];
  a: Word[T, L],
  b: Word[T, L]
) {.untyped, acceleratorInline.} =
  ## Subtract a*b from z.
  when inRegisters(T, L): subtractProductLanes(L, start(z), start(a), start(b))
  else:
    for lane in 0..<L: z.data[lane] = z.data[lane] - a.data[lane]*b.data[lane]

func `+`*[T; L: static[int]](
  a, b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  when inRegisters(T, L): addLanes(L, start(result), start(a), start(b))
  else:
    for lane in 0..<L: result.data[lane] = a.data[lane] + b.data[lane]

func `-`*[T; L: static[int]](
  a, b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  when inRegisters(T, L): subtractLanes(L, start(result), start(a), start(b))
  else:
    for lane in 0..<L: result.data[lane] = a.data[lane] - b.data[lane]

func `*`*[T; L: static[int]](
  a, b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  when inRegisters(T, L): multiplyLanes(L, start(result), start(a), start(b))
  else:
    for lane in 0..<L: result.data[lane] = a.data[lane]*b.data[lane]

func `/`*[T; L: static[int]](
  a, b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  when inRegisters(T, L): divideLanes(L, start(result), start(a), start(b))
  else:
    for lane in 0..<L: result.data[lane] = a.data[lane]/b.data[lane]

func `-`*[T; L: static[int]](
  a: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  when inRegisters(T, L): negateLanes(L, start(result), start(a))
  else:
    for lane in 0..<L: result.data[lane] = -a.data[lane]

func `+`*[T; L: static[int]](
  a: Word[T, L];
  b: T
): Word[T, L] {.untyped, acceleratorInline.} =
  a + splat(Word[T, L], b)

func `-`*[T; L: static[int]](
  a: Word[T, L];
  b: T
): Word[T, L] {.untyped, acceleratorInline.} =
  a - splat(Word[T, L], b)

func `*`*[T; A: SomeNumber|Real|Complex; L: static[int]](
  a: Word[T, L];
  b: A
): Word[T, L] {.untyped, acceleratorInline.} =
  when T is SomeFloat and A is SomeNumber: splat(Word[T, L], T(b))*a
  elif A is T: splat(Word[T, L], b)*a
  else:
    for lane in 0..<L: result.data[lane] = a.data[lane]*b

func `+`*[T; L: static[int]](
  a: T;
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  splat(Word[T, L], a) + b

func `-`*[T; L: static[int]](
  a: T;
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  splat(Word[T, L], a) - b

func `+`*[P, L: static[int]](
  a: Word[Real[P], L];
  b: float64
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  a + makeReal[P](b)

func `+`*[P, L: static[int]](
  a: float64;
  b: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  makeReal[P](a) + b

func `-`*[P, L: static[int]](
  a: Word[Real[P], L];
  b: float64
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  a - makeReal[P](b)

func `-`*[P, L: static[int]](
  a: float64;
  b: Word[Real[P], L]
): Word[Real[P], L] {.untyped, acceleratorInline.} =
  makeReal[P](a) - b

func `*`*[T; A: SomeNumber|Real|Complex; L: static[int]](
  a: A;
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  when T is SomeFloat and A is SomeNumber: splat(Word[T, L], T(a))*b
  elif A is T: splat(Word[T, L], a)*b
  else:
    for lane in 0..<L: result.data[lane] = a*b.data[lane]

func `/`*[T; A: SomeNumber|Real|Complex; L: static[int]](
  a: Word[T, L];
  b: A
): Word[T, L] {.untyped, acceleratorInline.} =
  when T is SomeFloat and A is SomeNumber: a/splat(Word[T, L], T(b))
  elif A is T: a/splat(Word[T, L], b)
  else:
    for lane in 0..<L: result.data[lane] = a.data[lane]/b

func `/`*[T; A: SomeNumber|Real|Complex; L: static[int]](
  a: A;
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  when T is SomeFloat and A is SomeNumber: splat(Word[T, L], T(a))/b
  elif A is T: splat(Word[T, L], a)/b
  else:
    for lane in 0..<L: result.data[lane] = a/b.data[lane]

func horizontalSum*[T; L: static[int]](
  a: Word[T, L]
): T {.untyped, acceleratorInline.} =
  ## The sum of the lanes, in their order
  result = a.data[0]
  for i in 1..<L: result = result + a.data[i]

func rotate*[T; L: static[int]](
  a: Word[T, L];
  displacement: int
): Word[T, L] {.untyped, acceleratorInline.} =
  ## Lane i of the result is lane (i + displacement) mod L of a.
  let d = (displacement mod L + L) mod L

  for i in 0..<L: result.data[i] = a.data[(i+d) mod L]

func loadWord*[T; L: static[int]](
  shape: typedesc[Word[T, L]];
  src: openArray[T];
  first: int
): Word[T, L] {.untyped, acceleratorInline.} =
  ## The L numbers of src from first on
  for i in 0..<L: result.data[i] = src[first+i]

proc storeWord*[T; L: static[int]](
  dst: var openArray[T];
  first: int;
  a: Word[T, L]
) {.untyped, acceleratorInline.} =
  ## Store the lanes of a in dst from first on.
  for i in 0..<L: dst[first+i] = a.data[i]

func permuteWord[T; L, level: static[int]](
  a: Word[T, L];
  index: typedesc[TensorAxis[level]]
): Word[T, L] {.untyped, acceleratorInline.} =
  when (L and (L - 1)) != 0 or level < 0 or (L shr (level + 1)) == 0:
    {.error: "invalid permutation level for this lane count".}
  for i in 0..<L: result.data[i] = a.data[i xor (L shr (level+1))]

template permute*[T; L: static[int]](
  a: Word[T, L];
  level: static[int]
): untyped {.untyped.} =
  ## As in Grid, exchange logical lanes i and i xor (L shr (level+1)).
  permuteWord(a, TensorAxis[level])

func conj*[T; L: static[int]](
  a: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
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

func fma*(a, b, c: float32): float32 {.acceleratorInline.} =
  ## a*b + c, rounded once
  nativeFma32(a, b, c)

func fma*(
  a, b, c: float64
): float64 {.acceleratorInline.} = nativeFma64(a, b, c)

func fma*(a, b, c: Half): Half {.acceleratorInline.} =
  ## a*b + c, rounded to binary64 and then to binary16
  toHalf(nativeFma64(
    float64(toSingle(a)),
    float64(toSingle(b)),
    float64(toSingle(c))
  ))

func fma*[P: static[int]](
  a, b, c: Real[P]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: fma(a.value, b.value, c.value))

func fma*[T; L: static[int]](
  a, b, c: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  for i in 0..<L: result.data[i] = fma(a.data[i], b.data[i], c.data[i])

func `+`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](re: a.re + b.re, im: a.im + b.im)

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](re: a.re - b.re, im: a.im - b.im)

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](re: -a.re, im: -a.im)

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  result = PackedComplex[P, L](re: a.re*b.re, im: a.re*b.im)
  subtractProduct(result.re, a.im, b.im)
  addProduct(result.im, a.im, b.re)

func conj*[P, L: static[int]](
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](re: a.re, im: -a.im)

func permuteComplex[P, L, level: static[int]](
  a: PackedComplex[P, L];
  index: typedesc[TensorAxis[level]]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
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
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](
    re: rotate(a.re, displacement),
    im: rotate(a.im, displacement)
  )

func horizontalSum*[P, L: static[int]](
  a: PackedComplex[P, L]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: horizontalSum(a.re), im: horizontalSum(a.im))

func timesI*[P: static[int]](
  a: Complex[P]
): Complex[P] {.untyped, acceleratorInline.} =
  ## i*a, which only exchanges the parts and negates one
  Complex[P](re: -a.im, im: a.re)

func timesI*[P, L: static[int]](
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](re: -a.im, im: a.re)

func timesI*[T; N: static[int]](
  a: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = timesI(a.data[i])

func timesI*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = timesI(a.data[i][j])

func laneValue*[T; L: static[int]](
  a: Word[T, L];
  lane: int
): T {.untyped, acceleratorInline.} =
  ## The value of one site of a packed value
  a.data[lane]

func putLane*[T; L: static[int]](
  a: var Word[T, L];
  lane: int;
  v: T
) {.untyped, acceleratorInline.} =
  ## Set one site of a packed value.
  a.data[lane] = v

func laneValue*[P, L: static[int]](
  a: PackedComplex[P, L];
  lane: int
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: a.re.data[lane], im: a.im.data[lane])

func putLane*[P, L: static[int]](
  a: var PackedComplex[P, L];
  lane: int;
  v: Complex[P]
) {.untyped, acceleratorInline.} =
  a.re.data[lane] = v.re
  a.im.data[lane] = v.im

func rearrange*[T; L: static[int]](
  a: Word[T, L];
  offset: int;
  rotated: bool
): Word[T, L] {.untyped, acceleratorInline.} =
  ## The lanes whose numbers are offset ahead, after the last of which comes
  ## the first, or differ in the bits of the offset
  when inRegisters(T, L):
    permuteLanes(L, start(result), start(a), offset, rotated)
  else:
    for i in 0..<L:
      result.data[i] = a.data[if rotated: (i + offset) mod L else: i xor offset]

func rearrange*[P, L: static[int]](
  a: PackedComplex[P, L];
  offset: int;
  rotated: bool
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](
    re: rearrange(a.re, offset, rotated),
    im: rearrange(a.im, offset, rotated)
  )

func rearrange*[T; N: static[int]](
  a: Vector[T, N];
  offset: int;
  rotated: bool
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = rearrange(a.data[i], offset, rotated)

func rearrange*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  offset: int;
  rotated: bool
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = rearrange(a.data[i][j], offset, rotated)

func laneValue*[T; N: static[int]](
  a: Vector[T, N];
  lane: int
): Vector[laneType(T), N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = laneValue(a.data[i], lane)

func laneValue*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  lane: int
): TaggedMatrix[laneType(T), N, G] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = laneValue(a.data[i][j], lane)

func putLane*[T, U; N: static[int]](
  a: var Vector[T, N];
  lane: int;
  v: Vector[U, N]
) {.untyped, acceleratorInline.} =
  unrolled(i, N): putLane(a.data[i], lane, v.data[i])

func putLane*[T, U; N: static[int]; G](
  a: var TaggedMatrix[T, N, G];
  lane: int;
  v: TaggedMatrix[U, N, G]
) {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): putLane(a.data[i][j], lane, v.data[i][j])

func broadcastValue[T; L: static[int]](
  value: T
): packedType(T, L) {.untyped, acceleratorInline.} =
  for i in 0..<L: putLane(result, i, value)

template broadcast*[T](value: T; lanes: static[int]): untyped {.untyped.} =
  ## A packed value with value in every one of its lanes
  broadcastValue[T, lanes](value)

func widen*[T: SomeNumber](x: T): wideType(T) {.untyped, acceleratorInline.} =
  ## x exactly, at double precision or as a 64-bit integer
  wideType(T)(x)

func widen*[P: static[int]](
  x: Real[P]
): Real[D] {.untyped, acceleratorInline.} =
  makeReal[D](toDouble(x))

func widen*[P: static[int]](
  x: Complex[P]
): Complex[D] {.untyped, acceleratorInline.} =
  when P == H: makeComplex[D](float64(toSingle(x.re)), float64(toSingle(x.im)))
  else: makeComplex[D](float64(x.re), float64(x.im))

func wideValue*[T](x: T): wideType(T) {.untyped, acceleratorInline.} =
  ## x at double precision, as wideType(T), the type of a sum, holds it: as
  ## widen(x), which keeps a matrix in its set, but a matrix leaves it
  widen(x)

func wideValue*[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): Matrix[wideType(T), N] {.untyped, acceleratorInline.} =
  general(widen(x))

func widen*[T; N: static[int]](
  x: Vector[T, N]
): Vector[wideType(T), N] {.untyped, acceleratorInline.} =
  ## x at double precision, with the matrices it holds in no set, as
  ## wideType has them
  unrolled(i, N): result.data[i] = wideValue(x.data[i])

func widen*[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): TaggedMatrix[wideType(T), N, G] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = widen(x.data[i][j])

func widen*[T; L: static[int]](
  x: Word[T, L]
): Word[wideType(T), L] {.untyped, acceleratorInline.} =
  when wideType(T) is T: result = x
  else:
    for i in 0..<L: result.data[i] = widen(x.data[i])

func widen*[P, L: static[int]](
  x: PackedComplex[P, L]
): PackedComplex[D, L] {.untyped, acceleratorInline.} =
  when P == D: result = x
  else:
    for i in 0..<L: putLane(result, i, widen(laneValue(x, i)))

# Keep complex lanes in separate real and imaginary words for mixed arithmetic.
func `*`*[P, L: static[int]](
  alpha: Real[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  let scale = splat(Word[storageType(P), L], alpha.value)

  PackedComplex[P, L](re: scale*a.re, im: scale*a.im)

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: Real[P]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  alpha*a

func `*`*[P, L: static[int]](
  alpha: float64;
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  makeReal[P](alpha)*a

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: float64
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  alpha*a

func `/`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: Real[P]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  let scale = splat(Word[storageType(P), L], alpha.value)

  PackedComplex[P, L](re: a.re/scale, im: a.im/scale)

func `/`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: float64
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  a/makeReal[P](alpha)

func `/`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: Word[Real[P], L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  when inRegisters(storageType(P), L):
    divideLanes(L, start(result.re), start(a.re), start(alpha))
    divideLanes(L, start(result.im), start(a.im), start(alpha))
  else:
    for i in 0..<L:
      result.re.data[i] = a.re.data[i]/alpha.data[i].value
      result.im.data[i] = a.im.data[i]/alpha.data[i].value

func `*`*[P, L: static[int]](
  alpha: Complex[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  broadcast(alpha, L)*a

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: Complex[P]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  a*broadcast(alpha, L)

func `*`*[P, L: static[int]](
  alpha: Word[Real[P], L];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  when inRegisters(storageType(P), L):
    multiplyLanes(L, start(result.re), start(alpha), start(a.re))
    multiplyLanes(L, start(result.im), start(alpha), start(a.im))
  else:
    for i in 0..<L:
      result.re.data[i] = alpha.data[i].value*a.re.data[i]
      result.im.data[i] = alpha.data[i].value*a.im.data[i]

func `*`*[P, L: static[int]](
  a: PackedComplex[P, L];
  alpha: Word[Real[P], L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  alpha*a

func `+`*[P, L: static[int]](
  z: Complex[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  broadcast(z, L) + a

func `+`*[P, L: static[int]](
  a: PackedComplex[P, L];
  z: Complex[P]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  a + broadcast(z, L)

func `-`*[P, L: static[int]](
  z: Complex[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  broadcast(z, L) - a

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L];
  z: Complex[P]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  a - broadcast(z, L)

func `+`*[P, L: static[int]](
  r: Real[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](re: a.re + r.value, im: a.im)

func `+`*[P, L: static[int]](
  a: PackedComplex[P, L];
  r: Real[P]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  r + a

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L];
  r: Real[P]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](re: a.re - r.value, im: a.im)

func `-`*[P, L: static[int]](
  r: Real[P];
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](re: r.value - a.re, im: -a.im)

func `+`*[P, L: static[int]](
  a: PackedComplex[P, L];
  r: float64
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  a + makeReal[P](r)

func `+`*[P, L: static[int]](
  r: float64;
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  makeReal[P](r) + a

func `-`*[P, L: static[int]](
  a: PackedComplex[P, L];
  r: float64
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  a - makeReal[P](r)

func `-`*[P, L: static[int]](
  r: float64;
  a: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  makeReal[P](r) - a

# An update may have the same variable on both sides, which the parameters of a
# procedure may not.

template `+=`*[T: Real|Complex|Vector|TaggedMatrix|Word|PackedComplex; X](
  a: T;
  b: X
) {.untyped.} =
  block:
    let target = addr a
    target[] = target[] + b

template `-=`*[T: Real|Complex|Vector|TaggedMatrix|Word|PackedComplex; X](
  a: T;
  b: X
) {.untyped.} =
  block:
    let target = addr a
    target[] = target[] - b

template `*=`*[T: Real|Complex|Vector|TaggedMatrix|Word|PackedComplex; X](
  a: T;
  b: X
) {.untyped.} =
  block:
    let target = addr a
    target[] = target[]*b

template `/=`*[T: Real|Complex|Vector|TaggedMatrix|Word|PackedComplex; X](
  a: T;
  b: X
) {.untyped.} =
  block:
    let target = addr a
    target[] = target[]/b

func row*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  i: int
): Vector[T, N] {.untyped, acceleratorInline.} =
  ## Return an owned row, including when the matrix came from a lane view.
  Vector[T, N](data: a.data[i])

func column*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G];
  j: int
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = a.data[i][j]

func setRow*[T; N: static[int]; G](
  a: var TaggedMatrix[T, N, G];
  v: Vector[T, N];
  i: int
) {.untyped, acceleratorInline.} =
  a.data[i] = v.data

func setColumn*[T; N: static[int]; G](
  a: var TaggedMatrix[T, N, G];
  v: Vector[T, N];
  j: int
) {.untyped, acceleratorInline.} =
  unrolled(i, N): a.data[i][j] = v.data[i]

func outerProduct*[T; N: static[int]](
  x: Vector[T, N],
  y: Vector[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## Return x y†, with conjugation on the right operand.
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = x.data[i]*adj(y.data[j])

func convertPrecision*[T: SomeFloat; U: SomeFloat](
  target: typedesc[T];
  x: U
): T {.untyped, acceleratorInline.} =
  ## x at the precision of target. A narrower one rounds to nearest.
  T(x)

func convertPrecision*[T: SomeFloat](
  target: typedesc[T];
  x: Half
): T {.acceleratorInline.} =
  T(toSingle(x))

func convertPrecision*[T: SomeFloat](
  target: typedesc[Half];
  x: T
): Half {.untyped, acceleratorInline.} =
  toHalf(x)

func convertPrecision*(
  target: typedesc[Half];
  x: Half
): Half {.acceleratorInline.} = x

func convertPrecision*[P, Q: static[int]](
  target: typedesc[Real[P]];
  x: Real[Q]
): Real[P] {.untyped, acceleratorInline.} =
  Real[P](value: convertPrecision(storageType(P), x.value))

func convertPrecision*[P, Q: static[int]](
  target: typedesc[Complex[P]];
  x: Complex[Q]
): Complex[P] {.untyped, acceleratorInline.} =
  Complex[P](re: convertPrecision(storageType(P), x.re),
             im: convertPrecision(storageType(P), x.im))

func convertPrecision*[T, U; N: static[int]](
  target: typedesc[Word[T, N]];
  x: Word[U, N]
): Word[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = convertPrecision(T, x.data[i])

func convertPrecision*[T, U; N: static[int]](
  target: typedesc[Vector[T, N]];
  x: Vector[U, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = convertPrecision(T, x.data[i])

func convertPrecision*[T, U; N: static[int]; G](
  target: typedesc[TaggedMatrix[T, N, G]];
  x: TaggedMatrix[U, N, G]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N): result.data[i][j] = convertPrecision(T, x.data[i][j])

func convertPrecision*[P, Q, L: static[int]](
  target: typedesc[PackedComplex[P, L]];
  x: PackedComplex[Q, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  type W = Word[storageType(P), L]
  PackedComplex[P, L](re: convertPrecision(W, x.re),
                      im: convertPrecision(W, x.im))

{.pop.}

include tensors/elementary
include tensors/masks
