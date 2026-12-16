#[
file: src/qremix/linalg/basics.nim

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

## The simplest operations on site matrices: transposes and conjugates, which
## keep a matrix in its set, commutators, the products that the
## decompositions take, the Gram matrix a† a, the Hermitian part, and checks
## that every number is finite, lane by lane. Each has a count of its real
## floating-point operations for one site of a matrix type, as
## `commutatorFlops(M)`.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/scalars

export scalars

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func transpose*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## mᵀ. Every group and algebra here is closed under it, as their
  ## representations are given in real bases, so the set of m is kept.
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = m.data[j][i]

func conj*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## The complex conjugate of each number, which keeps m in its set
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = conj(m.data[i][j])

func conj*[T; N: static[int]](
  v: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  for i in 0..<N: result.data[i] = conj(v.data[i])

func commutator*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## [a, b] = a b - b a. That of two matrices of one Lie algebra is in it.
  general(a)*general(b) - general(b)*general(a)

func commutator*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, Algebra[G]];
  b: TaggedMatrix[T, N, Algebra[G]]
): TaggedMatrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  trusted(TaggedMatrix[T, N, Algebra[G]],
          general(a)*general(b) - general(b)*general(a))

func anticommutator*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## {a, b} = a b + b a
  general(a)*general(b) + general(b)*general(a)

# Products inside the decompositions. Up to N = 4 these are the field layer's
# unrolled `*`. Above, they are loops: an unrolled product of two 8 by 8
# complex matrices is about 14 KiB of GPU code, and a decomposition takes ten
# of them, while a function that the GPU compiler keeps out of line must stay
# within the 128 KiB that its branches reach.

const loopedSize = 5 # the smallest N whose products are loops

func productOf*[T; N: static[int]](a, b: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## a b, unrolled up to N = 4 and a loop above
  when N < loopedSize: result = a*b
  else:
    for i in 0..<N:
      for j in 0..<N:
        var sum = a.data[i][0]*b.data[0][j]

        for k in 1..<N: sum = sum + a.data[i][k]*b.data[k][j]
        result.data[i][j] = sum

func adjointProductOf*[T; N: static[int]](a, b: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## a† b, unrolled up to N = 4 and a loop above
  when N < loopedSize: result = adj(a)*b
  else:
    for i in 0..<N:
      for j in 0..<N:
        var sum = conj(a.data[0][i])*b.data[0][j]

        for k in 1..<N: sum = sum + conj(a.data[k][i])*b.data[k][j]
        result.data[i][j] = sum

func productAdjointOf*[T; N: static[int]](a, b: Matrix[T, N]): Matrix[T, N] {.
  untyped, acceleratorInline
.} =
  ## a b†, unrolled up to N = 4 and a loop above
  when N < loopedSize: result = a*adj(b)
  else:
    for i in 0..<N:
      for j in 0..<N:
        var sum = a.data[i][0]*conj(b.data[j][0])

        for k in 1..<N: sum = sum + a.data[i][k]*conj(b.data[j][k])
        result.data[i][j] = sum

func gram*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## a† a, Hermitian and positive semidefinite
  adj(general(a))*general(a)

func hermitianPart*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## (a + a†)/2, the Hermitian matrix nearest to a (symmetric for real a)
  for i in 0..<N:
    for j in 0..<N:
      result.data[i][j] = 0.5*(a.data[i][j] + adj(a.data[j][i]))

# Finite numbers. x - x is zero for finite x and NaN for infinities and NaN.

func isFinite*[P: static[int]](
  x: Real[P]
): bool {.untyped, acceleratorInline.} =
  ## Whether x is neither infinite nor NaN
  x - x == makeReal[P](0.0)

func isFinite*[P: static[int]](
  x: Complex[P]
): bool {.untyped, acceleratorInline.} =
  isFinite(realComponent(x)) and isFinite(imagPart(x))

func isFinite*[P, L: static[int]](
  x: Word[Real[P], L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  ## Whether each lane is finite
  x - x == makeReal[P](0.0)

func isFinite*[P, L: static[int]](
  x: PackedComplex[P, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  isFinite(realComponent(x)) and isFinite(imagPart(x))

template isFinite*[T; N: static[int]](
  v: Vector[T, N]
): untyped {.untyped.} =
  ## Whether every number of v is finite: a bool for one site and a mask for
  ## a word
  block:
    let x = v
    var ok = isFinite(x.data[0])

    for i in 1..<N: ok = ok and isFinite(x.data[i])
    ok

template isFinite*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## Whether every number of m is finite
  block:
    let x = m
    var ok = isFinite(x.data[0][0])

    for i in 0..<N:
      for j in 0..<N: ok = ok and isFinite(x.data[i][j])
    ok

{.pop.}

# Operation counts

template transposeFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of transpose for one site of type m
  0

template conjFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  0

template commutatorFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  2*matrixProductFlops(N, isComplexType(T)) + N*N*addFlops(isComplexType(T))

template anticommutatorFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  commutatorFlops(m)

template gramFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  matrixProductFlops(N, isComplexType(T))

template hermitianPartFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  N*N*(addFlops(isComplexType(T)) + realTimesFlops(isComplexType(T)))

template isFiniteFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  N*N*addFlops(isComplexType(T))
