#[
file: src/qremix/field/groups/closure.nim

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

## The operations that keep a matrix in its group or algebra. A product of two
## matrices of one group is in it, and so are sums, differences and real
## multiples of the matrices of one algebra; everything else that tensors
## gives is a General matrix.

import qremix/field/tensors
import qremix/field/groups/sets

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

func trusted*[T, U; N: static[int]; G, H](
  target: typedesc[Matrix[U, N, G]];
  m: Matrix[T, N, H]
): Matrix[T, N, G] {.untyped, acceleratorInline.} =
  ## m, taken to be in the set of target, with the numbers of m: no check is
  ## made and nothing is projected. `lieGroupProjection` and
  ## `lieAlgebraProjection` put a matrix in a set.
  Matrix[T, N, G](data: m.data)

func unit[T: SomeFloat](t: typedesc[T]): T {.acceleratorInline.} = T(1)
func unit[P: static[int]](
  t: typedesc[Real[P]]
): Real[P] {.acceleratorInline.} =
  Real[P](1.0)
func unit[P: static[int]](
  t: typedesc[Complex[P]]
): Complex[P] {.acceleratorInline.} =
  Complex[P](1.0, 0.0)

func unit[P, L: static[int]](
  t: typedesc[PackedComplex[P, L]]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  broadcast(Complex[P](1.0, 0.0), L)

func unit[T; L: static[int]](
  t: typedesc[Word[T, L]]
): Word[T, L] {.untyped, acceleratorInline.} =
  broadcast(unit(T), L)

func identity*[T; N: static[int]; G](
  target: typedesc[Matrix[T, N, G]]
): Matrix[T, N, G] {.untyped, acceleratorInline.} =
  ## The unit matrix of the type of target, which is in every group
  result = default(Matrix[T, N, G])
  for i in 0..<N: result.data[i][i] = unit(T)

func `*`*[T; N: static[int]; G: LieGroup](
  a: Matrix[T, N, G];
  b: Matrix[T, N, G]
): Matrix[T, N, G] {.untyped, acceleratorInline.} =
  Matrix[T, N, G](data: (general(a)*general(b)).data)

func `*`*[P, L, N: static[int]; G: LieGroup](
  a: Matrix[PackedComplex[P, L], N, G];
  b: Matrix[PackedComplex[P, L], N, G]
): Matrix[PackedComplex[P, L], N, G] {.
  untyped, semantics: "remix.packedMatrixProduct", acceleratorInline
.} =
  Matrix[PackedComplex[P, L], N, G](data: (general(a)*general(b)).data)

func `+`*[T; N: static[int]; G](
  a: Matrix[T, N, Algebra[G]];
  b: Matrix[T, N, Algebra[G]]
): Matrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  Matrix[T, N, Algebra[G]](data: (general(a) + general(b)).data)

func `-`*[T; N: static[int]; G](
  a: Matrix[T, N, Algebra[G]];
  b: Matrix[T, N, Algebra[G]]
): Matrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  Matrix[T, N, Algebra[G]](data: (general(a) - general(b)).data)

func `-`*[T; N: static[int]; G](
  a: Matrix[T, N, Algebra[G]]
): Matrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  Matrix[T, N, Algebra[G]](data: (-general(a)).data)

func `*`*[T; A: SomeNumber|Real|Word; N: static[int]; G](
  a: Matrix[T, N, Algebra[G]];
  b: A
): Matrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  Matrix[T, N, Algebra[G]](data: (general(a)*b).data)

func `*`*[T; A: SomeNumber|Real|Word; N: static[int]; G](
  b: A;
  a: Matrix[T, N, Algebra[G]]
): Matrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  Matrix[T, N, Algebra[G]](data: (b*general(a)).data)

func `/`*[T; A: SomeNumber|Real|Word; N: static[int]; G](
  a: Matrix[T, N, Algebra[G]];
  b: A
): Matrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  Matrix[T, N, Algebra[G]](data: (general(a)/b).data)
