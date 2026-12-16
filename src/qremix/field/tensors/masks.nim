#[
file: src/qremix/field/tensors/masks.nim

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

## Comparisons of site values, and the choices that ifs and cases on them are
## lowered to. Included by tensors. Comparing the numbers of one site gives a
## bool. Comparing packed words gives a mask, a `Word[bool, L]` with a bool for
## each lane. An if on a mask computes every branch and takes each lane from
## the one that holds there.
##
## Choosing values lane by lane with a predicate follows `where` in Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

{.push noinit.}

# A real number compares with whole numbers exactly, as with float64 numbers in
# elementary.nim.

func `<`*[P: static[int]; A: SomeInteger](
  a: Real[P];
  b: A
): bool {.untyped, acceleratorInline.} =
  toDouble(a) < float64(b)

func `<`*[A: SomeInteger; P: static[int]](
  a: A;
  b: Real[P]
): bool {.untyped, acceleratorInline.} =
  float64(a) < toDouble(b)

func `<=`*[P: static[int]; A: SomeInteger](
  a: Real[P];
  b: A
): bool {.untyped, acceleratorInline.} =
  toDouble(a) <= float64(b)

func `<=`*[A: SomeInteger; P: static[int]](
  a: A;
  b: Real[P]
): bool {.untyped, acceleratorInline.} =
  float64(a) <= toDouble(b)

func `==`*[P: static[int]; A: SomeNumber](
  a: Real[P];
  b: A
): bool {.untyped, acceleratorInline.} =
  toDouble(a) == float64(b)

func `==`*[A: SomeNumber; P: static[int]](
  a: A;
  b: Real[P]
): bool {.untyped, acceleratorInline.} =
  float64(a) == toDouble(b)

template comparand(T: typedesc; x: untyped): untyped {.untyped.} =
  ## x, a number, as what the lanes of a word of T compare with: a whole
  ## number for whole numbers, else a float64
  when typeof(x) is T: x
  elif T is SomeInteger:
    when typeof(x) is SomeInteger: T(x)
    else: {.error: "whole numbers are compared with whole numbers".}
  elif typeof(x) is SomeNumber: float64(x)
  else: x

# Comparisons of packed words, lane by lane

func `<`*[T; L: static[int]](
  a, b: Word[T, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] < b.data[lane]

func `<=`*[T; L: static[int]](
  a, b: Word[T, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] <= b.data[lane]

func `==`*[T; L: static[int]](
  a, b: Word[T, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] == b.data[lane]

func `<`*[T; L: static[int]; A: SomeNumber|Real](
  a: Word[T, L];
  b: A
): Word[bool, L] {.untyped, acceleratorInline.} =
  let x = comparand(T, b)

  for lane in 0..<L: result.data[lane] = a.data[lane] < x

func `<`*[A: SomeNumber|Real; T; L: static[int]](
  a: A;
  b: Word[T, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  let x = comparand(T, a)

  for lane in 0..<L: result.data[lane] = x < b.data[lane]

func `<=`*[T; L: static[int]; A: SomeNumber|Real](
  a: Word[T, L];
  b: A
): Word[bool, L] {.untyped, acceleratorInline.} =
  let x = comparand(T, b)

  for lane in 0..<L: result.data[lane] = a.data[lane] <= x

func `<=`*[A: SomeNumber|Real; T; L: static[int]](
  a: A;
  b: Word[T, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  let x = comparand(T, a)

  for lane in 0..<L: result.data[lane] = x <= b.data[lane]

func `==`*[T; L: static[int]; A: SomeNumber|Real](
  a: Word[T, L];
  b: A
): Word[bool, L] {.untyped, acceleratorInline.} =
  let x = comparand(T, b)

  for lane in 0..<L: result.data[lane] = a.data[lane] == x

func `==`*[A: SomeNumber|Real; T; L: static[int]](
  a: A;
  b: Word[T, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  let x = comparand(T, a)

  for lane in 0..<L: result.data[lane] = x == b.data[lane]

func `==`*[P, L: static[int]](
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  (a.re == b.re) and (a.im == b.im)

# Masks combine lane by lane, and with a bool as with that bool in every lane.

func `not`*[L: static[int]](
  a: Word[bool, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = not a.data[lane]

func `and`*[L: static[int]](
  a, b: Word[bool, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] and b.data[lane]

func `and`*[L: static[int]](
  a: Word[bool, L];
  b: bool
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] and b

func `and`*[L: static[int]](
  a: bool;
  b: Word[bool, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  b and a

func `or`*[L: static[int]](
  a, b: Word[bool, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] or b.data[lane]

func `or`*[L: static[int]](
  a: Word[bool, L];
  b: bool
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] or b

func `or`*[L: static[int]](
  a: bool;
  b: Word[bool, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  b or a

func `xor`*[L: static[int]](
  a, b: Word[bool, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] xor b.data[lane]

func `xor`*[L: static[int]](
  a: Word[bool, L];
  b: bool
): Word[bool, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] xor b

func `xor`*[L: static[int]](
  a: bool;
  b: Word[bool, L]
): Word[bool, L] {.untyped, acceleratorInline.} =
  b xor a

# Whole numbers in packed words, such as the coordinates of their sites

func `mod`*[T: SomeInteger; L: static[int]](
  a: Word[T, L],
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] mod b.data[lane]

func `mod`*[T: SomeInteger; L: static[int]; A: SomeInteger](
  a: Word[T, L];
  b: A
): Word[T, L] {.untyped, acceleratorInline.} =
  let x = T(b)

  for lane in 0..<L: result.data[lane] = a.data[lane] mod x

func `mod`*[A: SomeInteger; T: SomeInteger; L: static[int]](
  a: A;
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  let x = T(a)

  for lane in 0..<L: result.data[lane] = x mod b.data[lane]

func `div`*[T: SomeInteger; L: static[int]](
  a: Word[T, L],
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L: result.data[lane] = a.data[lane] div b.data[lane]

func `div`*[T: SomeInteger; L: static[int]; A: SomeInteger](
  a: Word[T, L];
  b: A
): Word[T, L] {.untyped, acceleratorInline.} =
  let x = T(b)

  for lane in 0..<L: result.data[lane] = a.data[lane] div x

func `div`*[A: SomeInteger; T: SomeInteger; L: static[int]](
  a: A;
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  let x = T(a)

  for lane in 0..<L: result.data[lane] = x div b.data[lane]

# A choice by a mask takes each lane from one value or the other.

func selectSites[T; L: static[int]](
  mask: Word[bool, L];
  a: Word[T, L],
  b: Word[T, L]
): Word[T, L] {.untyped, acceleratorInline.} =
  for lane in 0..<L:
    result.data[lane] = if mask.data[lane]: a.data[lane] else: b.data[lane]

func selectSites[P, L: static[int]](
  mask: Word[bool, L];
  a: PackedComplex[P, L],
  b: PackedComplex[P, L]
): PackedComplex[P, L] {.untyped, acceleratorInline.} =
  PackedComplex[P, L](
    re: selectSites(mask, a.re, b.re),
    im: selectSites(mask, a.im, b.im)
  )

func selectSites[T; N, L: static[int]](
  mask: Word[bool, L];
  a: Vector[T, N],
  b: Vector[T, N]
): Vector[T, N] {.untyped, acceleratorInline.} =
  unrolled(i, N): result.data[i] = selectSites(mask, a.data[i], b.data[i])

func selectSites[T; N, L: static[int]; G](
  mask: Word[bool, L];
  a: TaggedMatrix[T, N, G],
  b: TaggedMatrix[T, N, G]
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  unrolled(i, N):
    unrolled(j, N):
      result.data[i][j] = selectSites(mask, a.data[i][j], b.data[i][j])

{.pop.}

# Whether a site value has lanes

template packedSite[T; L: static[int]](x: Word[T, L]): bool {.untyped.} = true

template packedSite[P, L: static[int]](
  x: PackedComplex[P, L]
): bool {.untyped.} =
  true

template packedSite[T; N: static[int]](x: Vector[T, N]): bool {.untyped.} =
  packedSite(default(T))

template packedSite[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): bool {.untyped.} =
  packedSite(default(T))

template packedSite[T](x: T): bool {.untyped.} = false

template inLanes(x: untyped; lanes: static[int]): untyped {.untyped.} =
  ## x with lanes: a value of one site is the same in all of them.
  when packedSite(default(typeof(x))): x
  else: broadcast(x, lanes)

# What the statement plugin lowers ifs and cases to. Their values have one
# type, as in Nim, so that an if compiles the same with bools and with masks.

template remixChoose*[A, B](condition: bool; a: A; b: B): untyped {.untyped.} =
  ## a if the condition holds, else b. Only the value taken is computed.
  when A is B: (if condition: a else: b)
  else:
    {.error: "the branches of an if or a case give values of one type".}

template remixChoose*[A, B; L: static[int]](
  mask: Word[bool, L];
  a: A;
  b: B
): untyped {.untyped.} =
  ## Each lane from a where the mask is true and from b elsewhere. Both are
  ## computed.
  when laneType(A) is laneType(B):
    selectSites(mask, inLanes(a, L), inLanes(b, L))
  else:
    {.error: "the branches of an if or a case give values of one type".}
