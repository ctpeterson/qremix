#[
file: src/qremix/field/expressions.nim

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

## Whole-field arithmetic and its eager reference implementation. The lexical
## context sends assignments to the typed plugin, which emits the same site
## loop used by explicit kernels. Aliased input reads share the output lease.
##
## Evaluating a whole-field expression in one loop over sites follows the
## expression templates of Grid (https://github.com/paboyle/Grid). See
## ATTRIBUTION.md.

import qremix/backend/execution

export execution

template eagerBody(op, a, b, dst, target: untyped) {.untyped.} =
  block:
    let l = dst.lattice

    atLocation(target):
      var
        w = fusionWrite(executionContext, dst, false)
        x = remixOpenInput(a, dst, w)
        y = remixOpenInput(b, dst, w)

      parallel for n in l.sites(Dense):
        w[n] = op(remixSiteValue(x, n), remixSiteValue(y, n))

proc remixAdd[T](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = a.newLike()
  eagerBody(`+`, a, b, result, target)

template `+`*[T](a, b: Field[T]): untyped {.untyped.} =
  remixAdd(a, b, ExpressionLibrary, operationLocation())

proc remixAdd[A: SomeNumber|Real|Complex; T](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = b.newLike()
  eagerBody(`+`, a, b, result, target)

template `+`*[A: SomeNumber|Real|Complex; T](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixAdd(a, b, ExpressionLibrary, operationLocation())

proc remixAdd[T; B: SomeNumber|Real|Complex](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = a.newLike()
  eagerBody(`+`, a, b, result, target)

template `+`*[T; B: SomeNumber|Real|Complex](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixAdd(a, b, ExpressionLibrary, operationLocation())

proc remixSubtract[T](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = a.newLike()
  eagerBody(`-`, a, b, result, target)

template `-`*[T](a, b: Field[T]): untyped {.untyped.} =
  remixSubtract(a, b, ExpressionLibrary, operationLocation())

proc remixSubtract[A: SomeNumber|Real|Complex; T](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = b.newLike()
  eagerBody(`-`, a, b, result, target)

template `-`*[A: SomeNumber|Real|Complex; T](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixSubtract(a, b, ExpressionLibrary, operationLocation())

proc remixSubtract[T; B: SomeNumber|Real|Complex](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = a.newLike()
  eagerBody(`-`, a, b, result, target)

template `-`*[T; B: SomeNumber|Real|Complex](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixSubtract(a, b, ExpressionLibrary, operationLocation())

proc remixMultiply[T](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = a.newLike()
  eagerBody(`*`, a, b, result, target)

template `*`*[T](a, b: Field[T]): untyped {.untyped.} =
  remixMultiply(a, b, ExpressionLibrary, operationLocation())

proc remixMultiply[A: SomeNumber|Real|Complex; T](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = b.newLike()
  eagerBody(`*`, a, b, result, target)

template `*`*[A: SomeNumber|Real|Complex; T](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixMultiply(a, b, ExpressionLibrary, operationLocation())

proc remixMultiply[T; B: SomeNumber|Real|Complex](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = a.newLike()
  eagerBody(`*`, a, b, result, target)

template `*`*[T; B: SomeNumber|Real|Complex](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixMultiply(a, b, ExpressionLibrary, operationLocation())

proc remixMultiply[T, U; N: static[int]](
  a: Field[Matrix[T, N]];
  b: Field[Vector[U, N]];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[Vector[U, N]] {.untyped.} =
  result = b.newLike()
  eagerBody(`*`, a, b, result, target)

template `*`*[T, U; N: static[int]](
  a: Field[Matrix[T, N]];
  b: Field[Vector[U, N]]
): untyped {.untyped.} =
  remixMultiply(a, b, ExpressionLibrary, operationLocation())

proc remixDivide[T](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = a.newLike()
  eagerBody(`/`, a, b, result, target)

template `/`*[T](a, b: Field[T]): untyped {.untyped.} =
  remixDivide(a, b, ExpressionLibrary, operationLocation())

proc remixDivide[A: SomeNumber|Real|Complex; T](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = b.newLike()
  eagerBody(`/`, a, b, result, target)

template `/`*[A: SomeNumber|Real|Complex; T](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixDivide(a, b, ExpressionLibrary, operationLocation())

proc remixDivide[T; B: SomeNumber|Real|Complex](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = a.newLike()
  eagerBody(`/`, a, b, result, target)

template `/`*[T; B: SomeNumber|Real|Complex](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixDivide(a, b, ExpressionLibrary, operationLocation())

template updateBody(op, dst, x: untyped) {.untyped.} =
  when declared(executionLocation):
    remixOperationScope: dst = op(dst, x)
  else:
    within Accelerator: dst = op(dst, x)

template `+=`*[T, X](dst: Field[T]; x: X) {.untyped.} =
  ## Change a field in place, in one loop with the expression x.
  updateBody(`+`, dst, x)

template `-=`*[T, X](dst: Field[T]; x: X) {.untyped.} =
  updateBody(`-`, dst, x)

template `*=`*[T, X](dst: Field[T]; x: X) {.untyped.} =
  updateBody(`*`, dst, x)

template `/=`*[T, X](dst: Field[T]; x: X) {.untyped.} =
  updateBody(`/`, dst, x)

template unaryBody(op, src, dst, target: untyped) {.untyped.} =
  let grid = src.lattice

  atLocation(target):
    let input = src.view(Read)
    var output = dst.view(WriteDiscard)

    parallel for n in grid.sites(Dense): output[n] = op(input[n])

proc remixNegate[T](
  src: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(src, Field[T])
  unaryBody(`-`, src, result, target)

template `-`*[T](src: Field[T]): untyped {.untyped.} =
  remixNegate(src, ExpressionLibrary, operationLocation())

proc remixAdj[T](
  src: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(src, Field[T])
  unaryBody(adj, src, result, target)

template adj*[T](src: Field[T]): untyped {.untyped.} =
  remixAdj(src, ExpressionLibrary, operationLocation())

proc remixConj[T](
  src: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(src, Field[T])
  unaryBody(conj, src, result, target)

template conj*[T](src: Field[T]): untyped {.untyped.} =
  remixConj(src, ExpressionLibrary, operationLocation())

proc remixTrace[T; N: static[int]](
  src: Field[Matrix[T, N]];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(src, Field[T])
  unaryBody(trace, src, result, target)

template trace*[T; N: static[int]](
  src: Field[Matrix[T, N]]
): untyped {.untyped.} =
  remixTrace(src, ExpressionLibrary, operationLocation())
