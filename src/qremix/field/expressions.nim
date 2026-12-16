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
import qremix/layout/coordinates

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

proc remixMultiply[T, U; N: static[int]; G](
  a: Field[TaggedMatrix[T, N, G]];
  b: Field[Vector[U, N]];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[Vector[U, N]] {.untyped.} =
  result = b.newLike()
  eagerBody(`*`, a, b, result, target)

template `*`*[T, U; N: static[int]; G](
  a: Field[TaggedMatrix[T, N, G]];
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

template `-=`*[T, X](dst: Field[T]; x: X) {.untyped.} = updateBody(`-`, dst, x)

template `*=`*[T, X](dst: Field[T]; x: X) {.untyped.} = updateBody(`*`, dst, x)

template `/=`*[T, X](dst: Field[T]; x: X) {.untyped.} = updateBody(`/`, dst, x)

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

proc remixTrace[T; N: static[int]; G](
  src: Field[TaggedMatrix[T, N, G]];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(src, Field[T])
  unaryBody(trace, src, result, target)

template trace*[T; N: static[int]; G](
  src: Field[TaggedMatrix[T, N, G]]
): untyped {.untyped.} =
  remixTrace(src, ExpressionLibrary, operationLocation())

template exactBody(op, a, b, dst, target: untyped) {.untyped.} =
  # As eagerBody, with numbers as they are written
  block:
    let l = dst.lattice

    atLocation(target):
      var
        w = fusionWrite(executionContext, dst, false)
        x = remixOpenOperand(a, dst, w)
        y = remixOpenOperand(b, dst, w)

      parallel for n in l.sites(Dense):
        w[n] = op(remixSiteValue(x, n), remixSiteValue(y, n))

# Comparisons give a field of bools, as in Grid. A number compares with every
# site.

proc remixLess[T](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`<`, a, b, result, target)

template `<`*[T](
  a: Field[T],
  b: Field[T]
): untyped {.untyped.} =
  remixLess(a, b, ExpressionLibrary, operationLocation())

proc remixLess[T; B: SomeNumber|Real](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`<`, a, b, result, target)

template `<`*[T; B: SomeNumber|Real](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixLess(a, b, ExpressionLibrary, operationLocation())

proc remixLess[A: SomeNumber|Real; T](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(b, Field[bool])
  exactBody(`<`, a, b, result, target)

template `<`*[A: SomeNumber|Real; T](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixLess(a, b, ExpressionLibrary, operationLocation())

proc remixLessEqual[T](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`<=`, a, b, result, target)

template `<=`*[T](
  a: Field[T],
  b: Field[T]
): untyped {.untyped.} =
  remixLessEqual(a, b, ExpressionLibrary, operationLocation())

proc remixLessEqual[T; B: SomeNumber|Real](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`<=`, a, b, result, target)

template `<=`*[T; B: SomeNumber|Real](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixLessEqual(a, b, ExpressionLibrary, operationLocation())

proc remixLessEqual[A: SomeNumber|Real; T](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(b, Field[bool])
  exactBody(`<=`, a, b, result, target)

template `<=`*[A: SomeNumber|Real; T](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixLessEqual(a, b, ExpressionLibrary, operationLocation())

proc remixEqual[T](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`==`, a, b, result, target)

template `==`*[T](
  a: Field[T],
  b: Field[T]
): untyped {.untyped.} =
  remixEqual(a, b, ExpressionLibrary, operationLocation())

proc remixEqual[T; B: SomeNumber|Real](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`==`, a, b, result, target)

template `==`*[T; B: SomeNumber|Real](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixEqual(a, b, ExpressionLibrary, operationLocation())

proc remixEqual[A: SomeNumber|Real; T](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(b, Field[bool])
  exactBody(`==`, a, b, result, target)

template `==`*[A: SomeNumber|Real; T](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixEqual(a, b, ExpressionLibrary, operationLocation())

# Fields of bools combine site by site, and with a bool as with that at every
# site.

proc remixAnd[T: bool](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`and`, a, b, result, target)

template `and`*[T: bool](
  a: Field[T],
  b: Field[T]
): untyped {.untyped.} =
  remixAnd(a, b, ExpressionLibrary, operationLocation())

proc remixAnd[T: bool](
  a: Field[T];
  b: bool;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`and`, a, b, result, target)

template `and`*[T: bool](
  a: Field[T];
  b: bool
): untyped {.untyped.} =
  remixAnd(a, b, ExpressionLibrary, operationLocation())

proc remixAnd[T: bool](
  a: bool;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(b, Field[bool])
  exactBody(`and`, a, b, result, target)

template `and`*[T: bool](
  a: bool;
  b: Field[T]
): untyped {.untyped.} =
  remixAnd(a, b, ExpressionLibrary, operationLocation())

proc remixOr[T: bool](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`or`, a, b, result, target)

template `or`*[T: bool](
  a: Field[T],
  b: Field[T]
): untyped {.untyped.} =
  remixOr(a, b, ExpressionLibrary, operationLocation())

proc remixOr[T: bool](
  a: Field[T];
  b: bool;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`or`, a, b, result, target)

template `or`*[T: bool](
  a: Field[T];
  b: bool
): untyped {.untyped.} =
  remixOr(a, b, ExpressionLibrary, operationLocation())

proc remixOr[T: bool](
  a: bool;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(b, Field[bool])
  exactBody(`or`, a, b, result, target)

template `or`*[T: bool](
  a: bool;
  b: Field[T]
): untyped {.untyped.} =
  remixOr(a, b, ExpressionLibrary, operationLocation())

proc remixXor[T: bool](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`xor`, a, b, result, target)

template `xor`*[T: bool](
  a: Field[T],
  b: Field[T]
): untyped {.untyped.} =
  remixXor(a, b, ExpressionLibrary, operationLocation())

proc remixXor[T: bool](
  a: Field[T];
  b: bool;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(a, Field[bool])
  exactBody(`xor`, a, b, result, target)

template `xor`*[T: bool](
  a: Field[T];
  b: bool
): untyped {.untyped.} =
  remixXor(a, b, ExpressionLibrary, operationLocation())

proc remixXor[T: bool](
  a: bool;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(b, Field[bool])
  exactBody(`xor`, a, b, result, target)

template `xor`*[T: bool](
  a: bool;
  b: Field[T]
): untyped {.untyped.} =
  remixXor(a, b, ExpressionLibrary, operationLocation())

proc remixNot[T: bool](
  src: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[bool] {.untyped.} =
  result = remixNewResult(src, Field[bool])
  unaryBody(`not`, src, result, target)

template `not`*[T: bool](src: Field[T]): untyped {.untyped.} =
  remixNot(src, ExpressionLibrary, operationLocation())

# Whole numbers, such as the coordinates of sites

proc remixModulo[T: SomeInteger](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(a, Field[T])
  exactBody(`mod`, a, b, result, target)

template `mod`*[T: SomeInteger](
  a: Field[T],
  b: Field[T]
): untyped {.untyped.} =
  remixModulo(a, b, ExpressionLibrary, operationLocation())

proc remixModulo[T: SomeInteger; B: SomeInteger](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(a, Field[T])
  exactBody(`mod`, a, b, result, target)

template `mod`*[T: SomeInteger; B: SomeInteger](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixModulo(a, b, ExpressionLibrary, operationLocation())

proc remixModulo[A: SomeInteger; T: SomeInteger](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(b, Field[T])
  exactBody(`mod`, a, b, result, target)

template `mod`*[A: SomeInteger; T: SomeInteger](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixModulo(a, b, ExpressionLibrary, operationLocation())

proc remixQuotient[T: SomeInteger](
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(a, Field[T])
  exactBody(`div`, a, b, result, target)

template `div`*[T: SomeInteger](
  a: Field[T],
  b: Field[T]
): untyped {.untyped.} =
  remixQuotient(a, b, ExpressionLibrary, operationLocation())

proc remixQuotient[T: SomeInteger; B: SomeInteger](
  a: Field[T];
  b: B;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(a, Field[T])
  exactBody(`div`, a, b, result, target)

template `div`*[T: SomeInteger; B: SomeInteger](
  a: Field[T];
  b: B
): untyped {.untyped.} =
  remixQuotient(a, b, ExpressionLibrary, operationLocation())

proc remixQuotient[A: SomeInteger; T: SomeInteger](
  a: A;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(b, Field[T])
  exactBody(`div`, a, b, result, target)

template `div`*[A: SomeInteger; T: SomeInteger](
  a: A;
  b: Field[T]
): untyped {.untyped.} =
  remixQuotient(a, b, ExpressionLibrary, operationLocation())

template choiceBody(p, a, b, dst, target: untyped) {.untyped.} =
  block:
    let l = dst.lattice

    atLocation(target):
      var
        w = fusionWrite(executionContext, dst, false)
        c = remixOpenOperand(p, dst, w)
        x = remixOpenOperand(a, dst, w)
        y = remixOpenOperand(b, dst, w)

      parallel for n in l.sites(Dense):
        w[n] = remixChoose(
          remixSiteValue(c, n),
          remixSiteValue(x, n),
          remixSiteValue(y, n)
        )

# What an if or a case on fields is lowered to: at each site the value of one
# operand where a field of bools holds, and of the other elsewhere, as Grid's
# where. The operands have one type of site, as the values of an if have one
# type, and a value of a site stands for a field with it everywhere.

func remixSiteOf[T](x: Field[T]): T {.untyped.} = default(T)

func remixSiteOf[T](x: T): T {.untyped.} = x

proc remixSelect[T](
  predicate: Field[bool];
  a: Field[T],
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(a, Field[T])
  choiceBody(predicate, a, b, result, target)

proc remixSelect[T](
  predicate: Field[bool];
  a: Field[T];
  b: T;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(a, Field[T])
  choiceBody(predicate, a, b, result, target)

proc remixSelect[T](
  predicate: Field[bool];
  a: T;
  b: Field[T];
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(b, Field[T])
  choiceBody(predicate, a, b, result, target)

proc remixSelect[T: SomeNumber|Real|Complex](
  predicate: Field[bool];
  a: T,
  b: T;
  library: typedesc[ExpressionLibrary];
  target: Location
): Field[T] {.untyped.} =
  result = remixNewResult(predicate, Field[T])
  choiceBody(predicate, a, b, result, target)

template remixChoose*[A, B](
  predicate: Field[bool];
  a: A;
  b: B
): untyped {.untyped.} =
  when typeof(remixSiteOf(a)) is typeof(remixSiteOf(b)):
    remixSelect(predicate, a, b, ExpressionLibrary, operationLocation())
  else:
    {.error: "the branches of an if or a case give values of one type".}

proc coordinate*(
  l: Lattice[RemixLanes];
  axis: int,
  parity: int = UnsetParity
): Field[int] =
  ## A field of the global coordinate of each site along the axis, as Grid's
  ## LatticeCoordinate. A field of a checkerboard lattice has the sites of the
  ## parity, Even or Odd.
  result = l.newField(int)
  if parity != UnsetParity: result.setParity(parity)

  within Accelerator:
    var c = result.view(WriteDiscard)

    parallel for n in l.sites(Packed): c[n] = l.coordinate(n, axis, parity)
