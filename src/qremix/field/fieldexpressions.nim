#[
file: src/qremix/field/fieldexpressions.nim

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

## Field assignment and view preparation shared by compiler-generated and eager
## arithmetic.

template remixInitExpr*(rhs: untyped): untyped {.untyped.} =
  when defined(remixNoFusion): rhs
  else: remixTypedInit(ExpressionLibrary, rhs)

template remixAssignExpr*(dst, rhs: untyped) {.untyped.} =
  when defined(remixNoFusion): remixStoreResult(dst, rhs)
  else: remixTypedAssign(ExpressionLibrary, dst, rhs)

template isLatticeField[T](a: Field[T]): bool = true

template isLatticeField[T](a: T): bool = false

template remixOperationScope*(body: untyped) {.untyped.} =
  block:
    const enclosingLocation = executionLocation
    within enclosingLocation: body

proc assignFieldAt*[T](
  dst: var Field[T];
  src: Field[T];
  target: Location
) {.untyped.} =
  if dst.lattice.geometry.identity == 0: dst = src.newLike()
  require(
    dst.lattice.geometry.identity == src.lattice.geometry.identity,
    "field assignment requires the same lattice"
  )
  if dst.parity == UnsetParity: dst.setParity(src.parity)
  require(dst.parity == src.parity, "field assignment requires the same parity")
  if sameStorage(dst, src): return
  let grid = dst.lattice

  atLocation(target):
    let v = src.view(Read)
    var w = dst.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = v[n]

template remixStoreResult*(dst, expr: untyped) {.untyped.} =
  when isLatticeField(dst) and isLatticeField(expr):
    assignFieldAt(dst, expr, operationLocation())
  elif isLatticeField(dst):
    block:
      let
        fillValue = expr
        grid = dst.lattice

      remixOperationScope:
        var w = dst.view(WriteDiscard)

        parallel for n in grid.sites(Dense): w[n] = fillValue
  else: dst = expr

template operationLocation*(): untyped {.untyped.} =
  when declared(executionLocation): executionLocation
  else: Accelerator

template atLocation*(location, body: untyped) {.untyped.} =
  if location == Host:
    within Host: body
  else:
    within Accelerator: body

template isFieldView[T, M](a: FieldView[T, M]): bool = true

template isFieldView[T](a: T): bool = false

template remixChooseField*(a, b: untyped): untyped {.untyped.} =
  when isLatticeField(a): a
  else: b

proc remixNewResult*[T, U](
  shape: Field[T];
  t: typedesc[Field[U]]
): Field[U] {.untyped.} =
  result = shape.lattice.fieldWithLayout(U, shape.fieldLayout)
  if shape.parity != UnsetParity: result.setParity(shape.parity)

template remixAliases*(dst, x: untyped): untyped {.untyped.} =
  when isLatticeField(x): sameStorage(dst, x)
  else: false

template remixOpenResult*(dst, shape, preserve: untyped): untyped {.untyped.} =
  block:
    if dst.lattice.geometry.identity == 0:
      dst = remixNewResult(shape, typeof(dst))
    if dst.parity == UnsetParity and shape.parity != UnsetParity:
      dst.setParity(shape.parity)
    fusionWrite(executionContext, dst, preserve)

template isWholeField[T: SomeInteger](a: Field[T]): bool = true

template isWholeField[T](a: T): bool = false

template remixOpenInput*(x, dst, writer: untyped): untyped {.untyped.} =
  ## What a kernel reads of an operand. A whole number is a real one, except
  ## to a field of whole numbers.
  when isLatticeField(x):
    when typeof(x) is typeof(dst):
      if sameStorage(x, dst): fusionAliasRead(writer)
      else: x.view(Read)
    else: x.view(Read)
  elif typeof(x) is SomeInteger:
    when isWholeField(dst): x
    else: float64(x)
  else: x

template remixSiteValue*(x, n: untyped): untyped {.untyped.} =
  when isFieldView(x): x[n]
  else: x

template remixPackedOperand*(x: untyped): untyped {.untyped.} =
  when isLatticeField(x): x.fieldLayout == AoSoA
  else: true

template remixPackedMath*(
  x: untyped;
  factor: static[bool]
): untyped {.untyped.} =
  when isLatticeField(x): true
  else: factor and (typeof(x) is float64 or typeof(x) is SomeInteger)

template remixPointLoop*(
  canPack: untyped,
  allPacked: untyped,
  grid: untyped,
  index: untyped,
  body: untyped
) {.untyped.} =
  when canPack:
    if allPacked:
      parallel for index in grid.sites(Packed): body
    else:
      parallel for index in grid.sites(Dense): body
  else:
    parallel for index in grid.sites(Dense): body

template remixPutSite*(writer, index, x: untyped) {.untyped.} =
  writer[index] = x
