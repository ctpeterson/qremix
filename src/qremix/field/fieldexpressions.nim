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
  ## A field expression that initialises a variable in a context. The typed
  ## plugin fuses it into one loop over sites, unless -d:remixNoFusion.
  when defined(remixNoFusion): rhs
  else: remixTypedInit(ExpressionLibrary, rhs)

template remixAssignExpr*(dst, rhs: untyped) {.untyped.} =
  ## The same for an assignment to dst
  when defined(remixNoFusion): remixStoreResult(dst, rhs)
  else: remixTypedAssign(ExpressionLibrary, dst, rhs)

template isLatticeField[T](a: Field[T]): bool = true

template isLatticeField[T](a: T): bool = false

template remixOperationScope*(body: untyped) {.untyped.} =
  ## Run body in a new context where the enclosing one runs.
  block:
    const enclosingLocation = executionLocation
    within enclosingLocation: body

proc assignFieldAt*[T](
  dst: var Field[T];
  src: Field[T];
  target: Location
) {.untyped.} =
  ## Copy src into dst. A dst without a lattice becomes a new field like src,
  ## and one without a parity takes that of src. Both have to be of the same
  ## lattice and parity. If they share storage, nothing is copied.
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
  ## dst = expr in a context. A field is copied, a value fills every site of
  ## a field dst, and anything else is assigned.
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
  ## Where the enclosing context runs, or Accelerator outside of one
  when declared(executionLocation): executionLocation
  else: Accelerator

template atLocation*(location, body: untyped) {.untyped.} =
  ## Run body in a context at location, which may be known only at run time.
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
  ## A new field with the layout and parity of shape
  result = shape.lattice.fieldWithLayout(U, shape.fieldLayout)
  if shape.parity != UnsetParity: result.setParity(shape.parity)

template remixAliases*(dst, x: untyped): untyped {.untyped.} =
  when isLatticeField(x): sameStorage(dst, x)
  else: false

template remixOpenResult*(dst, shape, preserve: untyped): untyped {.untyped.} =
  ## The writer of a fused result. A dst without a lattice becomes a new field
  ## like shape, and one without a parity takes that of shape. Preserve keeps
  ## the values of dst, for when an operand is dst itself.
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

template choosesSites[T](x: Field[T]): bool = true

template choosesSites[T; L: static[int]](x: Word[T, L]): bool = true

template choosesSites[T](x: T): bool = false

template remixPlain*(x: untyped): bool {.untyped.} =
  ## Whether a condition or a selector of an if or a case is a single value.
  ## One that is a field or a packed word has one for each site, which makes
  ## the if or the case data parallel.
  not choosesSites(default(typeof(x)))

template remixOpenOperand*(x, dst, writer: untyped): untyped {.untyped.} =
  ## What a kernel reads of an operand. A number stays as it is written, and
  ## remixSiteNumber makes it real where it meets real numbers.
  when isLatticeField(x): remixOpenInput(x, dst, writer)
  else: x

template remixWholeContext*(context: untyped): bool {.untyped.} =
  ## Whether a field expression, which is not evaluated, has whole numbers
  isWholeField(default(typeof(context)))

template remixSiteNumber*(
  x: untyped;
  whole: static[bool]
): untyped {.untyped.} =
  ## An operand at a site. A whole number is a real one, except where whole
  ## numbers meet.
  when whole or typeof(x) isnot SomeInteger: x
  else: float64(x)

template remixSiteValue*(x, n: untyped): untyped {.untyped.} =
  when isFieldView(x): x[n]
  else: x

template remixPackedOperand*(x: untyped): untyped {.untyped.} =
  ## Whether x allows a loop over packed sites: a field has to be packed.
  when isLatticeField(x): x.fieldLayout == AoSoA
  else: true

template remixPackedMath*(
  x: untyped;
  factor, exact: static[bool]
): untyped {.untyped.} =
  ## Whether x can take part in packed arithmetic. A field can, and so can a
  ## number that only multiplies or divides, as factor says, or only is
  ## compared or chosen, as exact says.
  when isLatticeField(x): true
  elif exact: true
  else: factor and (typeof(x) is float64 or typeof(x) is SomeInteger)

template remixPointLoop*(
  canPack: untyped,
  allPacked: untyped,
  grid: untyped,
  index: untyped,
  body: untyped
) {.untyped.} =
  ## Loop over packed sites if canPack and allPacked, else over dense sites.
  when canPack:
    if allPacked:
      parallel for index in grid.sites(Packed): body
    else:
      parallel for index in grid.sites(Dense): body
  else:
    parallel for index in grid.sites(Dense): body

template remixPutSite*(writer, index, x: untyped) {.untyped.} =
  writer[index] = x

template remixFieldPair*(a, b: untyped): bool {.untyped.} =
  isLatticeField(default(typeof(a))) and isLatticeField(default(typeof(b)))

template getElement[T, M](
  x: FieldView[T, M]; n, i: untyped
): untyped {.untyped.} =
  when T is scalarType(T): x[n]
  else: partAt(x, n, i, T, packedType(scalarType(T), RemixLanes), false)[]

template remixElement*(x, n, i: untyped): untyped {.untyped.} =
  when isFieldView(x): getElement(x, n, i)
  else: x

template remixElementLoop*[T](
  writer: FieldView[T, Write];
  index, component, split, element, whole: untyped
) {.untyped.} =
  ## Packed tensors store each scalar as one packed word or complex pair.
  ## Every operand reads this element before the store, even if the result
  ## and an input share the same storage.
  when typeof(index) is PackedIndex[RemixLanes] and T isnot scalarType(T) and
      split and typeof(whole) is packedType(T, RemixLanes):
    for component in 0..<sizeof(T) div sizeof(scalarType(T)):
      partAt(
        writer, index, component, T, packedType(scalarType(T), RemixLanes), true
      )[] = element
  else: writer[index] = whole
