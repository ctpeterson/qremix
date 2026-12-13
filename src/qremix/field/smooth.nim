#[
file: src/qremix/field/smooth.nim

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

## Smooth procedures and the functors that differentiate them.
##
## A smooth procedure is a procedure with the pragma `smooth`. It may promise
## a tangent, a cotangent, or both, by setting them:
##
##   proc action(u: Gauge; beta {.fixed.}: float64): float64 {.smooth.} =
##     result = ...
##     tangent = ...                       # from u.tangent
##     cotangent = proc (sigma: float64) = # into u.cotangent
##       u.cotangent += ...
##
## The tangent and cotangent of a value have the value's type with every
## matrix general, `generalType`: those of a gauge field are fields of
## general matrices, paired by Re tr(a† b) over all links, even when its
## matrices are tagged as in a group, since a tangent of SU(3) is not in
## SU(3). Untagged values have tangents of their own type.
## The parameters are differentiated by type, fields and floats, unless they
## are marked `{.fixed.}`. A procedure that sets neither rule has its rules
## derived from what it calls. A plain call runs none of the rules.
##
## Functors differentiate calls:
##
##   var forward = newTangentFunctor()
##   forward.tangent(u) = direction(u)  # moved in, not copied
##   let (value, along) = forward.run action(u, beta)
##
##   var reverse = newCotangentFunctor()
##   let value = reverse.run action(u, beta)
##   reverse.seed 1.0
##   let force = reverse.cotangent(u)
##
## Arguments are known by where they are. The variables passed to `run` must
## keep their values until the cotangent functor is seeded.
##
## A type can be differentiated once it has `differentiable`, `zeroOf`,
## `duplicate` and `accumulate`, as fields and float64 do here, and `inner`
## pairs its tangents with its cotangents once it has `innerProduct`. Rules
## for an operation are overloads that take `TangentPass` or `CotangentPass`
## first, like the ones for the arithmetic of float64 below. The helpers
## named `remix…` are for the code that `smooth` generates.

import qremix/backend/execution
import qremix/field/expressions
import qremix/field/tensors
import qremix/field/reductions
import qremix/field/transfers

import std/syncio

type
  TangentPass* = object
    ## Selects the tangent face of a smooth procedure
  CotangentPass* = object
    ## Selects the cotangent face of a smooth procedure

type
  Back*[T] = unchecked proc (sigma: T) {.closure.}
    ## From the cotangent of a result, those of the arguments
  RemixBox*[T] = ref object of RootObj
    ## A value that the backward procedures can point at
    value*: T

type
  Entry = object
    key: pointer
    box: RootRef

  Functor* = object of RootObj
    ## What a functor knows about the variables passed to it
    entries: seq[Entry]
    held: seq[RootRef]
  TangentFunctor* = object of Functor
    ## Carries tangents forward through a call
  CotangentFunctor* = object of Functor
    ## Records a call, and carries cotangents back through it when seeded
    backward: unchecked proc (seed: pointer) {.closure.}

template smooth*(routine: untyped) {.plugin: "../compiler/smoothing".}
  ## Makes a procedure smooth, as in `proc f(...): T {.smooth.} =`

template remixRunTangent(
  functor: untyped,
  call: untyped
): untyped {.plugin: "../compiler/smoothing".}

template remixRunCotangent(
  functor: untyped,
  call: untyped
): untyped {.plugin: "../compiler/smoothing".}

template run*(functor: var TangentFunctor; call: untyped): untyped {.untyped.} =
  ## The value of the call and its tangent along the tangents given
  remixRunTangent(functor, call)

template run*(
  functor: var CotangentFunctor;
  call: untyped
): untyped {.untyped.} =
  ## The value of the call, which is recorded until it is seeded
  remixRunCotangent(functor, call)

template differentiable*[T](x: Field[T]): bool = true
template differentiable*(x: float64): bool = true

template differentiable*[T](x: T): bool = false
  ## Whether values like x have tangents and cotangents

template remixIsFieldValue*[T](x: Field[T]): bool = true
template remixIsFieldValue*[T](x: T): bool = false

template remixTangentOf*[T](x: Field[T]): untyped {.untyped.} =
  ## A value of the type of the tangents and cotangents of x, for the types
  ## that generated code declares
  default(Field[generalType(T)])

template remixTangentOf*[T](x: T): untyped {.untyped.} = x

proc zeroOf*(x: float64): float64 = 0.0

proc zeroOf*[T](x: Field[T]): Field[generalType(T)] {.untyped.} =
  ## A tangent or cotangent of zero
  when generalType(T) is T:
    result = default(Field[T])
    within Accelerator: result = 0.0*x
  else:
    result = fieldWithLayout(x.lattice, generalType(T), x.fieldLayout)
    if x.parity != UnsetParity: result.setParity(x.parity)
    within Accelerator: result.fill(default(generalType(T)))

proc duplicate*(x: float64): float64 = x

proc duplicate*[T](x: Field[T]): Field[T] {.untyped.} =
  ## A new field with the values of x
  result = newLike(x)
  result.copyField(x)

proc accumulate*(target: var float64; x: float64) = target += x

proc accumulate*[T](target: var Field[T]; x: Field[T]) {.untyped.} =
  within Accelerator: target += x

proc remixNilSlotOf*[U](t: typedesc[U]): unchecked ptr U = nil

template remixNilSlot*[T](x: T): untyped {.untyped.} =
  ## No tangent or cotangent
  remixNilSlotOf(typeof(remixTangentOf(x)))

# Derived rules get these types from procedures, since the types cannot be
# written in the declarations of generic procedures that are not checked
# until they are instantiated.

proc remixSlotOf*[T](p: ptr T): unchecked ptr T = p
proc remixNoBackOf*[U](t: typedesc[U]): Back[U] = nil
template remixNoBack*[T](x: T): untyped {.untyped.} =
  remixNoBackOf(typeof(remixTangentOf(x)))
proc remixEmptyBoxOf*[U](t: typedesc[U]): nil RemixBox[U] = nil
template remixEmptyBox*[T](x: T): untyped {.untyped.} =
  remixEmptyBoxOf(typeof(remixTangentOf(x)))
proc remixSomeBox*[T](x: sink T): nil RemixBox[T] = RemixBox[T](value: x)
proc remixNewTape*(): seq[proc () {.closure.}] = @[]
proc remixNewKeep*(): seq[RootRef] = @[]

proc remixBackStep*[T](
  back: Back[T];
  cotangent: nil RemixBox[T]
): proc () {.closure.} {.untyped.} =
  ## A step of a tape: the backward procedure with its cotangent
  result = proc () {.closure.} =
    if cotangent != nil: back(cotangent.value)

proc innerProduct*(a, b: float64): float64 = a*b

proc inner*[T](a, b: T): float64 {.untyped.} =
  ## Re⟨a, b⟩, which pairs a tangent and a cotangent. For fields, as for
  ## `innerProduct`, every rank calls it within a context.
  let product = innerProduct(a, b)
  when product is float64: result = product
  else: result = product.re

# The rules of arithmetic, which derived rules use. They are faces without
# a plain procedure: the plain operators are the ones of the language.

proc `+`*(
  m: TangentPass;
  point: var float64,
  tangent: var float64;
  a: ptr float64,
  b: ptr float64;
  da: unchecked ptr float64,
  db: unchecked ptr float64
) =
  point = a[] + b[]
  tangent = da[] + db[]

proc `+`*(
  m: CotangentPass;
  point: var float64;
  back: var Back[float64];
  a: ptr float64,
  b: ptr float64;
  ca: unchecked ptr float64,
  cb: unchecked ptr float64
) =
  point = a[] + b[]
  back = proc (sigma: float64) {.closure.} =
    if ca != nil: ca[] += sigma
    if cb != nil: cb[] += sigma

proc `-`*(
  m: TangentPass;
  point: var float64,
  tangent: var float64;
  a: ptr float64,
  b: ptr float64;
  da: unchecked ptr float64,
  db: unchecked ptr float64
) =
  point = a[] - b[]
  tangent = da[] - db[]

proc `-`*(
  m: CotangentPass;
  point: var float64;
  back: var Back[float64];
  a: ptr float64,
  b: ptr float64;
  ca: unchecked ptr float64,
  cb: unchecked ptr float64
) =
  point = a[] - b[]
  back = proc (sigma: float64) {.closure.} =
    if ca != nil: ca[] += sigma
    if cb != nil: cb[] -= sigma

proc `-`*(
  m: TangentPass;
  point: var float64,
  tangent: var float64;
  a: ptr float64;
  da: unchecked ptr float64
) =
  point = -a[]
  tangent = -da[]

proc `-`*(
  m: CotangentPass;
  point: var float64;
  back: var Back[float64];
  a: ptr float64;
  ca: unchecked ptr float64
) =
  point = -a[]
  back = proc (sigma: float64) {.closure.} =
    if ca != nil: ca[] -= sigma

proc `*`*(
  m: TangentPass;
  point: var float64,
  tangent: var float64;
  a: ptr float64,
  b: ptr float64;
  da: unchecked ptr float64,
  db: unchecked ptr float64
) =
  point = a[]*b[]
  tangent = da[]*b[] + a[]*db[]

proc `*`*(
  m: CotangentPass;
  point: var float64;
  back: var Back[float64];
  a: ptr float64,
  b: ptr float64;
  ca: unchecked ptr float64,
  cb: unchecked ptr float64
) =
  let (x, y) = (a[], b[])
  point = a[]*b[]
  back = proc (sigma: float64) {.closure.} =
    if ca != nil: ca[] += sigma*y
    if cb != nil: cb[] += sigma*x

proc `/`*(
  m: TangentPass;
  point: var float64,
  tangent: var float64;
  a: ptr float64,
  b: ptr float64;
  da: unchecked ptr float64,
  db: unchecked ptr float64
) =
  point = a[]/b[]
  tangent = (da[] - point*db[])/b[]

proc `/`*(
  m: CotangentPass;
  point: var float64;
  back: var Back[float64];
  a: ptr float64,
  b: ptr float64;
  ca: unchecked ptr float64,
  cb: unchecked ptr float64
) =
  point = a[]/b[]
  let (q, y) = (point, b[])
  back = proc (sigma: float64) {.closure.} =
    if ca != nil: ca[] += sigma/y
    if cb != nil: cb[] -= sigma*q/y

proc remixCopy*[T](x: T): T {.untyped.} = duplicate(x)

proc remixCopy*[T, U](
  m: TangentPass;
  point: var T,
  tangent: var U;
  x: ptr T;
  dx: unchecked ptr U
) {.untyped.} =
  point = duplicate(x[])
  tangent = duplicate(dx[])

proc remixCopy*[T, U](
  m: CotangentPass;
  point: var T;
  back: var Back[U];
  x: ptr T;
  cx: unchecked ptr U
) {.untyped.} =
  point = duplicate(x[])
  back = proc (sigma: U) {.closure.} =
    if cx != nil: accumulate(cx[], sigma)

proc newTangentFunctor*(): TangentFunctor = TangentFunctor()
proc newCotangentFunctor*(): CotangentFunctor = CotangentFunctor()

proc find(f: Functor; key: pointer): nil RootRef =
  for e in f.entries:
    if e.key == key: return e.box
  result = nil

proc remixHold*[T](f: var Functor; x: sink T): ptr T {.untyped.} =
  ## An argument that is not a variable, kept as long as the functor needs it
  let box = RemixBox[T](value: x)
  f.held.add box
  result = addr box.value

proc remixTangentSlotOf*[T, U](
  f: var TangentFunctor;
  key: ptr T;
  t: typedesc[U]
): unchecked ptr U {.untyped.} =
  ## The tangent of an argument: the one given, or else zero
  when differentiable(key[]):
    let found = f.find(pointer(key))
    if found != nil:
      let held = cast[RemixBox[U]](found)
      return addr held.value
    let box = RemixBox[U](value: zeroOf(key[]))
    f.entries.add Entry(key: pointer(key), box: box)
    result = addr box.value
  else: result = nil

template remixTangentSlot*[T](
  f: var TangentFunctor;
  key: ptr T
): untyped {.untyped.} =
  remixTangentSlotOf(f, key, typeof(remixTangentOf(key[])))

template tangent*[T](f: var TangentFunctor; x: T): untyped {.untyped.} =
  ## The tangent of the variable x, to be set before `run`
  remixTangentSlot(f, addr x)[]

proc remixBegin*(f: var CotangentFunctor) =
  ## Forgets what an earlier run recorded
  f.entries = @[]
  f.held = @[]
  f.backward = nil

proc remixCotangentSlotOf*[T, U](
  f: var CotangentFunctor;
  key: ptr T;
  t: typedesc[U]
): unchecked ptr U {.untyped.} =
  ## Where the cotangent of an argument is added up
  when differentiable(key[]):
    let found = f.find(pointer(key))
    if found != nil:
      let held = cast[RemixBox[U]](found)
      return addr held.value
    let box = RemixBox[U](value: zeroOf(key[]))
    f.entries.add Entry(key: pointer(key), box: box)
    result = addr box.value
  else: result = nil

template remixCotangentSlot*[T](
  f: var CotangentFunctor;
  key: ptr T
): untyped {.untyped.} =
  remixCotangentSlotOf(f, key, typeof(remixTangentOf(key[])))

proc remixRecord*[T](f: var CotangentFunctor; back: Back[T]) {.untyped.} =
  ## Keeps the backward procedure of the call that ran, for `seed`
  f.backward = proc (seed: pointer) {.closure.} =
    back(cast[ptr T](seed)[])

proc seed*[T](f: var CotangentFunctor; sigma: T) {.untyped.} =
  ## Carries the cotangent sigma of the recorded result back to its arguments
  if f.backward == nil: quit "seed: the functor has not run anything"
  f.backward(addr sigma)

proc remixCotangentOfKey*[T, U](
  f: CotangentFunctor;
  key: ptr T;
  t: typedesc[U]
): ptr U {.untyped.} =
  ## Where the cotangent of the argument at key was added up
  let found = f.find(pointer(key))
  if found == nil: quit "cotangent: the variable was not an argument of run"
  let box = cast[RemixBox[U]](found)
  result = addr box.value

template remixCotangentOf*[T](
  f: CotangentFunctor;
  key: ptr T
): untyped {.untyped.} =
  remixCotangentOfKey(f, key, typeof(remixTangentOf(key[])))

template cotangent*[T](f: CotangentFunctor; x: T): untyped {.untyped.} =
  ## The cotangent of the variable x, after seeding
  remixCotangentOf(f, addr x)[]
