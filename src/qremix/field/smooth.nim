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
##   var forward = newFunctor(Tangent)
##   forward.tangent(u) = direction(u)  # moved in, not copied
##   let (value, along) = forward.apply action(u, beta)
##
##   var reverse = newFunctor(Cotangent)
##   let value = reverse.apply action(u, beta)
##   reverse.seed 1.0
##   let force = reverse.cotangent(u)
##
## Arguments are known by where they are. The variables passed to `apply` must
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

  Identity* = object
  Tangent* = object
  Cotangent* = object
  Gradient* = object
  Checkpoint* = object
  AdjointCheck* = object

  IdentityFunctor* = object
  Functor* = object of RootObj
    ## What a functor knows about the variables passed to it
    entries: seq[Entry]
    held: seq[RootRef]
  TangentFunctor* = object of Functor
    ## Carries tangents forward through a call
  CotangentFunctor* = object of Functor
    ## Records a call, and carries cotangents back through it when seeded
    seedType: nil pointer
    backward: unchecked proc (seed: pointer) {.closure.}

  CheckpointFunctor* = object
    ## Keep the inputs of a reverse call and recompute its tape at seed.
    reverse: CotangentFunctor
  AdjointCheckFunctor* = object
    forward: TangentFunctor
    sigma: nil RootRef
    seedType: nil pointer
  AdjointReport* = object
    ## Real pairings at the output and input, respectively.
    lhs*, rhs*, absoluteError*, relativeError*: float64
  GradientFunctor* = object
    reverse: CotangentFunctor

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

template apply*(
  functor: TangentFunctor; call: untyped
): untyped {.untyped.} =
  ## The value of the call and its tangent along the tangents given
  block:
    # Keep the caller's bound directions, but release expression arguments
    # and implicit zeros as soon as this evaluation finishes.
    var directions = functor
    remixRunTangent(directions, call)

template apply*(
  functor: var CotangentFunctor;
  call: untyped
): untyped {.untyped.} =
  ## The value of the call, which is recorded until it is seeded
  remixRunCotangent(functor, call)

template apply*(f: IdentityFunctor; call: untyped): untyped {.untyped.} =
  ## Evaluate the original call, including calls without smooth rules.
  call

template run*(f: var TangentFunctor; call: untyped): untyped {.untyped.} =
  ## Compatibility spelling for apply.
  f.apply(call)

template run*(f: var CotangentFunctor; call: untyped): untyped {.untyped.} =
  f.apply(call)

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

proc newFunctor*(kind: typedesc[Identity]): IdentityFunctor = IdentityFunctor()
proc newFunctor*(kind: typedesc[Tangent]): TangentFunctor = TangentFunctor()
proc newFunctor*(kind: typedesc[Cotangent]): CotangentFunctor =
  CotangentFunctor()
proc newFunctor*(kind: typedesc[Gradient]): GradientFunctor = GradientFunctor()

proc newTangentFunctor*(): TangentFunctor = newFunctor(Tangent)
proc newCotangentFunctor*(): CotangentFunctor = newFunctor(Cotangent)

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
  ## The tangent of the variable x, to be set before `apply`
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

proc seedTypeOf[T](): pointer {.untyped.} =
  ## A unique address per concrete seed type, to guard type erasure.
  var token {.threadvar.}: int
  addr token

proc remixRecord*[T](f: var CotangentFunctor; back: Back[T]) {.untyped.} =
  ## Keeps the backward procedure of the call that ran, for `seed`
  f.seedType = seedTypeOf[T]()
  f.backward = proc (seed: pointer) {.closure.} =
    back(cast[ptr T](seed)[])

proc seed*[T](f: var CotangentFunctor; sigma: T) {.untyped.} =
  ## Carries the cotangent sigma of the recorded result back to its arguments
  if f.backward == nil: quit "seed: apply a procedure first"
  require(f.seedType == seedTypeOf[T](), "wrong cotangent seed type")
  f.backward(addr sigma)

proc remixCotangentOfKey*[T, U](
  f: CotangentFunctor;
  key: ptr T;
  t: typedesc[U]
): ptr U {.untyped.} =
  ## Where the cotangent of the argument at key was added up
  let found = f.find(pointer(key))
  if found == nil: quit "cotangent: the variable was not an argument of apply"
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

template apply*(f: var GradientFunctor; call: untyped): untyped {.untyped.} =
  ## A real scalar objective has a canonical unit seed.
  block:
    let value: float64 = f.reverse.apply(call)
    f.reverse.seed(1.0)
    value

template wrt*[T](f: GradientFunctor; x: T): untyped {.untyped.} =
  ## The derivative of the scalar objective with respect to x.
  f.reverse.cotangent(x)

proc newFunctor*(kind: typedesc[Checkpoint]): CheckpointFunctor =
  CheckpointFunctor()

proc compose*(
  outer: CheckpointFunctor; inner: CotangentFunctor
): CheckpointFunctor =
  CheckpointFunctor(reverse: inner)

proc newFunctor*(
  outer: typedesc[Checkpoint]; inner: typedesc[Cotangent]
): CheckpointFunctor = compose(newFunctor(outer), newFunctor(inner))

template remixCheckpoint(f, call: untyped): untyped {.
  plugin: "../compiler/smoothing"
.}

template apply*(f: var CheckpointFunctor; call: untyped): untyped {.untyped.} =
  remixCheckpoint(f.reverse, call)

proc seed*[T](f: var CheckpointFunctor; sigma: T) {.untyped.} =
  f.reverse.seed(sigma)

template cotangent*[T](f: CheckpointFunctor; x: T): untyped {.untyped.} =
  f.reverse.cotangent(x)

proc newFunctor*(kind: typedesc[AdjointCheck]): AdjointCheckFunctor =
  AdjointCheckFunctor()

template tangent*[T](f: var AdjointCheckFunctor; x: T): untyped {.untyped.} =
  f.forward.tangent(x)

proc seed*[T](f: var AdjointCheckFunctor; sigma: T) {.untyped.} =
  ## The check can be repeated with the same seed.
  f.seedType = seedTypeOf[T]()
  f.sigma = RemixBox[T](value: duplicate(sigma))

proc remixDirections*(f: var AdjointCheckFunctor): var TangentFunctor =
  f.forward

proc remixOutputPair*[T](
  f: AdjointCheckFunctor; reverse: var CotangentFunctor; along: T
): float64 {.untyped.} =
  let saved = f.sigma
  if saved == nil: quit "AdjointCheck needs an output seed"
  require(f.seedType == seedTypeOf[T](), "wrong AdjointCheck seed type")
  let sigma = cast[RemixBox[T]](saved)
  reverse.seed(sigma.value)
  within Accelerator: result = inner(sigma.value, along)

proc remixInputPair*[T](
  f: var AdjointCheckFunctor; reverse: CotangentFunctor;
  seen: var seq[pointer]; x: ptr T
): float64 {.untyped.} =
  ## Repeated arguments share a cotangent slot, so pair it only once.
  result = 0.0
  when differentiable(x[]):
    if pointer(x) notin seen:
      seen.add pointer(x)
      within Accelerator:
        result = inner(reverse.cotangent(x[]), f.tangent(x[]))

func remixReport*(lhs, rhs: float64): AdjointReport =
  let
    scale = max(abs(lhs), abs(rhs))
    difference = abs(lhs - rhs)
  AdjointReport(
    lhs: lhs, rhs: rhs, absoluteError: difference,
    relativeError: if difference == 0.0: 0.0 else: difference/scale
  )

func passes*(r: AdjointReport; rtol = 1.0e-10; atol = 0.0): bool =
  r.absoluteError <= atol or r.relativeError <= rtol

template remixAdjointCheck(f, call: untyped): untyped {.
  plugin: "../compiler/smoothing"
.}

template apply*(
  f: var AdjointCheckFunctor; call: untyped
): untyped {.untyped.} =
  block:
    # The two passes share one evaluation of each argument.
    var probe = f
    remixAdjointCheck(probe, call)
