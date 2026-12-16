#[
file: src/qremix/field/linearization.nim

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

## Matrix-free derivatives. Each operator owns the point of evaluation and
## creates independent differentiation state for every product.

import qremix/backend/execution
import qremix/field/groups/sets
import qremix/field/smooth
import qremix/field/transfers

export smooth

type
  Linearization* = object
  GaussNewton* = object
  LinearizationFunctor* = object
  GaussNewtonFunctor* = object
  AdjointFunctor* = object
  Differential*[A, B] = object
    ## The action and adjoint under QrEmiX's real inner product.
    push: proc (x: A): B {.closure.}
    pull: proc (y: B): A {.closure.}

proc newDifferential*[A, B](
  push: proc (x: A): B {.closure.};
  pull: proc (y: B): A {.closure.}
): Differential[A, B] {.untyped.} =
  Differential[A, B](push: push, pull: pull)

proc apply*[A, B](j: Differential[A, B]; x: A): B {.untyped.} =
  j.push(x)

proc apply*[A, B](j: Differential[A, B]; y: var B; x: A) {.untyped.} =
  ## The three-argument operation that FieldOperator expects.
  when B is Field:
    let value = j.push(x)
    copyField(y, value)
  else: y = j.push(x)

proc adj*[A, B](j: Differential[A, B]): Differential[B, A] {.untyped.} =
  newDifferential(j.pull, j.push)

proc normal*[A, B](j: Differential[A, B]): Differential[A, A] {.untyped.} =
  ## The normal operator J†J, with no explicit matrix.
  let product = proc (x: A): A {.closure.} =
    let y = j.apply(x)
    adj(j).apply(y)
  newDifferential(product, product)

proc newFunctor*(kind: typedesc[Linearization]): LinearizationFunctor =
  LinearizationFunctor()

proc newFunctor*(kind: typedesc[GaussNewton]): GaussNewtonFunctor =
  GaussNewtonFunctor()

proc newFunctor*(kind: typedesc[Adjoint]): AdjointFunctor = AdjointFunctor()

template apply*[T](f: AdjointFunctor; op: T): untyped {.untyped.} =
  ## Respect the adjoint operation supplied by the operator type.
  adj(op)

proc remixSnapshot*[T](x: T): RemixBox[T] {.untyped.} =
  ## Fields own their copied storage. Immutable parameters, such as stencil
  ## descriptions, retain their usual value semantics.
  when compiles(duplicate(x)):
    RemixBox[T](value: duplicate(x))
  else:
    RemixBox[T](value: x)

template remixLinearize(call: untyped): untyped {.
  plugin: "../compiler/smoothing"
.}

template apply*(f: LinearizationFunctor; call: untyped): untyped {.untyped.} =
  ## Hold the other arguments fixed and vary the first.
  remixLinearize(call)

template apply*(f: GaussNewtonFunctor; call: untyped): untyped {.untyped.} =
  block:
    var (point, j) = remixLinearize(call)
    (move(point), normal(j))

type AdjointLinearization* = object

proc compose*(
  outer: AdjointFunctor; inner: LinearizationFunctor
): AdjointLinearization = AdjointLinearization()

proc newFunctor*(
  outer: typedesc[Adjoint]; inner: typedesc[Linearization]
): AdjointLinearization = compose(newFunctor(outer), newFunctor(inner))

template apply*(f: AdjointLinearization; call: untyped): untyped {.untyped.} =
  block:
    var (point, j) = remixLinearize(call)
    (move(point), adj(j))
