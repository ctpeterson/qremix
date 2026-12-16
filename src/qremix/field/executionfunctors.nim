#[
file: src/qremix/field/executionfunctors.nim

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

## Independent evaluations and precision-specialized calls to lattice
## procedures. The caller chooses the data and the callee chooses its rules.

import qremix/backend/execution
import qremix/field/transfers
import qremix/field/linearization

type
  Batch* = object
  Precision* = object
  BatchFunctor* = object
  BatchTangentFunctor* = object
  PrecisionFunctor*[P: static[int]] = object
  PrecisionLinearization*[P: static[int]] = object
    precision: PrecisionFunctor[P]

proc newFunctor*(kind: typedesc[Batch]): BatchFunctor = BatchFunctor()

proc compose*(
  outer: BatchFunctor; inner: TangentFunctor
): BatchTangentFunctor = BatchTangentFunctor()

proc newFunctor*(
  outer: typedesc[Batch]; inner: typedesc[Tangent]
): BatchTangentFunctor = compose(newFunctor(outer), newFunctor(inner))

template newFunctor*(
  kind: typedesc[Precision]; bits: static[int]
): untyped {.untyped.} =
  when bits != H and bits != S and bits != D:
    {.error: "Precision expects H, S or D".}
  PrecisionFunctor[bits]()

proc compose*[P: static[int]](
  outer: PrecisionFunctor[P]; inner: LinearizationFunctor
): PrecisionLinearization[P] = PrecisionLinearization[P](precision: outer)

template newFunctor*(
  outer: typedesc[Precision]; inner: typedesc[Linearization];
  bits: static[int]
): untyped {.untyped.} =
  compose(newFunctor(outer, bits), newFunctor(inner))

template mapBatch(inputs, call: untyped): untyped {.untyped.} =
  block:
    # Borrow a named batch of move-only fields. Keep temporaries alive
    # until the last item is evaluated.
    when compiles(addr inputs):
      let storage = addr inputs
      template points: untyped = storage[]
    else:
      let storage = inputs
      template points: untyped = storage
    var i = 0
    template remixBatchItem: untyped {.inject.} = points[i]
    var values = newSeq[typeof(call)](points.len)
    while i < points.len:
      values[i] = call
      inc i
    values

template alongBatch(call: untyped): untyped {.untyped.} =
  block:
    var forward = newFunctor(Tangent)
    remixCopyInto(forward.tangent(remixBatchPoint), remixBatchItem)
    forward.apply(call)

template mapDirections(point, inputs, call: untyped): untyped {.untyped.} =
  block:
    let remixBatchPoint {.inject.} = duplicate(point)
    mapBatch(inputs, alongBatch(call))

template remixBatchCall(
  library: typedesc; f, call: untyped
): untyped {.plugin: "../compiler/executioncalls".}

template remixBatchTangent(
  library: typedesc; f, call: untyped
): untyped {.plugin: "../compiler/executioncalls".}

template apply*(f: BatchFunctor; call: untyped): untyped {.untyped.} =
  ## Evaluate the call once per element of the leading argument.
  remixBatchCall(Batch, f, call)

template apply*(f: BatchTangentFunctor; call: untyped): untyped {.untyped.} =
  ## At one point, evaluate each direction with a fresh tangent state.
  remixBatchTangent(Batch, f, call)

template atPrecision[P, Q: static[int]](
  f: PrecisionFunctor[P]; t: typedesc[Real[Q]]
): typedesc {.untyped.} = Real[P]

template atPrecision[P, Q: static[int]](
  f: PrecisionFunctor[P]; t: typedesc[Complex[Q]]
): typedesc {.untyped.} = Complex[P]

template atPrecision[P: static[int]; T; N: static[int]](
  f: PrecisionFunctor[P]; t: typedesc[Vector[T, N]]
): typedesc {.untyped.} = Vector[atPrecision(f, T), N]

template atPrecision[P: static[int]; T; N: static[int]; G](
  f: PrecisionFunctor[P]; t: typedesc[TaggedMatrix[T, N, G]]
): typedesc {.untyped.} = TaggedMatrix[atPrecision(f, T), N, G]

proc roundedField[T, U](x: Field[T]; t: typedesc[U]): Field[U] {.untyped.} =
  result = x.lattice.fieldWithLayout(U, x.fieldLayout)
  if x.parity != UnsetParity: result.setParity(x.parity)
  convertField(result, x)

template asPrecision[P: static[int]; T](
  f: PrecisionFunctor[P]; x: Field[T]
): untyped {.untyped.} =
  roundedField(x, atPrecision(f, T))

template asPrecision[P: static[int]; T](
  f: PrecisionFunctor[P]; x: T
): untyped {.untyped.} =
  when T is SomeFloat or T is Half:
    convertPrecision(storageType(P), x)
  else:
    convertPrecision(atPrecision(f, T), x)

template atWorkingPrecision(f, point, call: untyped): untyped {.untyped.} =
  block:
    let remixConvertedInput {.inject.} = asPrecision(f, point)
    call

template linearAtPrecision(f, point, call: untyped): untyped {.untyped.} =
  block:
    let remixConvertedInput {.inject.} = asPrecision(f.precision, point)
    newFunctor(Linearization).apply(call)

template remixPrecisionCall(
  library: typedesc; f, call: untyped
): untyped {.plugin: "../compiler/executioncalls".}

template apply*[P: static[int]](
  f: PrecisionFunctor[P]; call: untyped
): untyped {.untyped.} =
  ## Re-resolve the procedure with the first input at precision P.
  remixPrecisionCall(Precision, f, call)

template remixLinearPrecisionCall(
  library: typedesc; f, call: untyped
): untyped {.plugin: "../compiler/executioncalls".}

template apply*[P: static[int]](
  f: PrecisionLinearization[P]; call: untyped
): untyped {.untyped.} =
  ## The point and the differential both use the selected precision.
  remixLinearPrecisionCall(Precision, f, call)
