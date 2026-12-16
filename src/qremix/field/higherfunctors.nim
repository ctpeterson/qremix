#[
file: src/qremix/field/higherfunctors.nim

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

## Higher derivatives and truncated Taylor expansions.

import qremix/field/linearization

type
  Taylor*[N: static[int]] = object
    ## Coefficients of a(t) + s b(t), reduced by t^(N+1) and s².
    ## b carries the second direction independently of the first one.
    a*, b*: array[N + 1, float64]

func `[]`*[N: static[int]](x: Taylor[N]; i: int): float64 =
  ## The coefficient, i.e. the i-th derivative divided by i factorial.
  x.a[i]

func taylor*[N: static[int]](x: float64): Taylor[N] =
  result = default(Taylor[N])
  result.a[0] = x

func `+`*[N: static[int]](x, y: Taylor[N]): Taylor[N] =
  result = default(Taylor[N])
  for i in 0..N:
    result.a[i] = x.a[i] + y.a[i]
    result.b[i] = x.b[i] + y.b[i]

func `-`*[N: static[int]](x: Taylor[N]): Taylor[N] =
  result = default(Taylor[N])
  for i in 0..N:
    result.a[i] = -x.a[i]
    result.b[i] = -x.b[i]

func `-`*[N: static[int]](x, y: Taylor[N]): Taylor[N] = x + (-y)

func `*`*[N: static[int]](x, y: Taylor[N]): Taylor[N] =
  result = default(Taylor[N])
  for i in 0..N:
    for k in 0..i:
      result.a[i] += x.a[k]*y.a[i-k]
      result.b[i] += x.a[k]*y.b[i-k] + x.b[k]*y.a[i-k]

func `/`*[N: static[int]](x, y: Taylor[N]): Taylor[N] =
  # Solve y*result = x in increasing degree.
  result = default(Taylor[N])
  for i in 0..N:
    var
      a = x.a[i]
      b = x.b[i]
    for k in 1..i:
      a -= y.a[k]*result.a[i-k]
      b -= y.a[k]*result.b[i-k] + y.b[k]*result.a[i-k]
    result.a[i] = a/y.a[0]
    result.b[i] = (b - y.b[0]*result.a[i])/y.a[0]

func `+`*[N: static[int]](x: Taylor[N]; y: float64): Taylor[N] =
  x + taylor[N](y)

func `+`*[N: static[int]](x: float64; y: Taylor[N]): Taylor[N] =
  taylor[N](x) + y

func `-`*[N: static[int]](x: Taylor[N]; y: float64): Taylor[N] =
  x - taylor[N](y)

func `-`*[N: static[int]](x: float64; y: Taylor[N]): Taylor[N] =
  taylor[N](x) - y

func `*`*[N: static[int]](x: Taylor[N]; y: float64): Taylor[N] =
  x*taylor[N](y)

func `*`*[N: static[int]](x: float64; y: Taylor[N]): Taylor[N] =
  taylor[N](x)*y

func `/`*[N: static[int]](x: Taylor[N]; y: float64): Taylor[N] =
  x/taylor[N](y)

func `/`*[N: static[int]](x: float64; y: Taylor[N]): Taylor[N] =
  taylor[N](x)/y

func `+=`*[N: static[int]](x: var Taylor[N]; y: Taylor[N]) = x = x + y
func `-=`*[N: static[int]](x: var Taylor[N]; y: Taylor[N]) = x = x - y
func `*=`*[N: static[int]](x: var Taylor[N]; y: Taylor[N]) = x = x*y
func `/=`*[N: static[int]](x: var Taylor[N]; y: Taylor[N]) = x = x/y

type
  Jet* = object
  Hessian* = object
  JetFunctor*[N: static[int]] = object
    direction: TangentFunctor
  MixedFunctor* = object
    first, second: TangentFunctor
  CurvatureFunctor* = object
    direction: TangentFunctor
  HessianFunctor* = object

template newFunctor*(
  kind: typedesc[Jet]; order: static[int] = 2
): untyped {.untyped.} =
  when order < 1: {.error: "positive Taylor order required".}
  else: JetFunctor[order]()

proc newFunctor*(kind: typedesc[Hessian]): HessianFunctor =
  HessianFunctor()

template tangent*[N: static[int]; T](
  f: var JetFunctor[N]; x: T
): untyped {.untyped.} =
  f.direction.tangent(x)

template tangent*[T](f: var MixedFunctor; x: T): untyped {.untyped.} =
  f.first.tangent(x)

template secondTangent*[T](f: var MixedFunctor; x: T): untyped {.untyped.} =
  f.second.tangent(x)

template tangent*[T](f: var CurvatureFunctor; x: T): untyped {.untyped.} =
  f.direction.tangent(x)

type HessianPass* = object

proc compose*(outer, inner: TangentFunctor): MixedFunctor =
  MixedFunctor(first: inner, second: outer)

proc compose*(outer: TangentFunctor; inner: GradientFunctor): CurvatureFunctor =
  CurvatureFunctor(direction: outer)

proc newFunctor*(outer, inner: typedesc[Tangent]): MixedFunctor =
  MixedFunctor()

proc newFunctor*(
  outer: typedesc[Tangent]; inner: typedesc[Gradient]
): CurvatureFunctor =
  CurvatureFunctor()

proc jetArg[N: static[int]](
  f: var JetFunctor[N]; x, dx: float64; i: int
): Taylor[N] =
  result = taylor[N](x)
  result.a[1] = dx

proc jetArg(f: var CurvatureFunctor; x, dx: float64; i: int): Taylor[1] =
  result = taylor[1](x)
  result.a[1] = dx
  if i == 1: result.b[0] = 1.0

template remixJetInput*(f, x, i: untyped): untyped {.untyped.} =
  block:
    when typeof(x) is float64:
      when f is HessianFunctor:
        var v = taylor[1](x)
        if i == 1:
          v.a[1] = 1.0
          v.b[0] = 1.0
        v
      elif f is MixedFunctor:
        var v = taylor[1](x)
        when compiles(addr x):
          v.a[1] = f.tangent(x)
          v.b[0] = f.secondTangent(x)
        v
      else:
        when compiles(addr x): jetArg(f, x, f.tangent(x), i)
        else: jetArg(f, x, 0.0, i)
    else: x

func remixJetResult*[N: static[int]](
  f: JetFunctor[N]; x: Taylor[N]
): Taylor[N] = x

func remixJetResult*(
  f: MixedFunctor; x: Taylor[1]
): ((float64, float64), (float64, float64)) =
  ((x.a[0], x.a[1]), (x.b[0], x.b[1]))

func remixJetResult*(
  f: CurvatureFunctor; x: Taylor[1]
): (float64, float64) =
  (x.b[0], x.b[1])

proc remixJetResult*(
  f: HessianFunctor; x: Taylor[1]
): (float64, Differential[float64, float64]) =
  let
    second = x.b[1]
    product = proc (dx: float64): float64 {.closure.} = second*dx
  (x.b[0], newDifferential(product, product))

template remixForcePair*(
  f: var CurvatureFunctor; u, g, h: untyped
): untyped {.untyped.} =
  (move(g), h.apply(f.tangent(u)))

template remixSeries(f, call: untyped): untyped {.
  plugin: "../compiler/smoothing"
.}

template remixHigher*(f, call: untyped): untyped {.
  plugin: "../compiler/smoothing"
.}

template apply*[N: static[int]](
  f: var JetFunctor[N]; call: untyped
): untyped {.untyped.} =
  remixSeries(f, call)

template apply*(f: var MixedFunctor; call: untyped): untyped {.untyped.} =
  remixSeries(f, call)

template apply*(f: var CurvatureFunctor; call: untyped): untyped {.untyped.} =
  remixHigher(f, call)

template apply*(f: HessianFunctor; call: untyped): untyped {.untyped.} =
  remixHigher(f, call)
