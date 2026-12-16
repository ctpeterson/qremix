#[
file: tests/smooth/ttypes.nim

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

## Smooth procedures with a typedesc parameter, which is held fixed and
## passed as itself. One sets both rules, reads the type inside its
## cotangent rule and is run through functors directly; three have their
## rules derived from it, with the type given as a type, as a generic
## parameter and as the typedesc parameter itself.
## Tangents, cotangents and finite differences must agree, plain calls must
## give the values that the functors give, and the type must reach the
## procedure: the factor 3 of Thrice is 3/2 that of Twice.

import qremix

import std/assertions
import std/syncio

type
  Scalar = Field[Real[D]]
  Twice = object
    ## The factor 2
  Thrice = object
    ## The factor 3

template factorOf(kind: typedesc[Twice]): float64 = 2.0
template factorOf(kind: typedesc[Thrice]): float64 = 3.0

proc times(a, b: Scalar): Scalar =
  ## a b at every site
  let l = a.lattice
  result = a.newLike()
  within Accelerator:
    let
      x = a.view(Read)
      y = b.view(Read)
    var z = result.view(WriteDiscard)
    parallel for n in l.sites(Packed): z[n] = x[n]*y[n]

proc cubed[K](phi: Scalar; kind: typedesc[K]): Scalar {.untyped, smooth.} =
  ## factorOf(K) phi³ at every site, with both rules written out
  let l = phi.lattice
  var slope = phi.newLike()
  result = phi.newLike()
  within Accelerator:
    let p = phi.view(Read)
    var
      r = result.view(WriteDiscard)
      s = slope.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      r[n] = factorOf(K)*(p[n]*p[n]*p[n])
      s[n] = (3.0*factorOf(K))*(p[n]*p[n])
  tangent = times(slope, phi.tangent)
  cotangent = proc (sigma: Scalar) =
    # The type is read in the rule too: the factor is one
    let g = times(slope, sigma)
    within Accelerator: phi.cotangent += (factorOf(kind)/factorOf(K))*g

proc paired(x: Scalar; c {.fixed.}: Scalar): float64 {.smooth.} =
  ## Σ x c over the sites
  within Accelerator: result = inner(x, c)
  within Accelerator: tangent = inner(x.tangent, c)
  cotangent = proc (sigma: float64) =
    within Accelerator: x.cotangent += sigma*c

proc bare(phi: Scalar; c {.fixed.}: Scalar): float64 {.smooth.} =
  ## Derived: the type given as a type
  result = paired(cubed(phi, Twice), c)

proc passed[K](
  phi: Scalar; c {.fixed.}: Scalar; kind: typedesc[K]
): float64 {.untyped, smooth.} =
  ## Derived: the type given as the generic parameter
  result = paired(cubed(phi, K), c)

proc named[K](
  phi: Scalar; c {.fixed.}: Scalar; kind: typedesc[K]
): float64 {.untyped, smooth.} =
  ## Derived: the type given as the typedesc parameter
  result = paired(cubed(phi, kind), c)

proc moved(phi, t: Scalar; eps: float64): Scalar =
  ## phi + eps t
  result = phi.newLike()
  within Accelerator: result = phi + eps*t

func derivative(values: array[4, float64]; eps: float64): float64 =
  ## From the values at eps, -eps, 2 eps and -2 eps, to fourth order
  (8.0*(values[0] - values[1]) - (values[2] - values[3]))/(12.0*eps)

proc check(name: string; a, b, tolerance: float64) =
  let error = abs(a - b)/max(abs(a), abs(b))
  if remix.worldRank == 0:
    echo name, ": ", a, " and ", b, ", relative difference ", error
  assert error < tolerance, name

proc direct(phi, t, c: Scalar; eps: float64) =
  ## cubed run through functors, with its field result paired with c
  let steps = [eps, -eps, 2.0*eps, -2.0*eps]
  var
    forward = newFunctor(Tangent)
    reverse = newFunctor(Cotangent)
    values = [0.0, 0.0, 0.0, 0.0]
    point, plain, recorded, along, paired = 0.0
  forward.tangent(phi) = duplicate(t)
  let
    (value, slope) = forward.apply cubed(phi, Thrice)
    once = cubed(phi, Thrice)
    kept = reverse.apply cubed(phi, Thrice)
  reverse.seed c
  let gradient {.copy.} = reverse.cotangent(phi)
  within Accelerator:
    point = inner(value, c)
    plain = inner(once, c)
    recorded = inner(kept, c)
    along = inner(slope, c)
    paired = inner(gradient, t)
  for i in 0..<4:
    let shifted = cubed(moved(phi, t, steps[i]), Thrice)
    within Accelerator: values[i] = inner(shifted, c)
  check("cubed, value", point, plain, 1.0e-14)
  check("cubed, recorded value", recorded, plain, 1.0e-14)
  check("cubed, tangent", along, derivative(values, eps), 1.0e-7)
  check("cubed, cotangent", paired, along, 1.0e-12)

proc derived(phi, t, c: Scalar; eps: float64) =
  ## bare, passed and named run through functors
  let steps = [eps, -eps, 2.0*eps, -2.0*eps]
  for which in 0..<3:
    let name = ["bare", "passed", "named"][which]
    var
      forward = newFunctor(Tangent)
      reverse = newFunctor(Cotangent)
      values = [0.0, 0.0, 0.0, 0.0]
      paired = 0.0
    forward.tangent(phi) = duplicate(t)
    let
      (point, slope) =
        if which == 0: forward.apply bare(phi, c)
        elif which == 1: forward.apply passed(phi, c, Thrice)
        else: forward.apply named(phi, c, Thrice)
      plain =
        if which == 0: bare(phi, c)
        elif which == 1: passed(phi, c, Thrice)
        else: named(phi, c, Thrice)
      recorded =
        if which == 0: reverse.apply bare(phi, c)
        elif which == 1: reverse.apply passed(phi, c, Thrice)
        else: reverse.apply named(phi, c, Thrice)
    reverse.seed 1.0
    let gradient {.copy.} = reverse.cotangent(phi)
    within Accelerator: paired = inner(gradient, t)
    for i in 0..<4:
      let shifted = moved(phi, t, steps[i])
      values[i] =
        if which == 0: bare(shifted, c)
        elif which == 1: passed(shifted, c, Thrice)
        else: named(shifted, c, Thrice)
    check(name & ", value", point, plain, 1.0e-14)
    check(name & ", recorded value", recorded, plain, 1.0e-14)
    check(name & ", tangent", slope, derivative(values, eps), 1.0e-7)
    check(name & ", cotangent", paired, slope, 1.0e-12)
  # The type reaches the procedure, as a type and as a generic parameter
  let
    two = bare(phi, c)
    three = passed(phi, c, Thrice)
  check("factor of passed, Thrice", three, 1.5*two, 1.0e-14)
  check("factor of named, Twice", named(phi, c, Twice), two, 1.0e-14)

proc main() =
  let l = newLattice([8, 8, 8, 8])
  var
    rng = l.newRNGField(Philox4x64, 20261212'u64)
    phi = l.newField(Real[D])
    t = l.newField(Real[D])
    c = l.newField(Real[D])
  rng.gaussian(phi)
  rng.gaussian(t)
  rng.gaussian(c)
  direct(phi, t, c, 1.0e-3)
  derived(phi, t, c, 1.0e-3)
  if remix.worldRank == 0:
    echo "ttypes: every derivative through a typedesc parameter agrees"

remix.init()
main()
remix.finalize()
