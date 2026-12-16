#[
file: tests/smooth/tsmooth.nim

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

## Smooth procedures on a real scalar field: one with both rules written out,
## and one whose rules are derived from it and from arithmetic. Tangents,
## cotangents and finite differences must agree.

import qremix

import std/assertions
import std/syncio

type Scalar = Field[Real[D]]

proc action(phi: Scalar; coupling {.fixed.}: float64): float64 {.smooth.} =
  ## The sum over sites of phi²/2 + coupling phi⁴
  let l = phi.lattice
  var force = phi.newLike()
  within Accelerator:
    let p = phi.view(Read)
    var f = force.view(WriteDiscard)

    result.reduce for n in l.sites(Packed):
      let square = p[n]*p[n]
      f[n] = p[n] + 4.0*coupling*square*p[n]
      return 0.5*square + coupling*square*square
  within Accelerator: tangent = innerProduct(force, phi.tangent)
  cotangent = proc (sigma: float64) =
    within Accelerator: phi.cotangent += sigma*force

proc energy(phi: Scalar; coupling {.fixed.}: float64): float64 {.smooth.} =
  ## S²/(1 + S) for the action S. Its rules are derived.
  let s = action(phi, coupling)
  result = s*s/(1.0 + s)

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

proc main() =
  let
    l = newLattice([8, 8, 8, 8])
    coupling = 0.1
    eps = 1.0e-3
    steps = [eps, -eps, 2.0*eps, -2.0*eps]
  var
    rng = l.newRNGField(Philox4x64, 20261211'u64)
    phi = l.newField(Real[D])
    t = l.newField(Real[D])
  rng.gaussian(phi)
  rng.gaussian(t)

  # The forward and reverse rules of each procedure, against each other and
  # against finite differences along t.
  for derived in [false, true]:
    let name = if derived: "energy" else: "action"
    var
      forward = newFunctor(Tangent)
      reverse = newFunctor(Cotangent)
      values = [0.0, 0.0, 0.0, 0.0]
      paired = 0.0
    forward.tangent(phi) = duplicate(t)
    let
      (point, slope) =
        if derived: forward.apply energy(phi, coupling)
        else: forward.apply action(phi, coupling)
      plain = if derived: energy(phi, coupling) else: action(phi, coupling)
      recorded =
        if derived: reverse.apply energy(phi, coupling)
        else: reverse.apply action(phi, coupling)
    reverse.seed 1.0
    let gradient {.copy.} = reverse.cotangent(phi)
    within Accelerator: paired = inner(gradient, t)
    for i in 0..<4:
      let shifted = moved(phi, t, steps[i])
      values[i] =
        if derived: energy(shifted, coupling) else: action(shifted, coupling)
    check(name & ", value", point, plain, 1.0e-14)
    check(name & ", recorded value", recorded, plain, 1.0e-14)
    check(name & ", tangent", slope, derivative(values, eps), 1.0e-7)
    check(name & ", cotangent", paired, slope, 1.0e-12)

remix.init()
main()
remix.finalize()
