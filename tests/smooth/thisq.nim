#[
file: tests/smooth/thisq.nim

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

## Smooth procedures on one example: a pseudofermion on links with HISQ
## smearing, without its Naik term, and the Lüscher–Weisz gauge action. The
## tangents that functors carry forward, the cotangents that they carry back
## and finite differences must agree.

import qremix
import hisq

import std/assertions
import std/syncio

proc randomLinks[R](
  rng: var Field[R];
  l: Lattice[RemixLanes];
  scale: float64
): Gauge {.untyped.} =
  ## exp(scale X) on each link, for random X in the algebra
  var x = newGauge(l)
  rng.gaussian(x)
  result = newGauge(l)
  within Accelerator:
    let a = x.view(Read)
    var z = result.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = exponential(scale*algebra(a[n][mu]))

proc randomAlgebra[R](
  rng: var Field[R];
  l: Lattice[RemixLanes]
): Gauge {.untyped.} =
  var x = newGauge(l)
  rng.gaussian(x)
  result = newGauge(l)
  within Accelerator:
    let a = x.view(Read)
    var z = result.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = algebra(a[n][mu])

proc turned(x, u: Gauge; eps: float64): Gauge =
  ## exp(eps x) u
  let l = u.lattice
  result = newGauge(l)
  within Accelerator:
    let
      a = x.view(Read)
      b = u.view(Read)
    var z = result.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = exponential(eps*a[n][mu])*b[n][mu]

proc times(x, u: Gauge): Gauge =
  ## x u, the tangent of exp(eps x) u at eps = 0
  let l = u.lattice
  result = newGauge(l)
  within Accelerator:
    let
      a = x.view(Read)
      b = u.view(Read)
    var z = result.view(WriteDiscard)

    parallel for n in l.sites(Packed):
      for mu in 0..<4: z[n][mu] = a[n][mu]*b[n][mu]

proc distance(a, b: Gauge): float64 =
  ## |a - b|² over |b|²
  var d = newGauge(a.lattice)
  within Accelerator:
    d = a - b
    result = norm2(d)/norm2(b)

proc unitarity(w: Gauge): float64 =
  ## |w† w - 1|² summed over links
  let l = w.lattice
  within Accelerator:
    let a = w.view(Read)
    result.reduce for n in l.sites(Packed):
      var total = 0.0*redot(a[n][0], a[n][0])
      for mu in 0..<4:
        let
          x = adj(a[n][mu])*a[n][mu]
          d = x - (0.0*trace(x) + makeComplex[D](1))
        total = total + redot(d, d)
      return total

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
    s = newStencils(l)
    eps = 1.0e-3
    steps = [eps, -eps, 2.0*eps, -2.0*eps]
    beta = 5.6
    mass = 0.5
  var rng = l.newRNGField(Philox4x64, 20261211'u64)

  # Unit links stay unit links.
  var unit = randomLinks(rng, l, 0.0)
  assert distance(hisq(unit, s.staples), unit) < 1.0e-28

  var
    u = randomLinks(rng, l, 0.5)
    t = newGauge(l)
    sigma = newGauge(l)
  rng.gaussian(t)
  rng.gaussian(sigma)

  # Re⟨sigma, J t⟩ = Re⟨J† sigma, t⟩ for the Jacobian J of each smearing.
  block:
    var
      forward = newTangentFunctor()
      reverse = newCotangentFunctor()
      a, b = 0.0
    forward.tangent(u) = duplicate(t)
    let (point, along) = forward.run fat7(u, First, s.staples)
    discard reverse.run fat7(u, First, s.staples)
    reverse.seed sigma
    within Accelerator:
      a = innerProduct(sigma, along).re
      b = innerProduct(reverse.cotangent(u), t).re
    check("fat-7, first level", a, b, 1.0e-10)
    assert distance(point, fat7(u, First, s.staples)) == 0.0

  block:
    var
      forward = newTangentFunctor()
      reverse = newCotangentFunctor()
      a, b = 0.0
    forward.tangent(u) = duplicate(t)
    let (point, along) = forward.run fat7(u, Second, s.staples)
    discard reverse.run fat7(u, Second, s.staples)
    reverse.seed sigma
    within Accelerator:
      a = innerProduct(sigma, along).re
      b = innerProduct(reverse.cotangent(u), t).re
    check("fat-7, second level", a, b, 1.0e-10)
    assert distance(point, fat7(u, Second, s.staples)) == 0.0

  block:
    let v = fat7(u, First, s.staples)
    var
      forward = newTangentFunctor()
      reverse = newCotangentFunctor()
      a, b = 0.0
    assert unitarity(unitarize(v)) < 1.0e-24
    forward.tangent(v) = duplicate(t)
    let (point, along) = forward.run unitarize(v)
    discard reverse.run unitarize(v)
    reverse.seed sigma
    within Accelerator:
      a = innerProduct(sigma, along).re
      b = innerProduct(reverse.cotangent(v), t).re
    check("unitarization", a, b, 1.0e-10)
    assert distance(point, unitarize(v)) == 0.0

  block:
    var
      forward = newTangentFunctor()
      reverse = newCotangentFunctor()
      a, b = 0.0
    forward.tangent(u) = duplicate(t)
    let (point, along) = forward.run hisq(u, s.staples)
    discard reverse.run hisq(u, s.staples)
    reverse.seed sigma
    within Accelerator:
      a = innerProduct(sigma, along).re
      b = innerProduct(reverse.cotangent(u), t).re
    check("HISQ smearing", a, b, 1.0e-10)
    assert distance(point, hisq(u, s.staples)) == 0.0

  # Along U -> exp(eps X) U, the derivative is Re⟨G, X U⟩ for the cotangent
  # G of U.
  let
    x = rng.randomAlgebra(l)
    xu = times(x, u)
  block:
    var
      forward = newTangentFunctor()
      values = [0.0, 0.0, 0.0, 0.0]
    forward.tangent(u) = duplicate(xu)
    let (action, slope) = forward.run luscherWeisz(u, beta, s.rectangles)
    for i in 0..<4:
      values[i] = luscherWeisz(turned(x, u, steps[i]), beta, s.rectangles)
    check("gauge action", slope, derivative(values, eps), 1.0e-7)
    check("gauge action, value", action, luscherWeisz(u, beta, s.rectangles),
          1.0e-14)

  var
    p = rng.randomAlgebra(l)
    phi = l.newField(Color)
  rng.gaussian(phi)
  block:
    var
      reverse = newCotangentFunctor()
      slope = 0.0
      values = [0.0, 0.0, 0.0, 0.0]
    let energy = reverse.run hamiltonian(u, p, phi, beta, mass, s)
    reverse.seed 1.0
    within Accelerator: slope = innerProduct(reverse.cotangent(u), xu).re
    for i in 0..<4:
      values[i] = hamiltonian(turned(x, u, steps[i]), p, phi, beta, mass, s)
    check("hamiltonian", slope, derivative(values, eps), 1.0e-6)
    check("hamiltonian, value", energy,
          hamiltonian(u, p, phi, beta, mass, s), 1.0e-12)

remix.init()
main()
remix.finalize()
