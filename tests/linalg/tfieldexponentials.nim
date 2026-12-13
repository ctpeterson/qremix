#[
file: tests/linalg/tfieldexponentials.nim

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

## The doors of qremix/linalg/fields on gauge fields of SU(3) and their
## algebra, through functors: F(p) = |log(e^p)|² = |p|² for a field p of
## su(3) on each link, whose gradient is 2p, and H(p) = Σ Re tr e^p, whose
## forward and reverse derivatives must agree with each other and with
## central differences. Their tangents and cotangents are fields of general
## matrices, as tangents of tagged fields are.

import std/math
import qremix
import qremix/linalg/fields
import qremix/linalg/algebraprojections
import exponentialchecks

type
  Algebras = Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4]
  Groups = Vector[SpecialUnitaryMatrix[D, 3], 4]
  Generals = Vector[Matrix[Complex[D], 3], 4]

proc traces[T](u: Field[T]): float64 {.untyped.} =
  ## Σ Re tr of every link
  let l = u.lattice
  within Accelerator:
    let a = u.view(Read)
    result = reduce for n in l.sites(Packed):
      let one = identity(typeof(general(a[n][0])))
      return redot(one, general(a[n][0])) + redot(one, general(a[n][1])) +
        redot(one, general(a[n][2])) + redot(one, general(a[n][3]))

proc squares[T](x: Field[T]): float64 {.untyped.} =
  ## Σ |x|² of every link
  let l = x.lattice
  within Accelerator:
    let a = x.view(Read)
    result = reduce for n in l.sites(Packed):
      return redot(general(a[n][0]), general(a[n][0])) +
        redot(general(a[n][1]), general(a[n][1])) +
        redot(general(a[n][2]), general(a[n][2])) +
        redot(general(a[n][3]), general(a[n][3]))

proc pairing[T, U](x: Field[T]; y: Field[U]): float64 {.untyped.} =
  ## Σ Re tr(x† y) of every link
  let l = x.lattice
  within Accelerator:
    let
      a = x.view(Read)
      b = y.view(Read)
    result = reduce for n in l.sites(Packed):
      return redot(general(a[n][0]), general(b[n][0])) +
        redot(general(a[n][1]), general(b[n][1])) +
        redot(general(a[n][2]), general(b[n][2])) +
        redot(general(a[n][3]), general(b[n][3]))

proc distance2(g: Field[Generals]; p: Field[Algebras]; s: float64): float64 =
  ## Σ |g - s p|² of every link
  let l = p.lattice
  within Accelerator:
    let
      a = g.view(Read)
      b = p.view(Read)
    result = reduce for n in l.sites(Packed):
      let
        d0 = a[n][0] - s*general(b[n][0])
        d1 = a[n][1] - s*general(b[n][1])
        d2 = a[n][2] - s*general(b[n][2])
        d3 = a[n][3] - s*general(b[n][3])
      return redot(d0, d0) + redot(d1, d1) + redot(d2, d2) + redot(d3, d3)

proc asGeneral(x: Field[Algebras]): Field[Generals] =
  ## x as a field of general matrices
  let l = x.lattice
  result = l.newField(Generals)
  within Accelerator:
    let a = x.view(Read)
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      var v = default(Vector[typeof(general(a[n][0])), 4])
      for k in 0..<4: v[k] = general(a[n][k])
      w[n] = v

proc action(u: Field[Groups]): float64 {.smooth.} =
  ## Σ Re tr u
  result = traces(u)
  tangent = traces(u.tangent)
  var one = default(Generals)
  for k in 0..<4: one[k] = identity(Matrix[Complex[D], 3])
  var g = u.lattice.newField(Generals)
  within Accelerator: g.fill(one)
  cotangent = proc (sigma: float64) =
    within Accelerator: u.cotangent += sigma*g

proc size(x: Field[Algebras]): float64 {.smooth.} =
  ## Σ |x|²
  result = squares(x)
  tangent = 2.0*pairing(x, x.tangent)
  let y = asGeneral(x)
  cotangent = proc (sigma: float64) =
    within Accelerator: x.cotangent += (2.0*sigma)*y

proc roundTrip(p: Field[Algebras]): float64 {.smooth.} =
  result = size(log(exp(p)))

proc traced(p: Field[Algebras]): float64 {.smooth.} =
  result = action(exp(p))

proc shifted(p, dp: Field[Algebras]; h: float64): Field[Algebras] =
  ## p + h dp
  let l = p.lattice
  result = l.newField(Algebras)
  within Accelerator:
    let
      a = p.view(Read)
      b = dp.view(Read)
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      var v = a[n]
      for k in 0..<4:
        v[k] = trusted(typeof(a[n][k]), general(a[n][k]) + h*general(b[n][k]))
      w[n] = v

proc algebraField(l: Lattice[RemixLanes]; which: int): Field[Algebras] =
  result = l.newField(Algebras)
  within Host:
    var w = result.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      var v = default(Algebras)
      for k in 0..<4:
        v[k] = lieAlgebraProjection(
          direction(Matrix[Complex[D], 3], 4*site + k, which),
          SpecialUnitaryMatrix[D, 3]
        )
      w[n] = v

proc run() =
  let
    l = newLattice([4, 4, 4, 4])
    p = l.algebraField(0)
    dp = l.algebraField(1)
    h = 1e-5
  var reverse = newCotangentFunctor()
  let value = reverse.run roundTrip(p)
  reverse.seed 1.0
  let gradient = duplicate(reverse.cotangent(p))
  let
    exact = squares(p)
    first = abs(value - exact)/exact
  let gradientError = sqrt(distance2(gradient, p, 2.0)/(4.0*exact))
  expect(first <= 1e-14, "round trip value: " & $first)
  expect(gradientError <= 1e-13, "round trip gradient: " & $gradientError)
  print "round trip: |log(e^p)|² ", value, " and |p|² ", exact,
    ", relative difference ", first, "; gradient against 2p ", gradientError

  var tangent = newTangentFunctor()
  tangent.tangent(p) = asGeneral(dp)
  let (point, along) = tangent.run traced(p)
  var back = newCotangentFunctor()
  discard back.run traced(p)
  back.seed 1.0
  let
    grad = duplicate(back.cotangent(p))
    adjoint = pairing(grad, dp)
  let
    plus = shifted(p, dp, h)
    minus = shifted(p, dp, -h)
    central = (traced(plus) - traced(minus))/(2.0*h)
    agreement = abs(along - adjoint)/abs(along)
    differences = abs(along - central)/abs(along)
  expect(agreement <= 1e-13, "forward and reverse: " & $agreement)
  expect(differences <= 1e-8, "central differences: " & $differences)
  print "Σ Re tr e^p: value ", point, ", forward ", along, ", reverse ",
    adjoint, ", central differences ", central
  require(failures() == 0, "tfieldexponentials: some checks failed")
  print "tfieldexponentials: the doors differentiate as they should"

remix.init()
run()
remix.finalize()
