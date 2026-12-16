#[
file: tests/linalg/tlogarithmscenter.nim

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

## Logarithms of SU(n) near and at its center elements e^(2πij/n), u =
## e^(2πij/n) e^(ε y) for ε from 0 to 2.5 and y of su(n) from a hash of the
## site, where the eigenphases of the principal logarithm add up to 2πk ≠ 0
## or reach -1: e^(log u) = u to a few hundred roundings for every u, in
## packed loops for n = 2 to 6 and 8 in double precision, n = 3 and 4 in
## single and n = 3 in half; and for n = 3 and 4 in double, wherever
## ε ≥ 10⁻², logTangent against central differences of log along u e^(±h d),
## and logCotangent against logTangent by Re tr(σ† T(du)) = Re tr(C(σ)† du),
## to 2000 roundings, as tlogarithms.nim allows the derivatives of logs.

import std/math
import qremix
import qremix/linalg/exponentials
import qremix/linalg/logarithms
import qremix/linalg/algebraprojections
import exponentialchecks

const sizes = [0.0, 1e-12, 1e-8, 1e-4, 1e-2, 0.3, 1.0, 2.5]

func sizeOf(site, n: int): float64 = sizes[(site div n) mod sizes.len]

proc fill[E; N: static[int]](
  l: Lattice[RemixLanes];
  us: var Field[TaggedMatrix[E, N, SpecialUnitary[Fundamental]]]
) {.untyped.} =
  ## u = e^(2πij/n) e^(ε y) at each site
  type
    U = TaggedMatrix[E, N, SpecialUnitary[Fundamental]]
    X = TaggedMatrix[E, N, Algebra[SpecialUnitary[Fundamental]]]
  within Host:
    var u = us.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        angle = 2.0*PI*float64(site mod N)/float64(N)
        y = lieAlgebraProjection(direction(Matrix[E, N], site, 0), U)
        e = exp(trusted(X, sizeOf(site, N)*general(y)))
      u[n] = trusted(U, entry(E, cos(angle), sin(angle))*general(e))

proc checkValues[E; N: static[int]](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, SpecialUnitary[Fundamental]]];
  name: string;
  allowance: float64
) {.untyped.} =
  ## |e^(log u) - u|_F/√n against allowance times the unit roundoff
  type U = TaggedMatrix[E, N, SpecialUnitary[Fundamental]]
  var
    us = l.newField(U)
    backs = l.newField(Matrix[E, N])
  fill(l, us)
  within Accelerator:
    let u = us.view(Read)
    var b = backs.view(WriteDiscard)
    parallel for n in l.sites(Packed): b[n] = general(exp(log(u[n])))
  var worst = 0.0
  within Host:
    let
      u = us.view(Read)
      b = backs.view(Read)
    worst.reduce(max) for n in l.sites(Dense):
      return sqrt(gap(b[n], u[n])/float64(N))
  let tolerance = allowance*roundoff(E)
  expect(worst <= tolerance, name & " e^(log u): " & $worst)
  print name, ": e^(log u) - u ", worst, " (per unit norm); tolerance ",
    tolerance

proc checkDerivatives[E; N: static[int]](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, SpecialUnitary[Fundamental]]];
  name: string;
  allowance, differences: float64
) {.untyped.} =
  ## logTangent against central differences relative to its norm, and
  ## logCotangent against logTangent relative to |σ| |T|, where ε ≥ 10⁻²
  type
    U = TaggedMatrix[E, N, SpecialUnitary[Fundamental]]
    X = TaggedMatrix[E, N, Algebra[SpecialUnitary[Fundamental]]]
  var
    us = l.newField(U)
    ds = l.newField(X)
    ss = l.newField(Matrix[E, N])
    ts = l.newField(Matrix[E, N])
    fs = l.newField(Matrix[E, N])
    cs = l.newField(Matrix[E, N])
  fill(l, us)
  within Host:
    var
      d = ds.view(WriteDiscard)
      s = ss.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      d[n] = lieAlgebraProjection(direction(Matrix[E, N], site, 1), U)
      s[n] = direction(Matrix[E, N], site, 2)
  within Accelerator:
    let
      u = us.view(Read)
      d = ds.view(Read)
      s = ss.view(Read)
    var
      t = ts.view(WriteDiscard)
      f = fs.view(WriteDiscard)
      c = cs.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let
        h = 1e-6
        step = general(exp(trusted(X, h*general(d[n]))))
        back = general(exp(trusted(X, (-h)*general(d[n]))))
        up = general(log(trusted(U, general(u[n])*step)))
        down = general(log(trusted(U, general(u[n])*back)))
      t[n] = logTangent(u[n], general(u[n])*general(d[n]))
      f[n] = (0.5/h)*(up - down)
      c[n] = logCotangent(u[n], s[n])
  var worst = [0.0, 0.0]
  within Host:
    let
      u = us.view(Read)
      d = ds.view(Read)
      s = ss.view(Read)
      t = ts.view(Read)
      f = fs.view(Read)
      c = cs.view(Read)
    worst[0].reduce(max) for n in l.sites(Dense):
      if sizeOf(l.globalLinear(n, UnsetParity), N) < 1e-2: return 0.0
      return sqrt(gap(t[n], f[n])/pairing(f[n], f[n]))
    worst[1].reduce(max) for n in l.sites(Dense):
      if sizeOf(l.globalLinear(n, UnsetParity), N) < 1e-2: return 0.0
      let
        du = general(u[n])*general(d[n])
        left = pairing(s[n], t[n])
        right = pairing(c[n], du)
      return abs(left - right)/sqrt(pairing(s[n], s[n])*pairing(t[n], t[n]))
  expect(worst[0] <= differences, name & " logTangent: " & $worst[0])
  expect(worst[1] <= allowance*roundoff(E),
         name & " logCotangent: " & $worst[1])
  print name, ": logTangent ", worst[0], " against differences ",
    differences, ", logCotangent ", worst[1], "; tolerance ",
    allowance*roundoff(E)

proc run() =
  let l = newLattice([4, 4, 4, 4])
  checkValues(l, SpecialUnitaryMatrix[D, 2], "SU(2) D", 100.0)
  checkValues(l, SpecialUnitaryMatrix[D, 3], "SU(3) D", 100.0)
  checkValues(l, SpecialUnitaryMatrix[D, 4], "SU(4) D", 100.0)
  checkValues(l, SpecialUnitaryMatrix[D, 5], "SU(5) D", 100.0)
  checkValues(l, SpecialUnitaryMatrix[D, 6], "SU(6) D", 100.0)
  when 8 <= largestGeneralExp:
    checkValues(l, SpecialUnitaryMatrix[D, 8], "SU(8) D", 100.0)
  checkValues(l, SpecialUnitaryMatrix[S, 3], "SU(3) S", 100.0)
  checkValues(l, SpecialUnitaryMatrix[S, 4], "SU(4) S", 100.0)
  checkValues(l, SpecialUnitaryMatrix[H, 3], "SU(3) H", 100.0)
  checkDerivatives(l, SpecialUnitaryMatrix[D, 3], "SU(3) D", 2000.0, 1e-6)
  checkDerivatives(l, SpecialUnitaryMatrix[D, 4], "SU(4) D", 2000.0, 1e-6)
  require(failures() == 0, "tlogarithmscenter: some checks failed")
  print "tlogarithmscenter: every logarithm near the center checks"

remix.init()
run()
remix.finalize()
