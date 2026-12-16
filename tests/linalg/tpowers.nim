#[
file: tests/linalg/tpowers.nim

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

## Powers and geodesics of powers.nim, at exponentials u = e^x of algebra
## elements x made from a hash of the site, in packed loops:
## u^(1/2) u^(1/2) = u, u^t = e^(t x), the geodesic from u to v starts at u
## and ends at v, and the tangents agree with central differences along
## directions u y with y in the algebra, and the cotangents with the tangents
## by the adjoint identity.

import std/math
import qremix
import qremix/linalg/powers
import qremix/linalg/exponentials
import qremix/linalg/algebraprojections
import exponentialchecks

proc checkPowers[E; N: static[int]; G](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  name: string;
  allowance, differences: float64
) {.untyped.} =
  type U = TaggedMatrix[E, N, G]
  var
    us = l.newField(U)
    vs = l.newField(U)
    xs = l.newField(TaggedMatrix[E, N, Algebra[G]])
    es = l.newField(Matrix[E, N])
    fs = l.newField(Matrix[E, N])
    ss = l.newField(Matrix[E, N])
    errors = l.newField(Vector[realOf(E), 8])
  within Host:
    var
      u = us.view(WriteDiscard)
      v = vs.view(WriteDiscard)
      x = xs.view(WriteDiscard)
      e = es.view(WriteDiscard)
      f = fs.view(WriteDiscard)
      s = ss.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        a = lieAlgebraProjection(
          direction(Matrix[E, N], site, 0), TaggedMatrix[E, N, G]
        )
        b = lieAlgebraProjection(
          direction(Matrix[E, N], site, 3), TaggedMatrix[E, N, G]
        )
      x[n] = a
      u[n] = exp(a)
      v[n] = exp(b)
      e[n] = general(exp(a))*general(lieAlgebraProjection(
        direction(Matrix[E, N], site, 1), TaggedMatrix[E, N, G]
      ))
      f[n] = direction(Matrix[E, N], site, 4)
      s[n] = direction(Matrix[E, N], site, 2)
  within Accelerator:
    let
      u = us.view(Read)
      v = vs.view(Read)
      x = xs.view(Read)
      e = es.view(Read)
      f = fs.view(Read)
      s = ss.view(Read)
    var r = errors.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let
        t = 0.3
        h = 1e-5
        uu = general(u[n])
        root = general(power(u[n], 0.5))
        squared = norm2(root*root - uu)/norm2(uu)
        scaled = norm2(general(power(u[n], t)) -
                       general(exp(trusted(typeof(x[n]), t*general(x[n])))))
        ends = norm2(general(geodesic(u[n], v[n], 0.0)) - uu) +
               norm2(general(geodesic(u[n], v[n], 1.0)) - general(v[n]))
        dp = powerTangent(u[n], e[n], t)
        fdp = (1.0/(2.0*h))*(power(uu + h*e[n], t) - power(uu - h*e[n], t))
        tangent = norm2(dp - fdp)/norm2(dp)
        cp = powerCotangent(u[n], s[n], t)
        pp = redot(general(s[n]), dp) - redot(cp, general(e[n]))
        cotangent = pp*pp/(norm2(s[n])*norm2(dp))
        dg = geodesicTangent(u[n], v[n], e[n], f[n], t)
        (cu, cv) = geodesicCotangent(u[n], v[n], s[n], t)
        pg = redot(general(s[n]), dg) - redot(cu, general(e[n])) -
             redot(cv, general(f[n]))
        geodesic = pg*pg/(norm2(s[n])*norm2(dg))
      var w = default(Vector[typeof(squared), 8])
      w[0] = squared
      w[1] = scaled
      w[2] = ends
      w[3] = tangent
      w[4] = cotangent
      w[5] = geodesic
      r[n] = w
  var worst = default(array[6, float64])
  within Host:
    let r = errors.view(Read)
    for k in 0..<6:
      worst[k].reduce(max) for n in l.sites(Dense):
        return sqrt(widened(r[n][k]).re)
  let
    tolerance = allowance*roundoff(E)
    names = ["square root", "power", "ends of the geodesic", "tangent",
             "cotangent", "geodesic cotangent"]
  for k in 0..<6:
    let bound = (if k == 3: differences else: tolerance)
    expect(worst[k] <= bound, name & " " & names[k] & ": " & $worst[k])
  print name, ": square root ", worst[0], ", power ", worst[1], ", ends ",
    worst[2], ", tangent ", worst[3], ", cotangent ", worst[4],
    ", geodesic cotangent ", worst[5], "; tolerance ", tolerance,
    ", for differences ", differences

proc run() =
  let l = newLattice([4, 4, 4, 4])
  checkPowers(l, SpecialUnitaryMatrix[D, 2], "SU(2) D", 100.0, 1e-8)
  checkPowers(l, SpecialUnitaryMatrix[D, 3], "SU(3) D", 100.0, 1e-8)
  checkPowers(l, SpecialOrthogonalMatrix[D, 3], "SO(3) D", 100.0, 1e-8)
  checkPowers(l, SymplecticMatrix[D, 4], "Sp(4) D", 100.0, 1e-8)
  require(failures() == 0, "tpowers: some checks failed")
  print "tpowers: every check of powers and geodesics passed"

remix.init()
run()
remix.finalize()
