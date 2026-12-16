#[
file: tests/linalg/tcayley.nim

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

## The Cayley map of cayley.nim on elements of algebras made from a hash of
## the site, in packed loops: cay(x) is unitary, cay⁻¹(cay(x)) = x, the
## tangent agrees with central differences, the cotangent with the tangent
## by Re tr(σ† T(x, e)) = Re tr(C(x, σ)† e), dcay_x(e) cay(x) is the
## tangent, dcay⁻¹ inverts dcay, and the tangent of cay⁻¹ inverts that of
## cay.

import std/math
import qremix
import qremix/linalg/cayley
import qremix/linalg/algebraprojections
import exponentialchecks

proc checkCayley[E; N: static[int]; G](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  name: string;
  allowance, differences: float64
) {.untyped.} =
  type X = TaggedMatrix[E, N, Algebra[G]]
  var
    xs = l.newField(X)
    es = l.newField(Matrix[E, N])
    ss = l.newField(Matrix[E, N])
    errors = l.newField(Vector[realOf(E), 8])
  within Host:
    var
      v = xs.view(WriteDiscard)
      w = es.view(WriteDiscard)
      q = ss.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      v[n] = lieAlgebraProjection(
        direction(Matrix[E, N], site, 0), TaggedMatrix[E, N, G]
      )
      w[n] = direction(Matrix[E, N], site, 1)
      q[n] = direction(Matrix[E, N], site, 2)
  within Accelerator:
    let
      x = xs.view(Read)
      e = es.view(Read)
      s = ss.view(Read)
    var r = errors.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let
        u = cayley(x[n])
        tan = cayleyTangent(x[n], e[n])
        h = 1e-5
        fd = (1.0/(2.0*h))*(general(cayley(general(x[n]) + h*e[n])) -
                            general(cayley(general(x[n]) - h*e[n])))
        c = cayleyCotangent(x[n], s[n])
        unit = norm2(adj(general(u))*general(u) - 1.0)
        inverted = norm2(general(cayleyInverse(u)) - general(x[n]))
        tangent = norm2(tan - fd)/norm2(tan)
        pairs = redot(general(s[n]), tan) - redot(c, general(e[n]))
        cotangent = pairs*pairs/(norm2(s[n])*norm2(tan))
        trivial = norm2(dcay(x[n], e[n])*general(u) - tan)/norm2(tan)
        back = norm2(dcayInverse(x[n], dcay(x[n], e[n])) - e[n])/norm2(e[n])
        undone = norm2(cayleyInverseTangent(u, tan) - e[n])/norm2(e[n])
      var v = default(Vector[typeof(unit), 8])
      v[0] = unit
      v[1] = inverted
      v[2] = tangent
      v[3] = cotangent
      v[4] = trivial
      v[5] = back
      v[6] = undone
      r[n] = v
  var worst = default(array[7, float64])
  within Host:
    let r = errors.view(Read)
    for k in 0..<7:
      worst[k].reduce(max) for n in l.sites(Dense):
        return sqrt(widened(r[n][k]).re)
  let
    tolerance = allowance*roundoff(E)
    names = ["unitary", "inverse", "tangent", "cotangent", "dcay", "dcay⁻¹",
             "tangent of the inverse"]
  for k in 0..<7:
    let bound = (if k == 2: differences else: tolerance)
    expect(worst[k] <= bound, name & " " & names[k] & ": " & $worst[k])
  print name, ": unitary ", worst[0], ", inverse ", worst[1], ", tangent ",
    worst[2], ", cotangent ", worst[3], ", dcay ", worst[4], ", dcay⁻¹ ",
    worst[5], ", inverse tangent ", worst[6], "; tolerance ", tolerance,
    ", for differences ", differences

proc run() =
  let l = newLattice([4, 4, 4, 4])
  checkCayley(l, SpecialUnitaryMatrix[D, 2], "su(2) D", 100.0, 1e-8)
  checkCayley(l, SpecialUnitaryMatrix[D, 3], "su(3) D", 100.0, 1e-8)
  checkCayley(l, UnitaryMatrix[D, 4], "u(4) D", 100.0, 1e-8)
  checkCayley(l, SpecialOrthogonalMatrix[D, 3], "so(3) D", 100.0, 1e-8)
  checkCayley(l, SymplecticMatrix[D, 4], "sp(4) D", 100.0, 1e-8)
  checkCayley(l, SpecialUnitaryMatrix[S, 3], "su(3) S", 100.0, 1e-1)
  require(failures() == 0, "tcayley: some checks failed")
  print "tcayley: every check of the Cayley map passed"

remix.init()
run()
remix.finalize()
