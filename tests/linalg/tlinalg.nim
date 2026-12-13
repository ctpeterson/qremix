#[
file: tests/linalg/tlinalg.nim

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

## qremix/linalg as an application has it, through import qremix alone: the
## example of "Site linear algebra" in docs/qremix.md, and one site
## procedure of every category in one kernel, so that the names it exports
## resolve together with the rest of qremix.

import qremix

type
  SU3 = SpecialUnitaryMatrix[D, 3]
  Groups = Vector[SU3, 4]
  Algebras = Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4]

proc docsExample(lattice: Lattice[RemixLanes]): Field[Groups] =
  ## The example of the docs, as it is written there
  let seed = 20261213'u64
  var
    rng = lattice.newRNGField(Philox4x64, seed)
    u = lattice.newField(Vector[SpecialUnitaryMatrix[D, 3], 4])
    p = lattice.newField(Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4])
  haar(rng, u)                        # a random gauge field
  gaussianAlgebra(rng, p)             # momenta of hybrid Monte Carlo
  let
    v = exp(p)                        # SU(3) on every link
    x = log(v)                        # su(3) on every link
    d = determinant(u)                # Vector[Complex[D], 4] on every site
  require(typeof(v) is Field[Groups], "exp of a field of su(3)")
  require(typeof(x) is Field[Algebras], "log of a field of SU(3)")
  require(typeof(d) is Field[Vector[Complex[D], 4]], "determinant")
  u

proc siteExample(l: Lattice[RemixLanes]; u: Field[Groups]) =
  ## Site procedures of every category in one kernel. Each term is zero but
  ## for rounding.
  var total = 0.0
  within Accelerator:
    let a = u.view(Read)
    total = reduce for n in l.sites(Dense):
      let
        v = a[n][0]
        w = a[n][1]
        x = 0.1*lieAlgebraProjection(general(v*w), SU3)
        one = identity(typeof(general(v)))
        h = hermitianPart(general(v))
        lambda = eigenvalues(h)
      var e = norm2(general(log(exp(x))) - general(x))
      e = e + norm2(general(inverse(v)*v) - one)
      e = e + deviation(power(v, 0.5))*deviation(power(v, 0.5))
      e = e + deviation(cayley(x))*deviation(cayley(x))
      e = e + norm2(general(polar(general(v))) - general(v))
      e = e + norm2(general(lieGroupProjection(general(w), SU3)) -
                    general(w))
      e = e + norm2(general(fromCoordinates(SU3, coordinates(x))) -
                    general(x))
      e = e + norm2(commutator(general(x), general(x)))
      let s = lambda[0] + lambda[1] + lambda[2] - trace(h).re
      e = e + s*s
      return e
  print "tlinalg: the site procedures are off by ", total
  require(total < 1e-18*float64(l.globalSites), "the site procedures")

proc run() =
  let
    l = newLattice([4, 4, 4, 4])
    u = docsExample(l)
  siteExample(l, u)
  print "tlinalg: qremix/linalg resolves and runs as one import"

remix.init()
run()
remix.finalize()
