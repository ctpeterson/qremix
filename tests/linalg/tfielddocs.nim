#[
file: tests/linalg/tfielddocs.nim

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

## The examples in the doc comments of the doors from whole fields to the
## site algorithms (fields.nim, sitewise.nim and field*.nim), as written
## there, after the fields that they name: they compile, run, and give the
## types that their comments name.

import std/math
import qremix
import qremix/linalg/fields
import qremix/linalg/exponentials
import fieldchecks

type
  Algebras = Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4]
  Groups = Vector[SpecialUnitaryMatrix[D, 3], 4]
  Generals = Vector[Matrix[Complex[D], 3], 4]
  SU3 = SpecialUnitaryMatrix[D, 3]

template expectType(x: untyped; t: typedesc; name: string) =
  expect(typeof(x) is t, name & ": not of the type that its comment names")

proc traces[T](u: Field[T]): float64 {.untyped.} =
  ## Σ Re tr of every link
  let l = u.lattice
  within Accelerator:
    let a = u.view(Read)
    result.reduce for n in l.sites(Packed):
      let one = identity(typeof(general(a[n][0])))
      return redot(one, general(a[n][0])) + redot(one, general(a[n][1])) +
        redot(one, general(a[n][2])) + redot(one, general(a[n][3]))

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

proc fieldsExample(l: Lattice[RemixLanes]) =
  ## fields.nim
  let p = algebras(l, SU3, 0)
  let u = exp(p)                          # p a field of su(3) on each link
  var reverse = newFunctor(Cotangent)
  discard reverse.apply action(exp(p))
  expectType(u, Field[Groups], "fields.nim u")

# sitewise.nim
proc asGeneral*[E; N, K: static[int]; G](
  x: Field[Vector[TaggedMatrix[E, N, G], K]]
): Field[Vector[Matrix[E, N], K]] {.untyped.} =
  result = fieldLike(x, Vector[Matrix[E, N], K])
  eachLink(result, x, general, K)       # result[n][k] = general(x[n][k])

proc sitewiseExample(l: Lattice[RemixLanes]) =
  ## sitewise.nim
  let
    u = groups(l, SU3, 0, 0.5)
    g = asGeneral(u)
  expectType(g, Field[Generals], "sitewise.nim asGeneral")
  expect(distance(g, generalOf(u)) == 0.0, "sitewise.nim asGeneral(u) is u")

proc exponentialsExample(l: Lattice[RemixLanes]) =
  ## fieldexponentials.nim
  let
    lattice = l
    dp = generals(l, Matrix[Complex[D], 3], 1)
    sigma = generals(l, Matrix[Complex[D], 3], 2)
  var p = lattice.newField(Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4])
  p = algebras(l, SU3, 0)
  let
    u = exp(p)                 # Field[Vector[SpecialUnitaryMatrix[D, 3], 4]]
    du = expTangent(p, dp)     # fields of general matrices
    g = expCotangent(p, sigma)
  expectType(u, Field[Vector[SpecialUnitaryMatrix[D, 3], 4]],
             "fieldexponentials.nim u")
  expectType(du, Field[Generals], "fieldexponentials.nim du")
  expectType(g, Field[Generals], "fieldexponentials.nim g")

proc logarithmsExample(l: Lattice[RemixLanes]) =
  ## fieldlogarithms.nim
  let
    u = groups(l, SU3, 0, 0.5)
    du = generals(l, Matrix[Complex[D], 3], 1)
    sigma = generals(l, Matrix[Complex[D], 3], 2)
  let
    p = log(u)    # Field[Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4]]
    dp = logTangent(u, du)          # fields of general matrices
    g = logCotangent(u, sigma)
  expectType(p, Field[Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4]],
             "fieldlogarithms.nim p")
  expectType(dp, Field[Generals], "fieldlogarithms.nim dp")
  expectType(g, Field[Generals], "fieldlogarithms.nim g")

proc cayleyExample(l: Lattice[RemixLanes]) =
  ## fieldcayley.nim
  let
    p = algebras(l, UnitaryMatrix[D, 3], 0)
    dp = generals(l, Matrix[Complex[D], 3], 1)
  let
    u = cayley(p)               # Field[Vector[UnitaryMatrix[D, 3], 4]]
    q = cayleyInverse(u)        # Field[Vector[UnitaryAlgebraMatrix[D, 3], 4]]
    du = cayleyTangent(p, dp)   # fields of general matrices
  expectType(u, Field[Vector[UnitaryMatrix[D, 3], 4]], "fieldcayley.nim u")
  expectType(q, Field[Vector[UnitaryAlgebraMatrix[D, 3], 4]],
             "fieldcayley.nim q")
  expectType(du, Field[Generals], "fieldcayley.nim du")

proc powersExample(l: Lattice[RemixLanes]) =
  ## fieldpowers.nim
  let
    u = groups(l, SU3, 0, 0.5)
    v = groups(l, SU3, 1, 0.5)
    sigma = generals(l, Matrix[Complex[D], 3], 2)
  let
    w = power(u, 0.5)            # u^(1/2) on every link, in u's group
    g = geodesic(u, v, 0.25)     # u (u† v)^(1/4)
    (cu, cv) = geodesicCotangent(u, v, sigma, 0.25)
  expectType(w, Field[Groups], "fieldpowers.nim w")
  expectType(g, Field[Groups], "fieldpowers.nim g")
  expectType(cu, Field[Generals], "fieldpowers.nim cu")
  expectType(cv, Field[Generals], "fieldpowers.nim cv")

proc algebrasExample(l: Lattice[RemixLanes]) =
  ## fieldalgebras.nim
  let
    seed = 20261213'u64
    g = generals(l, Matrix[Complex[D], 3], 0)
  var
    rng = l.newRNGField(Philox4x64, seed)
    u = l.newField(Vector[SpecialUnitaryMatrix[D, 3], 4])
    p = l.newField(Vector[SpecialUnitaryAlgebraMatrix[D, 3], 4])
  haar(rng, u)                  # a random gauge field
  gaussianAlgebra(rng, p)       # momenta of hybrid Monte Carlo
  let
    f = lieAlgebraProjection(g, SpecialUnitaryMatrix[D, 3]) # g of general
    c = coordinates(p)          # Vector[Vector[Real[D], 8], 4] on each site
    a = adjointAction(u)        # Vector[Matrix[Real[D], 8], 4]
    v = representation(u, SpecialUnitaryMatrixIn[D, 8, Adjoint])
  expectType(f, Field[Algebras], "fieldalgebras.nim f")
  expectType(c, Field[Vector[Vector[Real[D], 8], 4]], "fieldalgebras.nim c")
  expectType(a, Field[Vector[Matrix[Real[D], 8], 4]], "fieldalgebras.nim a")
  expectType(v, Field[Vector[SpecialUnitaryMatrixIn[D, 8, Adjoint], 4]],
             "fieldalgebras.nim v")
  let
    cs = coordinatesOf(p, Dimension[8], Real[D])
    ads = adjointActionOf(u, Dimension[8], Real[D])
  expectType(cs, Field[Vector[Vector[Real[D], 8], 4]],
             "fieldalgebras.nim coordinatesOf")
  expectType(ads, Field[Vector[Matrix[Real[D], 8], 4]],
             "fieldalgebras.nim adjointActionOf")

proc decompositionsExample(l: Lattice[RemixLanes]) =
  ## fielddecompositions.nim
  var
    v = l.newField(Matrix[Complex[D], 3])
    h = l.newField(Matrix[Complex[D], 3])
  within Host:
    var
      a = v.view(WriteDiscard)
      b = h.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        m = direction(Matrix[Complex[D], 3], site, 0)
      a[n] = identity(Matrix[Complex[D], 3]) + 0.5*m
      b[n] = adj(m)*m + identity(Matrix[Complex[D], 3])
  let
    w = polar(v)                           # the unitary factor of v
    u = lieGroupProjection(v, SpecialUnitaryMatrix[D, 3])
    q = hermitianInverseSqrt(h)            # h^(-1/2) at every site
    e = eigenvalues(h)                     # Field[Vector[Real[D], 3]]
    d = determinant(v)                     # Field[Complex[D]]
  expectType(u, Field[SpecialUnitaryMatrix[D, 3]],
             "fielddecompositions.nim u")
  expectType(e, Field[Vector[Real[D], 3]], "fielddecompositions.nim e")
  expectType(d, Field[Complex[D]], "fielddecompositions.nim d")
  discard w
  discard q

proc run() =
  let l = newLattice([4, 4, 4, 4])
  fieldsExample(l)
  sitewiseExample(l)
  exponentialsExample(l)
  logarithmsExample(l)
  cayleyExample(l)
  powersExample(l)
  algebrasExample(l)
  decompositionsExample(l)
  require(failures() == 0, "tfielddocs: some examples failed")
  print "tfielddocs: every example of the doors runs"

remix.init()
run()
remix.finalize()
