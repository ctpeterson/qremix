#[
file: tests/linalg/tnorms.nim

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

## Matrix norms, inner products, the norms of algebra elements and the
## invariant distances of group elements from the identity, for N = 1, 2, 3,
## 4 and 8 in double and single precision, in Packed and Dense loops:
## against numpy, the closed forms against the eigenphases, and the inner
## product of algebras against their coordinates.

import qremix
import qremix/linalg/basics
import qremix/linalg/eigensystems
import qremix/linalg/algebrabases
import qremix/linalg/algebraprojections
import qremix/linalg/groupprojections
import qremix/linalg/norms
import decompositioncases
import decompositionchecks

import std/math

type
  MatrixNormsCheck = object
  InnerProductCheck = object
  GroupNormCheck[U, G] = object
    ## norm2 of a matrix of the group G, with numbers like U, against numpy
    ## and against twice the sum of the squares of its eigenphases
  AlgebraCheck[U, G] = object

# maxNorm, oneNorm, infinityNorm, operatorNorm and norm against numpy,
# relative to each; for real matrices, against their entries and the
# singular values of the matrix as a complex one

func realNorms[E; N: static[int]](x: Matrix[E, N]): array[5, float64] {.
  untyped
.} =
  ## The max, 1-, ∞-, 2- and Frobenius norms of a real x
  let a = widenedMatrix(x)
  var frobenius = 0.0
  result = default(array[5, float64])
  for i in 0..<N:
    var row, column = 0.0
    for j in 0..<N:
      result[0] = max(result[0], abs(a[i, j].re))
      row += abs(a[i, j].re)
      column += abs(a[j, i].re)
      frobenius += a[i, j].re*a[i, j].re
    result[1] = max(result[1], column)
    result[2] = max(result[2], row)
  result[3] = singularValues(a)[0].toDouble
  result[4] = sqrt(frobenius)

func apply[T; N: static[int]](
  f: typedesc[MatrixNormsCheck];
  x: Matrix[T, N]
): Vector[T, 5] {.untyped, acceleratorInline.} =
  result = default(Vector[T, 5])
  result[0] = element(T, maxNorm(x))
  result[1] = element(T, oneNorm(x))
  result[2] = element(T, infinityNorm(x))
  result[3] = element(T, operatorNorm(x))
  result[4] = element(T, norm(x))

func errorOf[E; N: static[int]](
  f: typedesc[MatrixNormsCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, 5]
): float64 {.untyped.} =
  # The Frobenius norm of tensors squares, so it needs the square in range
  if skipped(E, N, site, 2): return 0.0
  var reference = default(array[5, float64])
  when isComplexType(E): reference = row(casesNorms(Size[N]), site)
  else: reference = realNorms(x)
  result = 0.0
  for i in 0..<5:
    let r = reference[i]
    if r > 0.0: result = max(result, abs(widened(y[i]).re - r)/r)
    else: result = max(result, abs(widened(y[i]).re))

# innerProduct of general matrices is tr(a† b); for vectors, dot

func apply[T; N: static[int]](
  f: typedesc[InnerProductCheck];
  x: Matrix[T, N]
): Vector[T, 3] {.untyped, acceleratorInline.} =
  let d = direction(Matrix[T, N], 0, 1)
  result = default(Vector[T, 3])
  result[0] = innerProduct(x, d)
  result[1] = innerProduct(column(x, 0), column(d, 0))
  result[2] = element(T, norm2(x))

func errorOf[E; N: static[int]](
  f: typedesc[InnerProductCheck];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, 3]
): float64 {.untyped.} =
  if skipped(E, N, site, 2): return 0.0
  let
    a = widenedMatrix(x)
    d = widenedMatrix(direction(Matrix[E, N], 0, 1))
    size = max(matrixSize(a), 1e-300)
  var
    whole = makeComplex[D](0, 0)
    first = makeComplex[D](0, 0)
  for i in 0..<N:
    first = first + conj(a[i, 0])*d[i, 0]
    for j in 0..<N: whole = whole + conj(a[i, j])*d[i, j]
  max(max(sqrt(norm2(widened(y[0]) - whole).toDouble)/
            (size*matrixSize(d)),
          sqrt(norm2(widened(y[1]) - first).toDouble)/
            (size*matrixSize(d))),
      abs(widened(y[2]).re - size*size)/(size*size))

# lieNorm2 of a group element: against numpy for U(N), SU(N) and SO(N), and
# against 2 Σ θ² from eigenphases for every group, which checks the closed
# forms of U(1), SU(2), Sp(2), SO(2) and SO(3); absolute, since both are
# of order N π²

func apply[T; N: static[int]; U, G](
  f: typedesc[GroupNormCheck[U, G]];
  x: Matrix[T, N]
): Vector[T, 1] {.untyped, acceleratorInline.} =
  let u = trusted(TaggedMatrix[U, N, G], numbersLike(x, laneType(U)))
  result = default(Vector[T, 1])
  result[0] = element(T, lieNorm2(u))

func eigenphaseNorm[N: static[int]; G](
  u: Matrix[Complex[D], N];
  group: typedesc[G]
): float64 {.untyped.} =
  ## 2 Σ θ², with the phases of SU(N) moved by 2π to add to zero
  let theta = eigenphases(u)
  var t = default(array[N, float64])
  var total = 0.0
  for i in 0..<N:
    t[i] = theta[i].toDouble
    total += t[i]
  when groupKind(G) == SpecialUnitaryGroup:
    let m = int(round(total/(2.0*PI)))
    if m > 0:
      for i in N - m..<N: t[i] -= 2.0*PI
    elif m < 0:
      for i in 0..<(-m): t[i] += 2.0*PI
  result = 0.0
  for i in 0..<N: result += 2.0*t[i]*t[i]

func errorOf[E; N: static[int]; U, G](
  f: typedesc[GroupNormCheck[U, G]];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, 1]
): float64 {.untyped.} =
  if not finite(x): return 0.0
  let
    value = widened(y[0]).re
    phases = eigenphaseNorm(widenedMatrix(x), G)
  result = abs(value - phases)
  when groupKind(G) == UnitaryGroup:
    result = max(result, abs(value - row(casesGroupNorms(Size[N]), site)[0]))
  elif groupKind(G) == SpecialUnitaryGroup:
    result = max(result, abs(value - row(casesGroupNorms(Size[N]), site)[1]))
  elif groupKind(G) == SpecialOrthogonalGroup:
    result = max(result, abs(value - row(casesGroupNorms(Size[N]), site)[2]))
  result = result/float64(N)

# The inner product of two algebra elements against the dot product of
# their coordinates, lieNorm2 against the inner product, and the Frobenius
# norm2, which algebra elements keep, at half of lieNorm2 in the
# fundamental representation, relative to the sizes

func apply[T; N: static[int]; U, G](
  f: typedesc[AlgebraCheck[U, G]];
  x: Matrix[T, N]
): Vector[T, 4] {.untyped, acceleratorInline.} =
  let
    a = lieAlgebraProjection(x, TaggedMatrix[U, N, G])
    b = lieAlgebraProjection(
      direction(Matrix[T, N], 0, 2), TaggedMatrix[U, N, G]
    )
    ca = coordinates(a)
    cb = coordinates(b)
  var
    cross = ca[0]*cb[0]
    own = ca[0]*ca[0]
  for i in 1..<ca.data.len:
    cross = cross + ca[i]*cb[i]
    own = own + ca[i]*ca[i]
  result = default(Vector[T, 4])
  result[0] = element(T, lieInnerProduct(a, b))
  result[1] = element(T, cross)
  result[2] = element(T, lieNorm2(a) - own)
  result[3] = element(T, 2.0*norm2(a) - own)

func errorOf[E; N: static[int]; U, G](
  f: typedesc[AlgebraCheck[U, G]];
  site: int;
  x: Matrix[E, N];
  y: Vector[E, 4]
): float64 {.untyped.} =
  if skipped(E, N, site, 2): return 0.0
  let size = max(largest(N, site), 1e-300)
  (abs(widened(y[0]).re - widened(y[1]).re) +
   (abs(widened(y[2]).re) + abs(widened(y[3]).re))/size)/size

proc checkNorms[E; N: static[int]](l: Lattice[RemixLanes]; name: string) {.
  untyped
.} =
  let
    eps = roundoff(E)
    x = fillCases(l, Matrix[E, N], GeneralCases)
    n = float64(N)
  print name
  report("maxNorm, oneNorm, infinityNorm, operatorNorm, norm",
         checkSites(l, x, MatrixNormsCheck, Vector[E, 5]), 16.0*n*eps)
  report("innerProduct", checkSites(l, x, InnerProductCheck, Vector[E, 3]),
         16.0*n*eps)

proc checkGroupNorm[E; N: static[int]; U; K: static[int]; G](
  l: Lattice[RemixLanes];
  input: typedesc[Matrix[E, N]];
  target: typedesc[TaggedMatrix[U, K, G]];
  kind: CaseKind;
  name: string
) {.untyped.} =
  let x = fillCases(l, Matrix[E, N], kind)
  report(name, checkSites(l, x, GroupNormCheck[U, G], Vector[E, 1]),
         64.0*float64(N)*roundoff(E))

proc checkAlgebra[E; N: static[int]; U; K: static[int]; G](
  l: Lattice[RemixLanes];
  input: typedesc[Matrix[E, N]];
  target: typedesc[TaggedMatrix[U, K, G]];
  name: string
) {.untyped.} =
  let x = fillCases(l, Matrix[E, N], GeneralCases)
  report(name, checkSites(l, x, AlgebraCheck[U, G], Vector[E, 4]),
         16.0*float64(N)*roundoff(E))

proc run() =
  let l = newLattice([4, 4, 4, 4])

  checkNorms[Complex[D], 1](l, "Complex[D], N = 1")
  checkNorms[Complex[D], 2](l, "Complex[D], N = 2")
  checkNorms[Complex[D], 3](l, "Complex[D], N = 3")
  checkNorms[Complex[D], 4](l, "Complex[D], N = 4")
  checkNorms[Complex[D], 8](l, "Complex[D], N = 8")
  checkNorms[Complex[S], 3](l, "Complex[S], N = 3")
  checkNorms[Real[D], 3](l, "Real[D], N = 3")
  print "lieNorm2 of group elements"
  checkGroupNorm(l, Matrix[Complex[D], 1], UnitaryMatrix[D, 1], UnitaryCases,
                 "U(1), D")
  checkGroupNorm(l, Matrix[Complex[D], 3], UnitaryMatrix[D, 3], UnitaryCases,
                 "U(3), D")
  checkGroupNorm(l, Matrix[Complex[D], 2], SpecialUnitaryMatrix[D, 2],
                 SpecialUnitaryCases, "SU(2), D")
  checkGroupNorm(l, Matrix[Complex[D], 3], SpecialUnitaryMatrix[D, 3],
                 SpecialUnitaryCases, "SU(3), D")
  checkGroupNorm(l, Matrix[Complex[D], 4], SpecialUnitaryMatrix[D, 4],
                 SpecialUnitaryCases, "SU(4), D")
  checkGroupNorm(l, Matrix[Complex[D], 8], SpecialUnitaryMatrix[D, 8],
                 SpecialUnitaryCases, "SU(8), D")
  checkGroupNorm(l, Matrix[Complex[D], 2], SymplecticMatrix[D, 2],
                 SymplecticCases, "Sp(2), D")
  checkGroupNorm(l, Matrix[Complex[D], 4], SymplecticMatrix[D, 4],
                 SymplecticCases, "Sp(4), D")
  checkGroupNorm(l, Matrix[Real[D], 2], SpecialOrthogonalMatrix[D, 2],
                 RotationCases, "SO(2), D")
  checkGroupNorm(l, Matrix[Real[D], 3], SpecialOrthogonalMatrix[D, 3],
                 RotationCases, "SO(3), D")
  checkGroupNorm(l, Matrix[Real[D], 4], SpecialOrthogonalMatrix[D, 4],
                 RotationCases, "SO(4), D")
  checkGroupNorm(l, Matrix[Complex[S], 3], SpecialUnitaryMatrix[S, 3],
                 SpecialUnitaryCases, "SU(3), S")
  print "inner products of algebras"
  checkAlgebra(l, Matrix[Complex[D], 2], SpecialUnitaryMatrix[D, 2], "su(2), D")
  checkAlgebra(l, Matrix[Complex[D], 3], SpecialUnitaryMatrix[D, 3], "su(3), D")
  checkAlgebra(l, Matrix[Complex[D], 3], UnitaryMatrix[D, 3], "u(3), D")
  checkAlgebra(l, Matrix[Real[D], 3], SpecialOrthogonalMatrix[D, 3], "so(3), D")
  checkAlgebra(l, Matrix[Complex[D], 4], SymplecticMatrix[D, 4], "sp(4), D")
  checkAlgebra(l, Matrix[Complex[S], 3], SpecialUnitaryMatrix[S, 3], "su(3), S")
  require(failures() == 0, "tnorms: some checks failed")
  print "tnorms: every check passed"

remix.init()
run()
remix.finalize()
