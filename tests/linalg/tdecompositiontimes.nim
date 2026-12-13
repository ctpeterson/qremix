#[
file: tests/linalg/tdecompositiontimes.nim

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

## Times of the closed forms for small N against the general paths they
## specialize, per site in Packed loops on the accelerator, in double
## precision: run it alone, through run.sh -T. Each line gives
## nanoseconds per site for the specialization and for the general path.

import qremix
import qremix/linalg/basics
import qremix/linalg/factorizations
import qremix/linalg/eigensystems
import qremix/linalg/hermitian
import qremix/linalg/polar
import qremix/linalg/groupprojections
import decompositionchecks

const repetitions = 20

type
  PolarClosed = object
  PolarGeneral = object
  EigenvaluesClosed = object
  EigenvaluesJacobi = object
  SylvesterClosed = object
  SylvesterGeneral = object
  SqrtClosed = object
  SqrtGeneral = object
  InverseSqrtClosed = object
  InverseSqrtGeneral = object
  CotangentClosed = object
  CotangentGeneral = object
  RotationClosed = object
  RotationGeneral = object
  SymplecticClosed = object
  SymplecticGeneral = object

func positive[T; N: static[int]](
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## x†x + 1/2, which is positive definite
  result = adj(x)*x
  for i in 0..<N: result.data[i][i] = result.data[i][i] + constant(T, 0.5)

func apply[T; N: static[int]](
  f: typedesc[PolarClosed];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarUnitaryOf(x)

func apply[T; N: static[int]](
  f: typedesc[PolarGeneral];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarUnitaryGeneral(x*inv(scaleOf(x)))

func apply[T; N: static[int]](
  f: typedesc[EigenvaluesClosed];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  var e = default(Vector[typeof(realComponent(x.data[0][0])), N])
  hermitianEigenvalues(hermitianPart(x), e)
  result = x
  for i in 0..<N: result[i, i] = element(T, e[i])

func apply[T; N: static[int]](
  f: typedesc[EigenvaluesJacobi];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  let e = jacobiEigenvalues(hermitianPart(x))
  result = x
  for i in 0..<N: result[i, i] = element(T, e[i])

func apply[T; N: static[int]](
  f: typedesc[SylvesterClosed];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  sylvesterOf(positive(x), x)

func apply[T; N: static[int]](
  f: typedesc[SylvesterGeneral];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  sylvesterGeneral(positive(x), x)

func apply[T; N: static[int]](
  f: typedesc[SqrtClosed];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  sqrtOf(positive(x))

func apply[T; N: static[int]](
  f: typedesc[SqrtGeneral];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  hermitianFunction(positive(x), SquareRoot())

func apply[T; N: static[int]](
  f: typedesc[InverseSqrtClosed];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  inverseSqrtOf(positive(x))

func apply[T; N: static[int]](
  f: typedesc[InverseSqrtGeneral];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  hermitianFunction(positive(x), InverseSquareRoot())

func apply[T; N: static[int]](
  f: typedesc[CotangentClosed];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  polarDerivativeOf(x, adj(x), 0.0, WithoutVectors)

func apply[T; N: static[int]](
  f: typedesc[CotangentGeneral];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  let s = scaleOf(x)
  polarDerivativeGeneral(x*inv(s), adj(x), realConstant(typeof(s), 0.0),
                         WithoutVectors)*inv(s)

func apply[T; N: static[int]](
  f: typedesc[RotationClosed];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  specialOrthogonalOf(x*inv(scaleOf(x)))

func apply[T; N: static[int]](
  f: typedesc[RotationGeneral];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  specialOrthogonalGeneral(x*inv(scaleOf(x)))

func apply[T; N: static[int]](
  f: typedesc[SymplecticClosed];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  symplecticOf(x*inv(scaleOf(x)))

func apply[T; N: static[int]](
  f: typedesc[SymplecticGeneral];
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  symplecticGeneral(quaternionicPart(x*inv(scaleOf(x))))

proc timeOf[M, F](
  l: Lattice[RemixLanes];
  input: Field[M];
  output: var Field[M];
  f: typedesc[F]
): float64 {.untyped.} =
  ## Nanoseconds per site of apply(F, x) in a Packed loop
  within Accelerator:
    let a = input.view(Read)
    var b = output.view(WriteDiscard)

    parallel for n in l.sites(Packed): b[n] = apply(F, a[n])
  remix.wait()
  let start = seconds(getTics())
  for k in 0..<repetitions:
    within Accelerator:
      let a = input.view(Read)
      var b = output.view(WriteDiscard)

      parallel for n in l.sites(Packed): b[n] = apply(F, a[n])
  remix.wait()
  let elapsed = seconds(getTics()) - start
  1e9*elapsed/(float64(repetitions)*float64(l.globalSites))

func nearRotation[T; N: static[int]](
  x: Matrix[T, N]
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## A rotation plus 10⁻³ of x, as rounding leaves a gauge link
  let a = x*inv(scaleOf(x))
  specialOrthogonalGeneral(a) + a*realConstant(T, 1e-3)

proc compare[E; N: static[int]; F, G](
  l: Lattice[RemixLanes];
  m: typedesc[Matrix[E, N]];
  closed: typedesc[F];
  general: typedesc[G];
  name: string;
  near = false
) {.untyped.} =
  var
    x = l.newField(Matrix[E, N])
    y = l.newField(Matrix[E, N])
  within Host:
    var v = x.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      v[n] = direction(Matrix[E, N], l.globalLinear(n, UnsetParity), 7)
  if near:
    within Host:
      var v = x.view(Write)

      parallel for n in l.sites(Dense): v[n] = nearRotation(v[n])
  let
    a = timeOf(l, x, y, F)
    b = timeOf(l, x, y, G)
  print name, ": ", a, " ns per site against ", b, " (", b/a, " times)"

proc run() =
  let l = newLattice([16, 16, 16, 16])

  compare(l, Matrix[Complex[D], 2], PolarClosed, PolarGeneral,
          "polar, N = 2, Cayley-Hamilton against SVD")
  compare(l, Matrix[Complex[D], 3], PolarClosed, PolarGeneral,
          "polar, N = 3, Cayley-Hamilton against SVD")
  compare(l, Matrix[Complex[D], 3], CotangentClosed, CotangentGeneral,
          "polarCotangent, N = 3, Cayley-Hamilton against SVD")
  compare(l, Matrix[Complex[D], 2], EigenvaluesClosed, EigenvaluesJacobi,
          "eigenvalues, N = 2, closed against Jacobi")
  compare(l, Matrix[Complex[D], 3], EigenvaluesClosed, EigenvaluesJacobi,
          "eigenvalues, N = 3, closed against Jacobi")
  compare(l, Matrix[Complex[D], 2], SylvesterClosed, SylvesterGeneral,
          "sylvester, N = 2, closed against the eigensystem")
  compare(l, Matrix[Complex[D], 3], SylvesterClosed, SylvesterGeneral,
          "sylvester, N = 3, closed against the eigensystem")
  compare(l, Matrix[Complex[D], 3], SqrtClosed, SqrtGeneral,
          "hermitianSqrt, N = 3, Cayley-Hamilton against the eigensystem")
  compare(l, Matrix[Complex[D], 3], InverseSqrtClosed, InverseSqrtGeneral,
          "hermitianInverseSqrt, N = 3, Cayley-Hamilton against the " &
          "eigensystem")
  compare(l, Matrix[Real[D], 2], RotationClosed, RotationGeneral,
          "SO(2), closed against SVD")
  compare(l, Matrix[Real[D], 3], RotationClosed, RotationGeneral,
          "SO(3), polar against SVD, half with det < 0")
  compare(l, Matrix[Real[D], 3], RotationClosed, RotationGeneral,
          "SO(3), polar against SVD, near rotations", true)
  compare(l, Matrix[Complex[D], 2], SymplecticClosed, SymplecticGeneral,
          "Sp(2), closed against polar")
  compare(l, Matrix[Complex[D], 4], SymplecticClosed, SymplecticGeneral,
          "Sp(4), closed against polar")

remix.init()
run()
remix.finalize()
