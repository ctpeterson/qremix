#[
file: src/qremix/linalg/powers.nim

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

## Real powers m^t = e^(t log m) of site matrices with the principal
## logarithm of logarithms.nim (Higham, "Functions of Matrices" (SIAM,
## 2008), chapter 11), and geodesics u (u† v)^t between two elements of a
## group, which run from u at t = 0 to v at t = 1, as Moakher (SIAM J.
## Matrix Anal. Appl. 24 (2002) 1) has them for rotations. A power of a
## group element is in its group; of other matrices, general.
##
## ```nim
## let
##   r = power(u, 0.5)             # SpecialUnitaryMatrix[D, 3]
##   g = geodesic(u, v, 0.25)
##   dr = powerTangent(u, du, 0.5)
##   (gu, gv) = geodesicCotangent(u, v, sigma, 0.25)
## ```
##
## Where the principal logarithm of an element of SU(n) is not in su(n), as
## logarithms.nim describes, power(u, 1) is u times an element of the
## center; elsewhere it is u. The derivatives follow from those of exp and
## log by the chain rule.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/exponentials
import qremix/linalg/logarithms
from qremix/linalg/scalars import addFlops, realTimesFlops, matrixProductFlops,
  isComplexType

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func scaledLog[T; N: static[int]; G: LieGroup](
  m: TaggedMatrix[T, N, G];
  t: float64
): TaggedMatrix[T, N, Algebra[G]] {.untyped, acceleratorInline.} =
  trusted(TaggedMatrix[T, N, Algebra[G]], t*general(log(m)))

func scaledLog[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G];
  t: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  t*log(m)

func power*[T; N: static[int]; G: LieGroup](
  u: TaggedMatrix[T, N, G];
  t: float64
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## u^t = e^(t log u), in the group of u
  exp(scaledLog(u, t))

func power*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G];
  t: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## m^t = e^(t log m)
  exp(scaledLog(m, t))

func powerTangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  dm: TaggedMatrix[T, N, H];
  t: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of m^t at m along dm
  expTangent(scaledLog(m, t), t*logTangent(m, dm))

func powerCotangent*[T; N: static[int]; G, H](
  m: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, N, H];
  t: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The cotangent of m^t at m of sigma
  logCotangent(m, t*expCotangent(scaledLog(m, t), sigma))

func geodesic*[T; N: static[int]; G: LieGroup](
  u, v: TaggedMatrix[T, N, G];
  t: float64
): TaggedMatrix[T, N, G] {.untyped, acceleratorInline.} =
  ## u (u† v)^t, the geodesic of the group from u to v
  trusted(TaggedMatrix[T, N, G], general(u)*general(power(adj(u)*v, t)))

func geodesicTangent*[T; N: static[int]; G: LieGroup; H, I](
  u, v: TaggedMatrix[T, N, G];
  du: TaggedMatrix[T, N, H];
  dv: TaggedMatrix[T, N, I];
  t: float64
): Matrix[T, N] {.untyped, acceleratorInline.} =
  ## The tangent of the geodesic along du and dv
  let
    w = adj(u)*v
    dw = adj(general(du))*general(v) + adj(general(u))*general(dv)
  general(du)*general(power(w, t)) + general(u)*powerTangent(w, dw, t)

func geodesicCotangent*[T; N: static[int]; G: LieGroup; H](
  u, v: TaggedMatrix[T, N, G];
  sigma: TaggedMatrix[T, N, H];
  t: float64
): (Matrix[T, N], Matrix[T, N]) {.untyped, acceleratorInline.} =
  ## The cotangents of the geodesic of sigma, for u and for v
  let
    w = adj(u)*v
    c = powerCotangent(w, adj(general(u))*general(sigma), t)
  (general(sigma)*adj(general(power(w, t))) + general(v)*adj(c),
   general(u)*c)

{.pop.}

# Counts of real floating-point operations, with the steps that depend on the
# matrix given as for logFlops and expFlops: `roots`, `iterations` and
# `moved` of the logarithm and `squarings` of the exponential.

template powerExpFlops[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int
): int {.untyped.} =
  when G is LieGroup: expFlops(TaggedMatrix[T, N, Algebra[G]], squarings)
  else: expFlops(Matrix[T, N], squarings)

template powerExpTangentFlops[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  squarings: int
): int {.untyped.} =
  when G is LieGroup: expTangentFlops(TaggedMatrix[T, N, Algebra[G]], squarings)
  else: expTangentFlops(Matrix[T, N], squarings)

template powerFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false;
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of power for one site of type m
  logFlops(m, roots, iterations, moved) +
    N*N*realTimesFlops(isComplexType(T)) + powerExpFlops(m, squarings)

template powerTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false;
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of powerTangent at a site of type m
  logFlops(m, roots, iterations, moved) +
    logTangentFlops(m, roots, iterations, moved) +
    2*N*N*realTimesFlops(isComplexType(T)) +
    powerExpTangentFlops(m, squarings)

template powerCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false;
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of powerCotangent at a site of type m
  logFlops(m, roots, iterations, moved) +
    logCotangentFlops(m, roots, iterations, moved) +
    2*N*N*realTimesFlops(isComplexType(T)) +
    powerExpTangentFlops(m, squarings)

template geodesicFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false;
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of geodesic for one site of type m:
  ## u† v, its power and u times that
  2*matrixProductFlops(N, isComplexType(T)) +
    powerFlops(m, roots, iterations, moved, squarings)

template geodesicTangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false;
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of geodesicTangent at a site of type m
  5*matrixProductFlops(N, isComplexType(T)) +
    2*N*N*addFlops(isComplexType(T)) +
    powerFlops(m, roots, iterations, moved, squarings) +
    powerTangentFlops(m, roots, iterations, moved, squarings)

template geodesicCotangentFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  roots: int = 0;
  iterations: int = 0;
  moved: bool = false;
  squarings: int = 0
): int {.untyped.} =
  ## Real floating-point operations of geodesicCotangent at a site of type m
  5*matrixProductFlops(N, isComplexType(T)) +
    N*N*addFlops(isComplexType(T)) +
    powerFlops(m, roots, iterations, moved, squarings) +
    powerCotangentFlops(m, roots, iterations, moved, squarings)
