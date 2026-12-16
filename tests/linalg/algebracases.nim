#[
file: tests/linalg/algebracases.nim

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

## Matrices for the tests of the algebra modules, made without exponentials:
## general matrices of fixed pseudo-random numbers, and group elements as
## products of rotations in planes of two axes, which are exact elements of
## every group, and a tally of failures.

import std/math
import qremix
import qremix/linalg/scalars
import qremix/linalg/algebrabases

type Tally* = ref object
  failed*: int
  checked*: int

let tally* = Tally(failed: 0, checked: 0)

proc expect*(ok: bool; what: string) =
  inc tally.checked
  if not ok:
    if tally.failed < 40: print "FAILED: ", what
    inc tally.failed

proc finish*(name: string) =
  if tally.failed == 0:
    print name, ": ", tally.checked, " checks passed"
  else:
    print name, ": ", tally.failed, " of ", tally.checked, " checks FAILED"
  require(tally.failed == 0, "some checks failed")

func noise*(i, j, seed: int): float64 =
  ## A fixed number in [-1, 1]
  sin(1.37*float64(i + 1) + 2.71*float64(j + 2) + 0.731*float64(seed) +
      0.113*float64((i + 3)*(j + 5)*(seed + 7)))

func tolerance*[T](t: typedesc[T]): float64 {.untyped.} =
  ## The largest squared error that a check of numbers of type t allows,
  ## relative to the squared size of the numbers compared
  when T is Real[S] or T is Complex[S]: 1e-9
  elif T is Real[H] or T is Complex[H]: 1e-4
  else: 1e-24

func randomGeneral*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  seed: int
): Matrix[T, N] {.untyped.} =
  ## A general matrix of fixed numbers
  result = default(Matrix[T, N])
  for i in 0..<N:
    for j in 0..<N:
      result.data[i][j] =
        element(T, realConstant(T, noise(i, j, seed)),
                realConstant(T, noise(j, i, seed + 11)))

func randomVector*[R; K: static[int]](
  v: typedesc[Vector[R, K]];
  seed: int
): Vector[R, K] {.untyped.} =
  result = default(Vector[R, K])
  for a in 0..<K: result.data[a] = realConstant(R, noise(a, 3, seed))

func rotation*[T; N: static[int]](
  m: var Matrix[T, N];
  i, j: int;
  theta, phi, psi: float64;
  complex: bool
) {.untyped.} =
  ## m = m r, with r the rotation in the plane of axes i and j:
  ## [[a, b], [-b̄, ā]] with a = cos θ e^{iφ} and b = sin θ e^{iψ}, real if
  ## not complex
  let
    ar = cos(theta)*(if complex: cos(phi) else: 1.0)
    ai = (if complex: cos(theta)*sin(phi) else: 0.0)
    br = sin(theta)*(if complex: cos(psi) else: 1.0)
    bi = (if complex: sin(theta)*sin(psi) else: 0.0)
    a = element(T, realConstant(T, ar), realConstant(T, ai))
    b = element(T, realConstant(T, br), realConstant(T, bi))
  for k in 0..<N:
    let
      x = m.data[k][i]
      y = m.data[k][j]
    m.data[k][i] = x*a - y*conj(b)
    m.data[k][j] = x*b + y*conj(a)

func phase*[T; N: static[int]](
  m: var Matrix[T, N];
  i: int;
  phi: float64
) {.untyped.} =
  ## m = m diag(1, ..., e^{iφ}, ..., 1)
  let z = element(T, realConstant(T, cos(phi)), realConstant(T, sin(phi)))
  for k in 0..<N: m.data[k][i] = m.data[k][i]*z

func randomGroup*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]];
  seed: int
): TaggedMatrix[T, N, G] {.untyped.} =
  ## An element of the group of m, of its fundamental representation: a
  ## product of rotations in planes of two axes, and phases where the group
  ## has them
  const group = groupKind(G)
  var u = default(Matrix[T, N])

  for i in 0..<N: u.data[i][i] = element(T, realConstant(T, 1.0))
  if group == SymplecticGroup:
    const h = N div 2
    for r in 0..1:
      for i in 0..<h:
        rotation(u, i, i + h, 0.7*noise(i, r, seed), noise(r, i, seed + 1),
                 noise(i + r, 2, seed), true)
        for j in i + 1..<h:
          # diag(A, Ā) with A a rotation of the axes i and j
          let
            theta = noise(i, j + r, seed + 2)
            phi = noise(j, i + r, seed + 3)
            psi = noise(i + j, r, seed + 4)
          var v = default(Matrix[T, N])

          for k in 0..<N: v.data[k][k] = element(T, realConstant(T, 1.0))
          rotation(v, i, j, theta, phi, psi, true)
          for k in 0..<h:
            for l in 0..<h: v.data[k + h][l + h] = conj(v.data[k][l])
          u = u*v
  else:
    let complex = not isReal(group)
    for r in 0..1:
      for i in 0..<N:
        for j in i + 1..<N:
          rotation(u, i, j, 1.3*noise(i, j + r, seed),
                   noise(j, i + r, seed + 5), noise(i + j, r, seed + 6),
                   complex)
    if group == UnitaryGroup: phase(u, 0, 0.3 + noise(1, 1, seed))
    if group == OrthogonalGroup:
      for k in 0..<N: u.data[k][0] = -u.data[k][0]
  trusted(TaggedMatrix[T, N, G], u)

func realProduct*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): float64 {.untyped.} =
  ## Re tr(a† b)
  result = 0.0
  for i in 0..<N:
    for j in 0..<N:
      result += toDouble(realComponent(conj(a.data[i][j])*b.data[i][j]))

func squaredDistance*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): float64 {.untyped.} =
  let d = general(a) - general(b)
  realProduct(d, d)

func squaredSize*[T; N: static[int]; G](
  a: TaggedMatrix[T, N, G]
): float64 {.untyped.} =
  realProduct(a, a)

func near*[T; N: static[int]; G, H](
  a: TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, H]
): bool {.untyped.} =
  ## Whether a and b agree to rounding
  squaredDistance(a, b) <=
    tolerance(T)*max(1.0, max(squaredSize(a), squaredSize(b)))

func near*(a, b: float64; scale: float64; t: float64): bool =
  (a - b)*(a - b) <= t*max(1.0, scale*scale)

func near*[T](a, b: T; scale: float64; t: float64): bool {.untyped.} =
  ## Whether two site numbers agree to rounding
  let d = a - b
  toDouble(norm2(d)) <= t*max(1.0, scale*scale)
