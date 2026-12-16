#[
file: src/qremix/linalg/algebrakernels.nim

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

## The site kernels of the algebras in their defining representations:
## coordinates in the basis of the generators of generators.nim, the element
## with given coordinates, and the orthogonal projection onto the algebra. The
## other algebra modules build on them; they are not meant for applications.
## Each takes the tag of the group as a type, and each is a fixed sequence of
## operations, with no branch on the numbers.

import qremix/field/tensors
import qremix/linalg/scalars
import qremix/linalg/algebrabases

import std/math

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func scaled*[T](c: float64; x: T): T {.untyped, acceleratorInline.} =
  ## c times x
  c*x

func times*[T](z: T; re, im: float64): T {.untyped, acceleratorInline.} =
  ## z times the complex constant re + i im. A real z takes re only.
  when isComplexType(T):
    if re == 0.0: scaled(im, timesI(z))
    elif im == 0.0: scaled(re, z)
    else: scaled(re, z) + scaled(im, timesI(z))
  else: scaled(re, z)

func zeroOf*[T](t: typedesc[T]): T {.untyped, acceleratorInline.} = default(T)

# The algebras in their defining representations. Each loop goes through the
# generators in their order: the pairs i < j, then the diagonal ones.

func coordinatesInto*[T; N: static[int]; G; R; K: static[int]; S](
  x: var Vector[R, K];
  tag: typedesc[S];
  m: TaggedMatrix[T, N, G];
  antihermitian: bool
) {.untyped, acceleratorInline.} =
  ## x^a = 2 Re tr(t_a† m), the coordinates of the orthogonal projection of
  ## m onto the algebra of the group of N by N matrices that tag S names.
  ## With antihermitian, m is taken to be in the algebra already, and only
  ## its upper triangle is read.
  const group = groupKind(S)

  when isReal(group):
    var a = 0

    for i in 0..<N:
      for j in i + 1..<N:
        if antihermitian: x.data[a] = scaled(-2.0, m.data[i][j])
        else: x.data[a] = m.data[j][i] - m.data[i][j]
        inc a
  elif group == SymplecticGroup:
    const
      n = N div 2
      pairs = n*(n - 1) div 2
      h = 0.7071067811865476
    var s = 0

    for i in 0..<n:
      for j in i + 1..<n:
        let
          u = m.data[i][j]
          v = m.data[i + n][j + n]
          w = m.data[i][j + n]
          z = m.data[j][i + n]
        if antihermitian:
          x.data[s] = scaled(2.0*h, imagPart(u) - imagPart(v))
          x.data[pairs + s] =
            scaled(-2.0*h, realComponent(u) + realComponent(v))
          x.data[2*pairs + s] = scaled(2.0*h, imagPart(w) + imagPart(z))
          x.data[3*pairs + s] =
            scaled(-2.0*h, realComponent(w) + realComponent(z))
        else:
          let
            ut = m.data[j][i]
            vt = m.data[j + n][i + n]
            wt = m.data[j + n][i]
            zt = m.data[i + n][j]
          x.data[s] =
            scaled(h, imagPart(u) + imagPart(ut) - imagPart(v) - imagPart(vt))
          x.data[pairs + s] =
            scaled(h, realComponent(ut) - realComponent(u) +
                   realComponent(vt) - realComponent(v))
          x.data[2*pairs + s] =
            scaled(h, imagPart(w) + imagPart(z) + imagPart(zt) + imagPart(wt))
          x.data[3*pairs + s] =
            scaled(h, realComponent(zt) + realComponent(wt) -
                   realComponent(w) - realComponent(z))
        inc s
    for k in 0..<n:
      let
        u = m.data[k][k + n]
        d = imagPart(m.data[k][k]) - imagPart(m.data[k + n][k + n])
      if antihermitian:
        x.data[4*pairs + k] = scaled(2.0, imagPart(u))
        x.data[4*pairs + n + k] = scaled(-2.0, realComponent(u))
      else:
        let v = m.data[k + n][k]
        x.data[4*pairs + k] = imagPart(u) + imagPart(v)
        x.data[4*pairs + n + k] = realComponent(v) - realComponent(u)
      x.data[4*pairs + 2*n + k] = d
  else:
    var
      a = 0
      prefix = imagPart(m.data[0][0])

    for i in 0..<N:
      for j in i + 1..<N:
        let u = m.data[i][j]
        if antihermitian:
          x.data[a] = scaled(-2.0, realComponent(u))
          x.data[a + 1] = scaled(2.0, imagPart(u))
        else:
          let v = m.data[j][i]
          x.data[a] = realComponent(v) - realComponent(u)
          x.data[a + 1] = imagPart(u) + imagPart(v)
        a += 2
    for k in 1..<N:
      let
        d = imagPart(m.data[k][k])
        c = sqrt(2.0/float64(k*(k + 1)))
      x.data[a] = scaled(c, prefix - scaled(float64(k), d))
      prefix = prefix + d
      inc a
    when group == UnitaryGroup:
      x.data[a] = scaled(sqrt(2.0/float64(N)), prefix)

func combinationInto*[T; N: static[int]; G; R; K: static[int]; S](
  m: var TaggedMatrix[T, N, G];
  tag: typedesc[S];
  x: Vector[R, K]
) {.untyped, acceleratorInline.} =
  ## m = Σ_a x^a t_a, the element of the algebra of the group of N by N
  ## matrices that tag S names, with coordinates x
  const group = groupKind(S)
  let zero = default(R)

  when isReal(group):
    var a = 0

    for i in 0..<N:
      m.data[i][i] = zero
      for j in i + 1..<N:
        m.data[i][j] = scaled(-0.5, x.data[a])
        m.data[j][i] = scaled(0.5, x.data[a])
        inc a
  elif group == SymplecticGroup:
    const
      n = N div 2
      pairs = n*(n - 1) div 2
      h = 0.3535533905932738
    var s = 0

    for i in 0..<n:
      for j in i + 1..<n:
        let
          a = scaled(h, x.data[s])
          b = scaled(h, x.data[pairs + s])
          c = scaled(h, x.data[2*pairs + s])
          d = scaled(h, x.data[3*pairs + s])
        m.data[i][j] = element(T, -b, a)
        m.data[j][i] = element(T, b, a)
        m.data[i + n][j + n] = element(T, -b, -a)
        m.data[j + n][i + n] = element(T, b, -a)
        m.data[i][j + n] = element(T, -d, c)
        m.data[j][i + n] = element(T, -d, c)
        m.data[i + n][j] = element(T, d, c)
        m.data[j + n][i] = element(T, d, c)
        inc s
    for k in 0..<n:
      let
        w = scaled(0.5, x.data[4*pairs + k])
        z = scaled(0.5, x.data[4*pairs + n + k])
        d = scaled(0.5, x.data[4*pairs + 2*n + k])
      m.data[k][k + n] = element(T, -z, w)
      m.data[k + n][k] = element(T, z, w)
      m.data[k][k] = element(T, zero, d)
      m.data[k + n][k + n] = element(T, zero, -d)
  else:
    const cartan = N*(N - 1) - 1
    var
      a = 0
      suffix = zero

    for i in 0..<N:
      for j in i + 1..<N:
        let
          re = scaled(0.5, x.data[a])
          im = scaled(0.5, x.data[a + 1])
        m.data[i][j] = element(T, -re, im)
        m.data[j][i] = element(T, re, im)
        a += 2
    when group == UnitaryGroup:
      suffix = scaled(1.0/sqrt(2.0*float64(N)), x.data[N*N - 1])
    for l in countdown(N - 1, 0):
      if l == 0: m.data[0][0] = element(T, zero, suffix)
      else:
        let
          c = 1.0/sqrt(2.0*float64(l*(l + 1)))
          v = scaled(c, x.data[cartan + l])
        m.data[l][l] = element(T, zero, suffix - scaled(float64(l), v))
        suffix = suffix + v

func projectionInto*[T; N: static[int]; G, H; S](
  p: var TaggedMatrix[T, N, H];
  tag: typedesc[S];
  m: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  ## p, the orthogonal projection of m onto the algebra of the group of N by
  ## N matrices that tag S names: the antisymmetric or antihermitian part of
  ## m, traceless for SU(N), and for Sp(2n) also the part that Ω Xᵀ Ω
  ## leaves unchanged: the algebras as Hall, "Lie Groups, Lie Algebras, and
  ## Representations", 2nd ed., Springer 2015, chapter 3, gives them
  const group = groupKind(S)

  when group == SymplecticGroup:
    const n = N div 2

    for i in 0..<n:
      for j in 0..<n:
        let
          a = scaled(0.5, m.data[i][j] - conj(m.data[j][i]))
          d = scaled(0.5, m.data[j + n][i + n] - conj(m.data[i + n][j + n]))
          b = scaled(0.5, m.data[i][j + n] - conj(m.data[j + n][i]))
          c = scaled(0.5, m.data[j][i + n] - conj(m.data[i + n][j]))
          x = scaled(0.5, a - d)
          y = scaled(0.5, b + c)
        p.data[i][j] = x
        p.data[j + n][i + n] = -x
        p.data[i][j + n] = y
        p.data[j + n][i] = -conj(y)
  else:
    for i in 0..<N:
      for j in i..<N:
        let a = scaled(0.5, m.data[i][j] - conj(m.data[j][i]))
        p.data[i][j] = a
        p.data[j][i] = -conj(a)
    when group == SpecialUnitaryGroup:
      var t = imagPart(p.data[0][0])

      for l in 1..<N: t = t + imagPart(p.data[l][l])
      t = scaled(1.0/float64(N), t)
      for l in 0..<N:
        p.data[l][l] =
          element(T, zeroOf(typeof(t)), imagPart(p.data[l][l]) - t)

{.pop.}
