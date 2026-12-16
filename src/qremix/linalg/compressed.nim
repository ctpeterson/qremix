#[
file: src/qremix/linalg/compressed.nim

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

## SU(3) matrices in 12 and in 8 real numbers, as they are stored to move
## less memory, and the matrices made again from them, after Clark et al.,
## Comput. Phys. Commun. 181 (2010) 1517 (arXiv:0911.3191).
##
## ```nim
## let
##   c = compressed(u, Vector[Complex[D], 6])     # the first two rows
##   e = compressed(u, Vector[Real[D], 8])        # eight real numbers
##   v = reconstructed(c, SpecialUnitaryMatrix[D, 3])
##   w = reconstructed(e, SpecialUnitaryMatrix[D, 3])
## ```
##
## The target type names the form: six complex numbers, the rows a and b of
## u, or eight real numbers, Re and Im of a1, a2 and b0, then arg a0 and
## arg c0, numbered from zero; only its shape is taken, so that a packed u
## gives packed numbers. The third row of an SU(3) matrix is c = (a × b)*.
## From eight numbers, |a0|² = 1 - |a1|² - |a2|² and |c0|² = 1 - |a0|² -
## |b0|², and b1, b2 follow from the orthogonality of a and b and from c0:
##
##     b1 = -(ā0 a1 b0 + ā2 c̄0)/(|a1|² + |a2|²)
##     b2 = (ā1 c̄0 - ā0 a2 b0)/(|a1|² + |a2|²)
##
## Eight numbers cannot hold u when a1 = a2 = 0, as for the unit matrix:
## there b1 = 1 and b2 = 0 are taken, which gives diag(a0, 1, ā0), exact for
## the unit matrix. Near that the reconstruction loses accuracy as
## 1/(|a1|² + |a2|²); it is computed in double precision for every precision.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/scalars
import qremix/linalg/algebrabases

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

template requireSu3(tag: untyped) {.untyped.} =
  when groupKind(tag) != SpecialUnitaryGroup or
       representationKind(tag) != FundamentalRepresentation:
    {.error: "compressed forms are those of SU(3), fundamental".}

func compressedTwelve*[T; G](
  u: TaggedMatrix[T, 3, G]
): Vector[T, 6] {.untyped, acceleratorInline.} =
  ## The first two rows of u. `compressed` names the form by its type.
  requireSu3(G)
  for j in 0..<3:
    result.data[j] = u.data[0][j]
    result.data[j + 3] = u.data[1][j]

func compressedEight*[T; G; R](
  u: TaggedMatrix[T, 3, G];
  real: typedesc[R]
): Vector[R, 8] {.untyped, acceleratorInline.} =
  ## Re and Im of u01, u02 and u10, arg u00 and arg u20
  requireSu3(G)
  result.data[0] = realComponent(u.data[0][1])
  result.data[1] = imagPart(u.data[0][1])
  result.data[2] = realComponent(u.data[0][2])
  result.data[3] = imagPart(u.data[0][2])
  result.data[4] = realComponent(u.data[1][0])
  result.data[5] = imagPart(u.data[1][0])
  result.data[6] = atan2(imagPart(u.data[0][0]), realComponent(u.data[0][0]))
  result.data[7] = atan2(imagPart(u.data[2][0]), realComponent(u.data[2][0]))

func thirdRowInto[T; G](u: var TaggedMatrix[T, 3, G]) {.
  untyped, acceleratorInline
.} =
  ## c = (a × b)*
  for j in 0..<3:
    let
      k = (j + 1) mod 3
      l = (j + 2) mod 3
    u.data[2][j] =
      conj(u.data[0][k]*u.data[1][l] - u.data[0][l]*u.data[1][k])

func reconstructedTwelve*[T; G](
  c: Vector[T, 6];
  tag: typedesc[G]
): TaggedMatrix[T, 3, G] {.untyped, acceleratorInline.} =
  ## u from its first two rows, the third their conjugated cross product
  requireSu3(G)
  for j in 0..<3:
    result.data[0][j] = c.data[j]
    result.data[1][j] = c.data[j + 3]
  thirdRowInto(result)

func polar[R, C](
  r, theta: R;
  t: typedesc[C]
): C {.untyped, acceleratorInline.} =
  ## r e^{iθ} as a number of type C
  element(C, r*cos(theta), r*sin(theta))

func reconstructedEightWide[W; C; G](
  e: Vector[W, 8];
  complex: typedesc[C];
  tag: typedesc[G]
): TaggedMatrix[C, 3, G] {.untyped, acceleratorInline.} =
  ## The reconstruction from eight real numbers W of double precision, with
  ## complex numbers C: the unitarity of the rows and columns of u gives the
  ## moduli and then b1 and b2 (Clark, Babich, Barros, Brower and Rebbi,
  ## Comput. Phys. Commun. 181 (2010) 1517)
  let
    zero = realConstant(W, 0.0)
    a1 = element(C, e.data[0], e.data[1])
    a2 = element(C, e.data[2], e.data[3])
    b0 = element(C, e.data[4], e.data[5])
    n = norm2(a1) + norm2(a2)
    r0 = sqrt(max(realConstant(W, 1.0) - n, zero))
    a0 = polar(r0, e.data[6], C)
    rc = sqrt(max(realConstant(W, 1.0) - r0*r0 - norm2(b0), zero))
    c0 = polar(rc, e.data[7], C)
    ok = n > 0.0
    inverse = inv(remixChoose(ok, n, realConstant(W, 1.0)))
    b1 = remixChoose(ok, -(conj(a0)*a1*b0 + conj(a2)*conj(c0))*inverse,
                     constant(C, 1.0))
    b2 = remixChoose(ok, (conj(a1)*conj(c0) - conj(a0)*a2*b0)*inverse,
                     default(C))
  result.data[0][0] = a0
  result.data[0][1] = a1
  result.data[0][2] = a2
  result.data[1][0] = b0
  result.data[1][1] = b1
  result.data[1][2] = b2
  thirdRowInto(result)
  result.data[2][0] = c0

func reconstructedEightOf*[R; C; G](
  e: Vector[R, 8];
  complex: typedesc[C];
  tag: typedesc[G]
): TaggedMatrix[C, 3, G] {.untyped, acceleratorInline.} =
  ## u from eight real numbers, computed in double precision.
  ## `reconstructed` computes the type.
  requireSu3(G)
  let wide = widen(e)
  type W = typeof(complexified(wide.data[0]))
  convertPrecision(TaggedMatrix[C, 3, G], reconstructedEightWide(wide, W, G))

{.pop.}

template compressed*[T; G; U; K: static[int]](
  u: TaggedMatrix[T, 3, G];
  target: typedesc[Vector[U, K]]
): untyped {.untyped.} =
  ## u of SU(3) in the form of target: `Vector[Complex[P], 6]` for its first
  ## two rows, or `Vector[Real[P], 8]` for eight real numbers. The numbers
  ## are of u's precision and lanes.
  when K != 6 and K != 8:
    {.error: "SU(3) compresses to 6 complex or 8 real numbers".}
  when K == 6: compressedTwelve(u)
  else: compressedEight(u, typeof(realComponent(u.data[0][0])))

template reconstructed*[X; K: static[int]; U; G](
  c: Vector[X, K];
  target: typedesc[TaggedMatrix[U, 3, G]]
): untyped {.untyped.} =
  ## The matrix of SU(3) that compressed gave c for, from 6 complex or 8
  ## real numbers. Only the tag of target is taken.
  when K != 6 and K != 8:
    {.error: "SU(3) is made from 6 complex or 8 real numbers".}
  when K == 6: reconstructedTwelve(c, G)
  else: reconstructedEightOf(c, typeof(complexified(c.data[0])), G)

# Operation counts

template compressedFlops*[U; K: static[int]](
  target: typedesc[Vector[U, K]]
): int {.untyped.} =
  ## Copies, and for eight numbers two arguments
  when K == 8: 2 else: 0

template reconstructedFlops*[U; K: static[int]](
  form: typedesc[Vector[U, K]]
): int {.untyped.} =
  ## The third row, three components of two complex multiplies and a
  ## complex subtract; for eight numbers also |a0|, |c0| and their phases,
  ## b1 and b2
  const third = 3*(2*6 + 2)
  when K == 8:
    # n (7), r0 (3 with the square root), a0 (2 + cos + sin), rc (6),
    # c0 (4), the inverse (1), b1 (3 multiplies, add, scale: 22), b2 (22)
    third + 7 + 3 + 4 + 6 + 4 + 1 + 22 + 22
  else: third
