#[
file: src/qremix/linalg/deviation.nim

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

## How far a matrix has drifted from the group or algebra that its tag
## names, as rounding moves it: zero for an exact element, and of the size
## of the rounding errors otherwise.
##
## ```nim
## let e = deviation(u)          # Real[D] for u of SU(3)
## if e > 1e-12: u = lieGroupProjection(u)
## ```
##
## For a group element u of a fundamental representation, the Frobenius norm
## of the parts of the conditions on the group:
##
##     sqrt(|u†u - 1|² + |det u - 1|² + |uᵀ Ω u - Ω|²)
##
## with the determinant for SU(n) and SO(n) only and Ω for Sp(2n) only,
## Ω = [[0, 1], [-1, 0]] in blocks of n.
##
## For r of the adjoint representation, |r†r - 1|, the imaginary parts for a
## complex group, which Ad(u) does not have, and a part that is zero exactly
## on the image of the group, so that an orthogonal matrix that is not Ad(u)
## for any u has a positive deviation:
##
## - U(n) and SU(n): r extends to a complex-linear map Φ of all n by n
##   matrices, with Φ(1) = 1 for SU(n), which is y → u y u† when r = Ad(u).
##   The part is Σ_e |Φ(s e) - Φ(s) Φ(e)|² + |Φ(c e) - Φ(c) Φ(e)|² over the
##   matrix units e, for s the cyclic shift and c = diag(1, ..., n), which
##   generate the algebra of matrices, and |Φ(1) - 1|² for U(n). It is zero
##   exactly when Φ is a homomorphism of the algebra of matrices that
##   commutes with †, and so y → u y u† for a unitary u: complex
##   conjugation, an automorphism of su(n) that is not Ad(u), does not pass.
## - O(n), SO(n) and Sp(2n): Σ_a<b |r [t_a, t_b] - [r t_a, r t_b]|², zero
##   exactly when r is an automorphism of the Lie algebra, and for SO(n) of
##   even n also |det r - 1|², as det Ad(u) = det(u)^(n-1). The
##   automorphisms of so(n) are Ad(u) for u in O(n), and those of sp(2n)
##   Ad(u) for u in Sp(2n), except for so(8), whose triality automorphisms
##   pass the test too.
##
## For r of a two-index representation, |r†r - 1| only: it measures only
## that r is unitary (orthogonal), not that it lies in the image of the
## group. For an algebra element x, |x - P(x)| for P the projection of
## algebraprojections.nim, in x's representation, which is exact in every
## representation. It is computed in double precision and returned as a
## real number of the matrix's precision and lanes.

import qremix/field/tensors
import qremix/field/groups
import qremix/linalg/scalars
import qremix/linalg/inverses
import qremix/linalg/algebrabases
import qremix/linalg/algebrakernels
import qremix/linalg/algebraprojections
import qremix/linalg/algebraflops

export algebraflops

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

{.push noinit.}

func squaredFrobenius[T; N: static[int]; G; R](
  m: TaggedMatrix[T, N, G];
  real: typedesc[R]
): R {.untyped, acceleratorInline.} =
  result = default(R)
  for i in 0..<N:
    for j in 0..<N: result = result + norm2(m.data[i][j])

func extendedInto[T; N, K: static[int]; R; S](
  phi: var Matrix[T, N];
  tag: typedesc[S];
  q: Matrix[R, K];
  y: Matrix[T, N]
) {.untyped, acceleratorInline.} =
  ## Φ(y), for q the real matrix of a linear map of the algebra of U(N) or
  ## SU(N) in the coordinates of its generators: the complex-linear map of
  ## all N by N matrices that it extends to, with Φ(1) = 1 for SU(N). y is
  ## a + i b with a and b antihermitian.
  var
    a = default(Matrix[T, N])
    b = default(Matrix[T, N])
    ca = default(Vector[R, K])
    cb = default(Vector[R, K])
    ra = default(Vector[R, K])
    rb = default(Vector[R, K])
    xa = default(Matrix[T, N])
    xb = default(Matrix[T, N])

  for i in 0..<N:
    for j in 0..<N:
      let c = conj(y.data[j][i])
      a.data[i][j] = scaled(0.5, y.data[i][j] - c)
      b.data[i][j] = scaled(-0.5, timesI(y.data[i][j] + c))
  coordinatesInto(ca, S, a, true)
  coordinatesInto(cb, S, b, true)
  for i in 0..<K:
    var
      u = default(R)
      v = default(R)

    for j in 0..<K:
      u = u + q.data[i][j]*ca.data[j]
      v = v + q.data[i][j]*cb.data[j]
    ra.data[i] = u
    rb.data[i] = v
  combinationInto(xa, S, ra)
  combinationInto(xb, S, rb)
  for i in 0..<N:
    for j in 0..<N: phi.data[i][j] = xa.data[i][j] + timesI(xb.data[i][j])
  when groupKind(S) == SpecialUnitaryGroup:
    var trace = y.data[0][0]

    for i in 1..<N: trace = trace + y.data[i][i]
    let c = scaled(1.0/float64(N), trace)

    for i in 0..<N: phi.data[i][i] = phi.data[i][i] + c

func innerDefect2[T; N, K: static[int]; R; S](
  tag: typedesc[S];
  q: Matrix[R, K];
  fundamental: typedesc[Matrix[T, N]]
): R {.untyped, acceleratorInline.} =
  ## The part of the deviation of Ad of U(N) or SU(N) that is zero exactly
  ## on its image, above: zero exactly when Φ is a unital homomorphism of the
  ## algebra of N by N matrices, which the shift and diag(1, ..., N)
  ## generate, and so y → w y w⁻¹ for an invertible w by the Skolem-Noether
  ## theorem (Farb and Dennis, "Noncommutative Algebra", Springer 1993,
  ## chapter 3), with w a multiple of a unitary matrix as Φ commutes with †
  var
    shift = default(Matrix[T, N])
    clock = default(Matrix[T, N])
    ps = default(Matrix[T, N])
    pc = default(Matrix[T, N])

  for i in 0..<N:
    shift.data[(i + 1) mod N][i] = constant(T, 1.0)
    clock.data[i][i] = constant(T, float64(i + 1))
  extendedInto(ps, S, q, shift)
  extendedInto(pc, S, q, clock)
  result = default(R)
  for k in 0..<N:
    for l in 0..<N:
      var
        e = default(Matrix[T, N])
        f = default(Matrix[T, N])
        p = default(Matrix[T, N])
        pf = default(Matrix[T, N])

      e.data[k][l] = constant(T, 1.0)
      f.data[(k + 1) mod N][l] = constant(T, 1.0)
      extendedInto(p, S, q, e)
      extendedInto(pf, S, q, f)
      result = result + squaredFrobenius(pf - ps*p, R) +
        squaredFrobenius(scaled(float64(k + 1), p) - pc*p, R)
  when groupKind(S) == UnitaryGroup:
    let one = identity(Matrix[T, N])
    var p = default(Matrix[T, N])

    extendedInto(p, S, q, one)
    result = result + squaredFrobenius(p - one, R)

func bracketDefect2[T; N, K: static[int]; R; S](
  tag: typedesc[S];
  q: Matrix[R, K];
  fundamental: typedesc[Matrix[T, N]]
): R {.untyped, acceleratorInline.} =
  ## Σ_a<b |q [t_a, t_b] - [q t_a, q t_b]|², zero exactly when q is an
  ## automorphism of the Lie algebra of tag S, which for a compact simple
  ## algebra is Ad(u) up to the automorphisms of its Dynkin diagram
  ## (Humphreys, "Introduction to Lie Algebras and Representation Theory",
  ## Springer 1972, section 16.5)
  result = default(R)
  for a in 0..<K:
    var
      ea = default(Vector[R, K])
      qa = default(Vector[R, K])
      ta = default(Matrix[T, N])
      xa = default(Matrix[T, N])

    ea.data[a] = constant(R, 1.0)
    for i in 0..<K: qa.data[i] = q.data[i][a]
    combinationInto(ta, S, ea)
    combinationInto(xa, S, qa)
    for b in a + 1..<K:
      var
        eb = default(Vector[R, K])
        qb = default(Vector[R, K])
        tb = default(Matrix[T, N])
        xb = default(Matrix[T, N])
        c = default(Vector[R, K])
        qc = default(Vector[R, K])
        z = default(Matrix[T, N])

      eb.data[b] = constant(R, 1.0)
      for i in 0..<K: qb.data[i] = q.data[i][b]
      combinationInto(tb, S, eb)
      combinationInto(xb, S, qb)
      coordinatesInto(c, S, ta*tb - tb*ta, true)
      for i in 0..<K:
        var v = default(R)

        for j in 0..<K: v = v + q.data[i][j]*c.data[j]
        qc.data[i] = v
      combinationInto(z, S, qc)
      result = result + squaredFrobenius(z - (xa*xb - xb*xa), R)

func groupDeviation2[T; N: static[int]; G; R](
  u: TaggedMatrix[T, N, G];
  real: typedesc[R]
): R {.untyped, acceleratorInline.} =
  ## The squared deviation of u, of numbers of double precision
  const
    group = groupKind(G)
    kind = representationKind(G)
  let
    w = general(u)
    one = identity(Matrix[T, N])

  result = squaredFrobenius(adj(w)*w - one, R)
  when kind == FundamentalRepresentation:
    when isSpecial(group):
      result = result + norm2(determinant(w) - constant(T, 1.0))
    when group == SymplecticGroup:
      const h = N div 2
      var omega = default(Matrix[T, N])

      for i in 0..<h:
        omega.data[i][i + h] = constant(T, 1.0)
        omega.data[i + h][i] = constant(T, -1.0)
      var t = default(Matrix[T, N])

      for i in 0..<N:
        for j in 0..<N: t.data[i][j] = w.data[j][i]
      result = result + squaredFrobenius(t*omega*w - omega, R)
  elif kind == AdjointRepresentation:
    const n = fundamentalSizeOf(group, kind, N)
    var q = default(Matrix[R, N])

    for i in 0..<N:
      for j in 0..<N: q.data[i][j] = realComponent(w.data[i][j])
    when not isReal(group):
      for i in 0..<N:
        for j in 0..<N:
          let y = imagPart(w.data[i][j])
          result = result + y*y
    when group == UnitaryGroup or group == SpecialUnitaryGroup:
      result = result + innerDefect2(G, q, Matrix[T, n])
    else:
      result = result + bracketDefect2(G, q, Matrix[T, n])
      when group == SpecialOrthogonalGroup and n mod 2 == 0:
        let d = determinant(q) - constant(R, 1.0)

        result = result + d*d

func deviationOf*[T; N: static[int]; G; R](
  m: TaggedMatrix[T, N, G];
  real: typedesc[R]
): R {.untyped, acceleratorInline.} =
  ## The deviation of m, as a number of type R. `deviation` computes R.
  let wide = widen(m)
  type W = typeof(realComponent(wide.data[0][0]))

  when G is LieGroup:
    result = convertPrecision(R, sqrt(groupDeviation2(wide, W)))
  else:
    let p = lieAlgebraProjection(wide)
    result = convertPrecision(R, sqrt(squaredFrobenius(general(wide) -
                                                       general(p), W)))

{.pop.}

template deviation*[T; N: static[int]; G](
  m: TaggedMatrix[T, N, G]
): untyped {.untyped.} =
  ## How far m is from the group or algebra of its tag, as above: a real
  ## number of m's precision and lanes. A General matrix has none.
  deviationOf(m, typeof(realComponent(m.data[0][0])))

func extendedCount(group: GroupKind; n, k: int): int =
  ## extendedInto, of complex numbers
  2*n*n*(addFlops(true) + realTimesFlops(true)) +
    2*coordinatesCount(group, n, true, true) + 4*k*k +
    2*combinationCount(group, n) + n*n*addFlops(true) +
    (if group == SpecialUnitaryGroup:
       (2*n - 1)*addFlops(true) + realTimesFlops(true)
     else: 0)

func innerDefectCount*(group: GroupKind; n, k: int): int =
  ## innerDefect2 for Ad of U(n) or SU(n), of dimension k
  let
    calls = 2 + 2*n*n + (if group == UnitaryGroup: 1 else: 0)
    unit = 2*matrixProductFlops(n, true) + 2*n*n*addFlops(true) +
      n*n*realTimesFlops(true) + 2*n*n*modulusSquaredFlops(true) + 2

  calls*extendedCount(group, n, k) + n*n*unit +
    (if group == UnitaryGroup:
       n*n*(addFlops(true) + modulusSquaredFlops(true)) + 1
     else: 0)

func bracketDefectCount*(group: GroupKind; n, k: int; complex: bool): int =
  ## bracketDefect2 for Ad of O(n), SO(n) or Sp(n), of dimension k
  let
    combination = combinationCount(group, n)
    commutator = 2*matrixProductFlops(n, complex) + n*n*addFlops(complex)
    pair = 3*combination + 2*commutator +
      coordinatesCount(group, n, true, complex) + 2*k*k +
      n*n*(addFlops(complex) + modulusSquaredFlops(complex)) + 1

  2*k*combination + k*(k - 1) div 2*pair

template deviationFlops*[T; N: static[int]; G](
  m: typedesc[TaggedMatrix[T, N, G]]
): int {.untyped.} =
  ## Real floating-point operations of deviation of a site of type m, in
  ## the double precision it computes in, conversions not counted
  const
    group = groupKind(G)
    kind = representationKind(G)
    complex = isComplexType(T)
    n = fundamentalSize(TaggedMatrix[T, N, G])
  let square = N*N*modulusSquaredFlops(complex)
  (when G is LieGroup:
     matrixProductFlops(N, complex) + N*N*addFlops(complex) + square +
       (when kind == FundamentalRepresentation:
          (when isSpecial(group):
             determinantFlops(N, complex) + addFlops(complex) +
               modulusSquaredFlops(complex)
           else: 0) +
          (when group == SymplecticGroup:
             2*matrixProductFlops(N, complex) + N*N*addFlops(complex) + square
           else: 0)
        elif kind == AdjointRepresentation:
          (when isReal(group): 0 else: 2*N*N) +
            (when group == UnitaryGroup or group == SpecialUnitaryGroup:
               innerDefectCount(group, n, N)
             else:
               bracketDefectCount(group, n, N, not isReal(group)) +
                 (when group == SpecialOrthogonalGroup and n mod 2 == 0:
                    determinantFlops(N, false) + 3
                  else: 0))
        else: 0)
   else:
     algebraProjectionCount(Dimension[n], G, complex) +
       N*N*addFlops(complex) + square) + 1
