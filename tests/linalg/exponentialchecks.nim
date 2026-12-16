#[
file: tests/linalg/exponentialchecks.nim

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

## The checks of the exponential tests: each fills a field with the cases of a
## table of exponentialcases.nim, site after site, so that a SIMD word holds
## matrices of very different norms, whose squarings differ by lane, computes
## in packed and dense loops, and compares with the references.

import qremix
import qremix/linalg/exponentials
import qremix/linalg/logarithms
import qremix/linalg/algebraprojections
import qremix/linalg/eigensystems

import std/math

type Tally = ref object
  failed: int

let tally = Tally(failed: 0)

proc failures*(): int =
  ## The checks that failed so far
  tally.failed

proc expect*(ok: bool; what: string) =
  if not ok:
    print "FAILED: ", what
    inc tally.failed

func entry*[P: static[int]](
  t: typedesc[Real[P]];
  re, im: float64
): Real[P] {.untyped.} =
  convertPrecision(Real[P], makeReal[D](re))

func entry*[P: static[int]](
  t: typedesc[Complex[P]];
  re, im: float64
): Complex[P] {.untyped.} =
  convertPrecision(Complex[P], makeComplex[D](re, im))

func widened*[P: static[int]](x: Real[P]): Complex[D] {.untyped.} =
  makeComplex[D](convertPrecision(Real[D], x).value, 0)

func widened*[P: static[int]](x: Complex[P]): Complex[D] {.untyped.} =
  convertPrecision(Complex[D], x)

func roundoff*[P: static[int]](t: typedesc[Real[P]]): float64 =
  ## The unit roundoff of P
  when P == H: 4.9e-4
  elif P == S: 6.0e-8
  else: 1.2e-16

func roundoff*[P: static[int]](t: typedesc[Complex[P]]): float64 =
  roundoff(Real[P])

func caseMatrix*[E; N: static[int]; K: static[int]](
  m: typedesc[Matrix[E, N]];
  flat: array[K, float64]
): Matrix[E, N] {.untyped.} =
  ## A matrix from its entries row by row, real part before imaginary
  result = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N:
      let k = 2*(N*i + j)
      result[i, j] = entry(E, flat[k], flat[k + 1])

func distance*[E; F; N: static[int]; G; K: static[int]](
  a: TaggedMatrix[E, N, G];
  b: Matrix[F, N];
  flat: array[K, float64]
): array[3, float64] {.untyped.} =
  ## |a - r|², |b - r|² and |r|² for the reference r
  result = [0.0, 0.0, 0.0]
  for i in 0..<N:
    for j in 0..<N:
      let
        k = 2*(N*i + j)
        r = makeComplex[D](flat[k], flat[k + 1])
      result[0] += norm2(widened(a[i, j]) - r).toDouble
      result[1] += norm2(widened(b[i, j]) - r).toDouble
      result[2] += norm2(r).toDouble

func size*[K: static[int]](flat: array[K, float64]): float64 =
  var total = 0.0
  for x in flat: total += x*x
  sqrt(total)

type
  Separately* = object
    ## checkValues computes the general method apart from the algebra's
  Once* = object
    ## The method of the algebra is the general one: computed once

proc checkValues*[E; N: static[int]; G; C; S](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  table: C;
  name: string;
  allowance: float64;
  computing: typedesc[S]
) {.untyped.} =
  ## The errors of exp relative to max(1, |e^x|), against allowance times
  ## the unit roundoff times max(1, |x|). With Once, the method of the
  ## algebra is the general one, and the packed loop computes it once.
  type
    M = TaggedMatrix[E, N, G]
    U = typeof(exp(default(M)))
  var
    x = l.newField(M)
    y = l.newField(U)
    z = l.newField(Matrix[E, N])
    w = l.newField(U)
  within Host:
    var v = x.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let k = l.globalLinear(n, UnsetParity) mod table.len
      v[n] = trusted(M, caseMatrix(Matrix[E, N], table[k][0]))
  within Accelerator:
    let a = x.view(Read)
    var
      b = y.view(WriteDiscard)
      c = z.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      b[n] = exp(a[n])
      when S is Separately: c[n] = exp(general(a[n]))
      else: c[n] = general(b[n])
  within Accelerator:
    let a = x.view(Read)
    var d = w.view(WriteDiscard)
    parallel for n in l.sites(Dense): d[n] = exp(a[n])
  var worst = [0.0, 0.0, 0.0]
  within Host:
    let
      b = y.view(Read)
      c = z.view(Read)
      d = w.view(Read)
    for q in 0..<3:
      worst[q].reduce(max) for n in l.sites(Dense):
        let
          k = l.globalLinear(n, UnsetParity) mod table.len
          scale = max(1.0, size(table[k][0]))
          e = distance(
            if q == 2: d[n] else: b[n],
            c[n],
            table[k][1]
          )
          r = max(1.0, e[2])
        return sqrt((if q == 1: e[1] else: e[0])/r)/scale
  let tolerance = allowance*roundoff(E)
  expect(worst[0] <= tolerance, name & " exp: " & $worst[0])
  expect(worst[1] <= tolerance, name & " general exp: " & $worst[1])
  expect(worst[2] <= tolerance, name & " dense exp: " & $worst[2])
  print name, ": exp ", worst[0], (if S is Separately: ", general " else:
    ", the general method, ") & $worst[1], ", dense ", worst[2],
    " (relative, per unit norm); tolerance ", tolerance

proc checkValues*[E; N: static[int]; G; C](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  table: C;
  name: string;
  allowance: float64
) {.untyped.} =
  ## checkValues computing the general method apart
  checkValues(l, m, table, name, allowance, Separately)

func mixed(x: uint64): uint64 =
  ## The finalizer of SplitMix64 (Steele, Lea and Flood, OOPSLA 2014)
  result = x + 0x9E3779B97F4A7C15'u64
  result = (result xor (result shr 30))*0xBF58476D1CE4E5B9'u64
  result = (result xor (result shr 27))*0x94D049BB133111EB'u64
  result = result xor (result shr 31)

func uniform*(site, a, b: int): float64 =
  ## A number in [-1, 1) for a site and two indices
  let h = mixed(
    uint64(site)*1000003'u64 + uint64(a)*7919'u64 + uint64(b) + 20261212'u64
  )
  float64(h shr 11)*(2.0/9007199254740992.0) - 1.0

func direction*[E; N: static[int]](
  m: typedesc[Matrix[E, N]];
  site, which: int
): Matrix[E, N] {.untyped.} =
  ## A general matrix of norm about N/2 for a site
  result = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N:
      let k = N*i + j
      result[i, j] = entry(
        E, 0.5*uniform(site, which, 2*k), 0.5*uniform(site, which, 2*k + 1)
      )

func pairing*[E; F; N: static[int]; G, H](
  a: TaggedMatrix[E, N, G];
  b: TaggedMatrix[F, N, H]
): float64 {.untyped.} =
  ## Re tr(a† b), in double precision
  result = 0.0
  for i in 0..<N:
    for j in 0..<N:
      let
        x = widened(a[i, j])
        y = widened(b[i, j])
      result += x.re*y.re + x.im*y.im

func gap*[E; F; N: static[int]; G, H](
  a: TaggedMatrix[E, N, G];
  b: TaggedMatrix[F, N, H]
): float64 {.untyped.} =
  ## |a - b|_F², in double precision
  result = 0.0
  for i in 0..<N:
    for j in 0..<N:
      let
        x = widened(a[i, j])
        y = widened(b[i, j])
      result += (x.re - y.re)*(x.re - y.re) + (x.im - y.im)*(x.im - y.im)

func blockTangent*[E; N, M: static[int]; G](
  x: TaggedMatrix[E, N, G];
  e: Matrix[E, N];
  twice: typedesc[Matrix[Complex[D], M]]
): Matrix[Complex[D], N] {.untyped.} =
  ## The tangent of e^x along e as the upper right block of the exponential
  ## of [[x, e], [0, x]], by the general method in double precision (Higham,
  ## Functions of Matrices (2008), Theorem 3.6)
  var b = default(Matrix[Complex[D], M])
  for i in 0..<N:
    for j in 0..<N:
      b[i, j] = widened(x[i, j])
      b[N + i, N + j] = widened(x[i, j])
      b[i, N + j] = widened(e[i, j])
  let big = exp(b)
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = big[i, N + j]

proc checkTangents*[E; N, M: static[int]; G; C](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  twice: typedesc[Matrix[Complex[D], M]];
  table: C;
  name: string;
  allowance: float64
) {.untyped.} =
  ## expTangent against the block exponential, relative to its norm per
  ## unit norm of x, and expCotangent against the adjoint identity
  ## Re tr(σ† T(x, e)) = Re tr(C(x, σ)† e), relative to |σ| |T|
  type T = TaggedMatrix[E, N, G]
  var
    x = l.newField(T)
    e = l.newField(Matrix[E, N])
    s = l.newField(Matrix[E, N])
    t = l.newField(Matrix[E, N])
    c = l.newField(Matrix[E, N])
  within Host:
    var
      v = x.view(WriteDiscard)
      w = e.view(WriteDiscard)
      q = s.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)
      v[n] = trusted(T, caseMatrix(Matrix[E, N], table[site mod table.len][0]))
      w[n] = direction(Matrix[E, N], site, 1)
      q[n] = direction(Matrix[E, N], site, 2)
  within Accelerator:
    let
      a = x.view(Read)
      b = e.view(Read)
      d = s.view(Read)
    var
      y = t.view(WriteDiscard)
      z = c.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      y[n] = expTangent(a[n], b[n])
      z[n] = expCotangent(a[n], d[n])
  var worst = [0.0, 0.0]
  within Host:
    let
      a = x.view(Read)
      b = e.view(Read)
      d = s.view(Read)
      y = t.view(Read)
      z = c.view(Read)
    for q in 0..<2:
      worst[q].reduce(max) for n in l.sites(Dense):
        let site = l.globalLinear(n, UnsetParity)
        let scale = max(1.0, size(table[site mod table.len][0]))
        if q == 0:
          let
            r = blockTangent(a[n], b[n], Matrix[Complex[D], M])
            error = gap(y[n], r)
          return sqrt(error/max(1.0, pairing(r, r)))/scale
        else:
          let
            left = pairing(d[n], y[n])
            right = pairing(z[n], b[n])
          return abs(left - right)/
            max(1.0, sqrt(pairing(d[n], d[n])*pairing(y[n], y[n])))/scale
  let tolerance = allowance*roundoff(E)
  expect(worst[0] <= tolerance, name & " tangent: " & $worst[0])
  expect(worst[1] <= tolerance, name & " cotangent: " & $worst[1])
  print name, ": tangent ", worst[0], ", cotangent ", worst[1],
    " (relative, per unit norm); tolerance ", tolerance

func repeatedPhase*[E; N: static[int]; G](u: TaggedMatrix[E, N, G]): bool {.
  untyped
.} =
  ## Whether two eigenvalues of the unitary u agree to 10⁻⁶
  let e = eigenphases(u)
  result = false
  for i in 0..<N:
    for j in i + 1..<N:
      let d = abs(widened(e.data[i]).re - widened(e.data[j]).re)
      if min(d, 2.0*PI - d) < 1e-6: result = true

func traceOf*[K: static[int]](flat: array[K, float64]; n: int): float64 =
  ## |tr| of an n by n reference
  var re, im = 0.0
  for i in 0..<n:
    re += flat[2*(n*i + i)]
    im += flat[2*(n*i + i) + 1]
  sqrt(re*re + im*im)

func complexReference*[K: static[int]](flat: array[K, float64]): bool =
  ## Whether a reference has imaginary parts beyond rounding
  result = false
  for k in 0..<K div 2:
    if abs(flat[2*k + 1]) > 1e-14*max(1.0, size(flat)): result = true

proc checkLogs*[E; N: static[int]; G; C](
  l: Lattice[RemixLanes];
  m: typedesc[TaggedMatrix[E, N, G]];
  table: C;
  name: string;
  allowance, derivativeAllowance: float64
) {.untyped.} =
  ## log against the reference logarithms of the table (projected onto the
  ## algebra for a group), skipping the cases without one, in packed and
  ## dense loops, the dense one against the packed one; for SU(n), n ≥ 3,
  ## where the principal logarithm is not in su(n), e^(log u) = u in both
  ## loops instead. logTangent through exp: e^x tangent at x = log m along
  ## logTangent(m, e) gives e back, with e = m y and y of the algebra for a
  ## group, except where the principal logarithm of a group element is not
  ## in its algebra. logCotangent by the adjoint identity, except for SU(n),
  ## n ≥ 3, in those cases where m also has a repeated eigenvalue, so that
  ## an eigenphase that the logarithm moves can equal one that it does not
  ## and it is not differentiable (tlogarithmscenter.nim checks the
  ## derivatives near there). Errors relative to the size of the reference,
  ## per unit of its norm.
  type
    T = TaggedMatrix[E, N, G]
    X = typeof(log(default(T)))
  var
    a = l.newField(T)
    e = l.newField(Matrix[E, N])
    s = l.newField(Matrix[E, N])
    packed = l.newField(X)
    dense = l.newField(X)
    t = l.newField(Matrix[E, N])
    back = l.newField(Matrix[E, N])
    c = l.newField(Matrix[E, N])
  within Host:
    var
      v = a.view(WriteDiscard)
      w = e.view(WriteDiscard)
      q = s.view(WriteDiscard)
    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, UnsetParity)
        flat = table[site mod table.len]
      when G is LieGroup:
        v[n] = trusted(T, caseMatrix(Matrix[E, N], flat[1]))
        let y = lieAlgebraProjection(
          direction(Matrix[E, N], site, 1), TaggedMatrix[E, N, G]
        )
        w[n] = general(v[n])*general(y)
      else:
        v[n] = caseMatrix(Matrix[E, N], flat[0])
        w[n] = direction(Matrix[E, N], site, 1)
      q[n] = direction(Matrix[E, N], site, 2)
  within Accelerator:
    let
      x = a.view(Read)
      d = e.view(Read)
      g = s.view(Read)
    var
      y = packed.view(WriteDiscard)
      z = t.view(WriteDiscard)
      b = back.view(WriteDiscard)
      r = c.view(WriteDiscard)
    parallel for n in l.sites(Packed):
      let k = log(x[n])
      y[n] = k
      z[n] = logTangent(x[n], d[n])
      b[n] = expTangent(k, logTangent(x[n], d[n]))
      r[n] = logCotangent(x[n], g[n])
  within Accelerator:
    let x = a.view(Read)
    var y = dense.view(WriteDiscard)
    parallel for n in l.sites(Dense): y[n] = log(x[n])
  var worst = [0.0, 0.0, 0.0, 0.0]
  within Host:
    let
      x = a.view(Read)
      d = e.view(Read)
      g = s.view(Read)
      y = packed.view(Read)
      w = dense.view(Read)
      z = t.view(Read)
      b = back.view(Read)
      r = c.view(Read)
    for q in 0..<4:
      worst[q].reduce(max) for n in l.sites(Dense):
        let
          site = l.globalLinear(n, UnsetParity)
          flat = table[site mod table.len]
          scale = max(1.0, size(flat[2]))
        when E is Real[D] or E is Real[S] or E is Real[H]:
          let defined = size(flat[2]) > 0.0 and not complexReference(flat[2])
        else:
          let defined = size(flat[2]) > 0.0
        if not defined: return 0.0
        when G is LieGroup:
          let reference = lieAlgebraProjection(
            caseMatrix(Matrix[E, N], flat[2]), TaggedMatrix[E, N, G]
          )
        else:
          let reference = caseMatrix(Matrix[E, N], flat[2])
        if q == 0:
          when G is SpecialUnitary[Fundamental] and N >= 3:
            if traceOf(flat[2], N) > 1e-6:
              # The principal logarithm is not in su(n): e^(log u) = u
              let u = general(x[n])
              return sqrt(gap(exp(y[n]), u)/max(1.0, gap(u, 0.0*u)))/scale
          let size2 = max(1.0, gap(reference, 0.0*reference))
          return sqrt(gap(y[n], reference)/size2)/scale
        elif q == 1:
          when G is SpecialUnitary[Fundamental] and N >= 3:
            if traceOf(flat[2], N) > 1e-6:
              # Moved and unmoved eigenphases can be close, where the
              # logarithm is ill-conditioned: e^(log u) = u for the dense one
              let u = general(x[n])
              return sqrt(gap(exp(w[n]), u)/max(1.0, gap(u, 0.0*u)))/scale
          let size2 = max(1.0, gap(reference, 0.0*reference))
          return sqrt(gap(w[n], y[n])/size2)/scale
        elif q == 2:
          when G is LieGroup:
            if traceOf(flat[2], N) > 1e-6: return 0.0
          return sqrt(gap(b[n], d[n])/max(1.0, gap(d[n], 0.0*d[n])))/scale
        else:
          when G is SpecialUnitary[Fundamental] and N >= 3:
            if traceOf(flat[2], N) > 1e-6 and repeatedPhase(x[n]): return 0.0
          let
            left = pairing(g[n], z[n])
            right = pairing(r[n], d[n])
          return abs(left - right)/
            max(1.0, sqrt(pairing(g[n], g[n])*pairing(z[n], z[n])))/scale
  let
    tolerance = allowance*roundoff(E)
    loose = derivativeAllowance*roundoff(E)
  expect(worst[0] <= tolerance, name & " log: " & $worst[0])
  expect(worst[1] <= tolerance, name & " dense: " & $worst[1])
  expect(worst[2] <= loose, name & " tangent: " & $worst[2])
  expect(worst[3] <= loose, name & " cotangent: " & $worst[3])
  print name, ": log ", worst[0], ", dense ", worst[1], ", tangent ",
    worst[2], ", cotangent ", worst[3],
    " (relative, per unit norm); tolerances ", tolerance, ", ", loose

template realOf*(e: typedesc): untyped {.untyped.} =
  ## The real numbers of e's precision
  typeof(norm2(default(e)))
