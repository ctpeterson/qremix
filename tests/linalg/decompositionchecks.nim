#[
file: tests/linalg/decompositionchecks.nim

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

## What the tests of the decompositions share: a tally of failed checks,
## matrices from the tables of decompositioncases.nim at any precision,
## distances in double precision, and checkSites, which evaluates a site
## function in Packed and in Dense loops on the accelerator and measures
## each result on the host.

import qremix
import qremix/linalg/basics
import decompositioncases

import std/math

type Tally = ref object
  failed: int

let tally = Tally(failed: 0)

proc failures*(): int =
  ## The checks that failed so far
  tally.failed

proc expect*(ok: bool; what: string) =
  ## Count and report a failed check
  if not ok:
    print "FAILED: ", what
    inc tally.failed

proc report*(name: string; error, tolerance: float64) =
  ## Print an error with its tolerance, and count it if it is larger
  print "  ", name, ": ", error, " (tolerance ", tolerance, ")"
  expect(error <= tolerance, name & ": " & $error & " > " & $tolerance)

func entry*[P: static[int]](
  t: typedesc[Real[P]];
  re, im: float64
): Real[P] {.untyped, acceleratorInline.} =
  convertPrecision(Real[P], makeReal[D](re))

func entry*[P: static[int]](
  t: typedesc[Complex[P]];
  re, im: float64
): Complex[P] {.untyped, acceleratorInline.} =
  convertPrecision(Complex[P], makeComplex[D](re, im))

func entry*[P, L: static[int]](
  t: typedesc[Word[Real[P], L]];
  re, im: float64
): Word[Real[P], L] {.untyped.} =
  ## The same number in every lane
  result = default(Word[Real[P], L])
  for i in 0..<L: result.data[i] = entry(Real[P], re, im)

func entry*[P, L: static[int]](
  t: typedesc[PackedComplex[P, L]];
  re, im: float64
): PackedComplex[P, L] {.untyped.} =
  result = default(PackedComplex[P, L])
  for i in 0..<L: putLane(result, i, entry(Complex[P], re, im))

func widened*[P: static[int]](x: Real[P]): Complex[D] {.untyped.} =
  makeComplex[D](convertPrecision(Real[D], x).value, 0)

func widened*[P: static[int]](x: Complex[P]): Complex[D] {.untyped.} =
  convertPrecision(Complex[D], x)

func roundoff*[P: static[int]](t: typedesc[Real[P]]): float64 =
  ## The unit roundoff of P
  precisionEpsilon(P)

func roundoff*[P: static[int]](t: typedesc[Complex[P]]): float64 =
  precisionEpsilon(P)

func exponentRange*[P: static[int]](t: typedesc[Real[P]]): float64 =
  ## The decimal exponents of sizes that P represents, with a margin
  when P == H: 4.0 elif P == S: 30.0 else: 290.0

func exponentRange*[P: static[int]](t: typedesc[Complex[P]]): float64 =
  exponentRange(Real[P])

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

func realCaseMatrix*[E; N: static[int]; K: static[int]](
  m: typedesc[Matrix[E, N]];
  flat: array[K, float64]
): Matrix[E, N] {.untyped.} =
  ## A matrix from its real entries row by row
  result = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = entry(E, flat[N*i + j], 0.0)

func referenceEntry*[K: static[int]](
  flat: array[K, float64];
  n, i, j: int
): Complex[D] =
  ## Entry i, j of an n by n reference matrix
  let k = 2*(n*i + j)
  makeComplex[D](flat[k], flat[k + 1])

func distance*[E; N: static[int]; G; K: static[int]](
  a: TaggedMatrix[E, N, G];
  flat: array[K, float64]
): float64 {.untyped.} =
  ## |a - r| for the reference r, in the Frobenius norm
  result = 0.0
  for i in 0..<N:
    for j in 0..<N:
      result += norm2(widened(a[i, j]) - referenceEntry(flat, N, i, j)).toDouble
  result = sqrt(result)

func realDistance*[E; N: static[int]; G; K: static[int]](
  a: TaggedMatrix[E, N, G];
  flat: array[K, float64]
): float64 {.untyped.} =
  ## |a - r| for a reference r of real numbers only
  result = 0.0
  for i in 0..<N:
    for j in 0..<N:
      let d = widened(a[i, j]) - makeComplex[D](flat[N*i + j], 0.0)
      result += norm2(d).toDouble
  result = sqrt(result)

func widenedMatrix*[E; N: static[int]; G](
  a: TaggedMatrix[E, N, G]
): Matrix[Complex[D], N] {.untyped.} =
  ## a as a General matrix of Complex[D], for real a too
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N: result[i, j] = widened(a[i, j])

func size*[K: static[int]](flat: array[K, float64]): float64 =
  ## The Euclidean norm of a table row
  var total = 0.0
  for x in flat: total += x*x
  sqrt(total)

func matrixSize*[E; N: static[int]; G](a: TaggedMatrix[E, N, G]): float64 {.
  untyped
.} =
  ## The Frobenius norm, in double precision
  result = 0.0
  for i in 0..<N:
    for j in 0..<N: result += norm2(widened(a[i, j])).toDouble
  result = sqrt(result)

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

func unitarityError*[E; N: static[int]; G](u: TaggedMatrix[E, N, G]): float64 {.
  untyped
.} =
  ## |u† u - 1|, in double precision
  result = 0.0
  for i in 0..<N:
    for j in 0..<N:
      var s = makeComplex[D](if i == j: -1.0 else: 0.0, 0.0)

      for k in 0..<N: s = s + conj(widened(u[k, i]))*widened(u[k, j])
      result += norm2(s).toDouble
  result = sqrt(result)

func mixed(x: uint64): uint64 =
  ## The finalizer of SplitMix64 (Steele, Lea and Flood, OOPSLA 2014)
  result = x + 0x9E3779B97F4A7C15'u64
  result = (result xor (result shr 30))*0xBF58476D1CE4E5B9'u64
  result = (result xor (result shr 27))*0x94D049BB133111EB'u64
  result = result xor (result shr 31)

func uniform*(site, a, b: int): float64 {.acceleratorInline.} =
  ## A number in [-1, 1) for a site and two indices
  let h = mixed(
    uint64(site)*1000003'u64 + uint64(a)*7919'u64 + uint64(b) + 20261213'u64
  )
  float64(h shr 11)*(2.0/9007199254740992.0) - 1.0

func direction*[E; N: static[int]](
  m: typedesc[Matrix[E, N]];
  site, which: int
): Matrix[E, N] {.untyped, acceleratorInline.} =
  ## A matrix of entries in [-1/2, 1/2) for a site
  result = default(Matrix[E, N])
  for i in 0..<N:
    for j in 0..<N:
      let k = N*i + j
      result[i, j] = entry(
        E, 0.5*uniform(site, which, 2*k), 0.5*uniform(site, which, 2*k + 1)
      )

func flagged*(flags: float64; bit: int): bool =
  ## Whether a flag of decompositioncases.nim is set
  (int(flags) and bit) != 0

template skipped*(e, n, site: untyped; power = 1): bool {.untyped.} =
  ## Whether e cannot hold the case of size n at a site, or its power
  abs(float64(power)*casesScale(Size[n])[site mod casesScale(Size[n]).len][0]) >
    exponentRange(e)

template row*(t, site: untyped): untyped {.untyped.} =
  ## The row of a table for the case at a site
  t[site mod t.len]

template usable*(e, n, site, bits: untyped; power = 1): bool {.untyped.} =
  ## Whether the case at a site has the flags bits, and e holds its power
  not skipped(e, n, site, power) and
    (int(row(casesFlags(Size[n]), site)[0]) and bits) == bits

template largest*(n, site: untyped): float64 {.untyped.} =
  ## The largest singular value of the case at a site
  row(casesSingularValues(Size[n]), site)[0]

template hermitianSkipped*(e, n, site: untyped): bool {.untyped.} =
  ## Whether e cannot hold the Hermitian case of size n at a site
  block:
    let entries = row(casesHermitianInput(Size[n]), site)
    var largest = 0.0

    for v in entries: largest = max(largest, abs(v))
    largest > 0.0 and abs(log10(largest)) > exponentRange(e)

template hermitianFlagged*(n, site, bits: untyped): bool {.untyped.} =
  ## Whether the Hermitian case at a site has the flags bits
  (int(row(casesHermitianFlags(Size[n]), site)[0]) and bits) == bits

template condition*(n, site: untyped): float64 {.untyped.} =
  ## The condition number of the case at a site, at least 1
  max(1.0, row(casesCondition(Size[n]), site)[0])

template scaled*(n, site, m: untyped): untyped {.untyped.} =
  ## m times the largest singular value of the case at a site, or m for zero
  m*(if largest(n, site) > 0.0: largest(n, site) else: 1.0)

func wrapped*(x: Complex[D]): Complex[D] =
  ## x with its imaginary part in [-π, π]: the difference of two logarithms
  makeComplex[D](x.re, x.im - 2*PI*round(x.im/(2*PI)))

type CaseKind* = enum
  ## The matrices of a field of cases: general ones, Hermitian ones, and
  ## numpy's projections of the general ones on U(N), SU(N), SO(N) and
  ## Sp(N)
  GeneralCases, HermitianCases, UnitaryCases, SpecialUnitaryCases,
    RotationCases, SymplecticCases

proc fillCases*[E; N: static[int]](
  l: Lattice[RemixLanes];
  m: typedesc[Matrix[E, N]];
  kind: CaseKind
): Field[Matrix[E, N]] {.untyped.} =
  ## A field of the matrices of decompositioncases.nim of that kind, case
  ## after case in the order of the sites
  result = l.newField(Matrix[E, N])
  within Host:
    var v = result.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, UnsetParity)

      v[n] =
        case kind
        of HermitianCases:
          caseMatrix(Matrix[E, N], row(casesHermitianInput(Size[N]), site))
        of UnitaryCases:
          caseMatrix(Matrix[E, N], row(casesPolar(Size[N]), site))
        of SpecialUnitaryCases:
          caseMatrix(Matrix[E, N], row(casesSpecialUnitary(Size[N]), site))
        of RotationCases:
          realCaseMatrix(Matrix[E, N],
                         row(casesSpecialOrthogonal(Size[N]), site))
        of SymplecticCases:
          caseMatrix(Matrix[E, N], row(casesSymplectic(Size[N]), site))
        else: caseMatrix(Matrix[E, N], row(casesInput(Size[N]), site))

func finite*[E; N: static[int]](x: Matrix[E, N]): bool {.untyped.} =
  ## Whether every number of x is finite
  result = true
  for i in 0..<N:
    for j in 0..<N:
      let z = widened(x[i, j])
      if not (abs(z.re) < Inf and abs(z.im) < Inf): result = false

template difference*(fn, a, dm: untyped): untyped {.untyped.} =
  ## The derivative of fn at a along dm by fourth-order central differences
  ## with a step of 10⁻⁴, for a and dm of size about 1
  block:
    let h = 1e-4

    (8.0*(fn(a + h*dm) - fn(a - h*dm)) -
      (fn(a + (2.0*h)*dm) - fn(a - (2.0*h)*dm)))*(1.0/(12.0*h))

proc checkSites*[M, R, F](
  l: Lattice[RemixLanes];
  input: Field[M];
  check: typedesc[F];
  output: typedesc[R]
): float64 {.untyped.} =
  ## The largest error, over the sites of every rank, of apply(F, x), a site
  ## function of the x of input with a value of type R, evaluated in Packed
  ## and in Dense loops on the accelerator: errorOf(F, site, x, y) measures
  ## each value y on the host, for x at the site of global number site.
  var
    packed = l.newField(R)
    dense = l.newField(R)
    worstPacked = 0.0
    worstDense = 0.0

  within Accelerator:
    let a = input.view(Read)
    var b = packed.view(WriteDiscard)

    parallel for n in l.sites(Packed): b[n] = apply(F, a[n])
  within Accelerator:
    let a = input.view(Read)
    var b = dense.view(WriteDiscard)

    parallel for n in l.sites(Dense): b[n] = apply(F, a[n])
  within Host:
    let
      a = input.view(Read)
      b = packed.view(Read)
      c = dense.view(Read)

    worstPacked.reduce(max) for n in l.sites(Dense):
      return errorOf(F, l.globalLinear(n, UnsetParity), a[n], b[n])
    worstDense.reduce(max) for n in l.sites(Dense):
      return errorOf(F, l.globalLinear(n, UnsetParity), a[n], c[n])
  max(worstPacked, worstDense)
