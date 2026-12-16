#[
file: tests/linalg/vendorcases.nim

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

## Matrices with known inverses, determinants, eigenvalues and singular values,
## for the tests of the vendor routines. At each site, a = R(u) diag(d) R(w),
## where R(x) = 1 - 2 x x†/|x|² is a Householder reflection (Householder,
## J. ACM 5 (1958) 339), Hermitian and unitary, with determinant -1. So
## a⁻¹ = R(w) diag(1/d) R(u), det a = d₀ d₁ ... d₍ₙ₋₁₎, the singular values of a
## are the |dₖ|, and R(u) diag(d) R(u) with real d has eigenvalues d and
## eigenvectors the columns of R(u). The vectors and the diagonal come from a
## hash of the global site and the indices, so every rank and backend makes
## the same matrices.

import qremix

import std/math

const
  Phases* = 0 ## dₖ of modulus in [1/2, 3/2] and random phase or sign
  Spectrum* = 1 ## ascending real dₖ, scaled by 10⁻⁶, 1 or 10⁶
  Singular* = 2 ## descending dₖ ≥ 0 with a zero, scaled by 10⁻⁶, 1 or 10⁶
  NarrowSpectrum* = 3 ## as Spectrum, scaled by 1/8, 1 or 8, for half
  NarrowSingular* = 4 ## as Singular, scaled by 1/8, 1 or 8
  UnitPhases* = 5 ## as Phases, of modulus 1: a is unitary (orthogonal)

func mixed(x: uint64): uint64 {.acceleratorInline.} =
  # The finalizer of SplitMix64 (Steele, Lea and Flood, OOPSLA 2014)
  result = x + 0x9E3779B97F4A7C15'u64
  result = (result xor (result shr 30))*0xBF58476D1CE4E5B9'u64
  result = (result xor (result shr 27))*0x94D049BB133111EB'u64
  result = result xor (result shr 31)

func uniform*(site, a, b: int): float64 {.acceleratorInline.} =
  ## A number in [-1, 1) for a site and two indices
  let h = mixed(
    uint64(site)*1000003'u64 + uint64(a)*7919'u64 + uint64(b) + 20261212'u64
  )
  float64(h shr 11)*(2.0/9007199254740992.0) - 1.0

func scaleAt(site, kind: int): float64 {.acceleratorInline.} =
  ## Large, ordinary and tiny matrices
  let wide = kind == Spectrum or kind == Singular
  case site mod 3
  of 0: (if wide: 1.0e-6 else: 0.125)
  of 1: 1.0
  else: (if wide: 1.0e6 else: 8.0)

func singularAt*(site: int): bool {.acceleratorInline.} =
  ## Sites whose matrices have a zero last column
  site mod 7 == 3

func degenerateAt*(site: int): bool {.acceleratorInline.} =
  ## Sites whose eigenvalues or singular values come in equal pairs
  site mod 5 == 1

type
  Reflected* = object
    ## R(u) diag(d) R(w) at a site, or with inverted, R(w) diag(1/d) R(u)
    site, first, second, kind, n: int
    complex, inverted: bool
    uu, ww: float64
    alpha: Complex[D] ## Σ conj(uₖ) dₖ wₖ

func vectorEntry*(
  site, which, i: int;
  complex: bool
): Complex[D] {.acceleratorInline.} =
  makeComplex[D](
    uniform(site, which, 2*i), if complex: uniform(site, which, 2*i + 1) else: 0
  )

func distance*(x, y: Complex[D]): Real[D] {.acceleratorInline.} =
  sqrt(norm2(x - y))

func reciprocal*(z: Complex[D]): Complex[D] {.acceleratorInline.} =
  conj(z)/norm2(z)

func diagonalAt*(
  site, kind, n, k: int;
  complex: bool
): Complex[D] {.acceleratorInline.} =
  ## dₖ at a site
  case kind
  of Phases, UnitPhases:
    # A point of the unit circle without trigonometry
    let
      size = if kind == UnitPhases: 1.0 else: 1.0 + 0.5*uniform(site, 101, k)
      t = uniform(site, 102, k)
    if complex:
      makeComplex[D](size*(1 - t*t)/(1 + t*t), size*2*t/(1 + t*t))
    else: makeComplex[D](if t < 0: -size else: size, 0)
  of Spectrum, NarrowSpectrum:
    let
      place = if degenerateAt(site): float64(k div 2) else: float64(k)
      shift = 0.4*uniform(site, 103, k div 2) - 0.5*float64(n)
    makeComplex[D](scaleAt(site, kind)*(place + shift), 0)
  else:
    let place = if degenerateAt(site): float64(k div 2) else: float64(k)
    if k == n - 1: makeComplex[D](0, 0)
    else:
      makeComplex[D](
        scaleAt(site, kind)*
          (float64(n) - place + 0.4*uniform(site, 104, k div 2)),
        0
      )

func reflected*(
  site, first, second, kind, n: int;
  complex, inverted: bool
): Reflected {.acceleratorInline.} =
  ## The scalars of R(u) diag(d) R(w) for the vectors numbered first and
  ## second
  result = Reflected(
    site: site, first: first, second: second, kind: kind, n: n,
    complex: complex, inverted: inverted, uu: 0, ww: 0,
    alpha: makeComplex[D](0, 0)
  )
  let
    u = if inverted: second else: first
    w = if inverted: first else: second
  for k in 0..<n:
    let
      x = vectorEntry(site, u, k, complex)
      y = vectorEntry(site, w, k, complex)
      d = diagonalAt(site, kind, n, k, complex)
    result.uu += norm2(x).toDouble
    result.ww += norm2(y).toDouble
    result.alpha =
      result.alpha + conj(x)*(if inverted: reciprocal(d) else: d)*y

func entry*(r: Reflected; i, j: int): Complex[D] {.acceleratorInline.} =
  ## Entry i, j of the matrix
  let
    u = if r.inverted: r.second else: r.first
    w = if r.inverted: r.first else: r.second
    di = diagonalAt(r.site, r.kind, r.n, i, r.complex)
    dj = diagonalAt(r.site, r.kind, r.n, j, r.complex)
    ui = vectorEntry(r.site, u, i, r.complex)
    uj = vectorEntry(r.site, u, j, r.complex)
    wi = vectorEntry(r.site, w, i, r.complex)
    wj = vectorEntry(r.site, w, j, r.complex)
    d = if r.inverted: reciprocal(di) else: di
    e = if r.inverted: reciprocal(dj) else: dj
    t = conj(uj)*e - (2/r.ww)*r.alpha*conj(wj)
    reflection = (if i == j: makeComplex[D](1, 0) else: makeComplex[D](0, 0)) -
      (2/r.ww)*wi*conj(wj)
  d*reflection - (2/r.uu)*ui*t

func determinantAt*(
  site, kind, n: int;
  complex: bool
): Complex[D] {.acceleratorInline.} =
  ## d₀ d₁ ... d₍ₙ₋₁₎
  result = makeComplex[D](1, 0)
  for k in 0..<n: result = result*diagonalAt(site, kind, n, k, complex)

func asElement*[P: static[int]](
  t: typedesc[Real[P]];
  z: Complex[D]
): Real[P] {.acceleratorInline.} =
  convertPrecision(Real[P], makeReal[D](z.re))

func asElement*[P: static[int]](
  t: typedesc[Complex[P]];
  z: Complex[D]
): Complex[P] {.acceleratorInline.} =
  convertPrecision(Complex[P], z)

func widened*[P: static[int]](x: Real[P]): Complex[D] {.acceleratorInline.} =
  makeComplex[D](convertPrecision(Real[D], x).value, 0)

func widened*[P: static[int]](x: Complex[P]): Complex[D] {.acceleratorInline.} =
  convertPrecision(Complex[D], x)

func isComplex*[P: static[int]](t: typedesc[Real[P]]): bool = false

func isComplex*[P: static[int]](t: typedesc[Complex[P]]): bool = true

func epsilon*[P: static[int]](t: typedesc[Real[P]]): float64 =
  ## The relative precision of P
  when P == H: 9.8e-4
  elif P == S: 1.2e-7
  else: 2.3e-16

func epsilon*[P: static[int]](t: typedesc[Complex[P]]): float64 =
  epsilon(Real[P])

proc fill*[E; N: static[int]; G](
  a: var Field[TaggedMatrix[E, N, G]];
  first, second, kind: int;
  singular: bool
) {.untyped.} =
  ## a = R(u) diag(d) R(w), with a zero last column where singularAt, if
  ## singular
  let
    l = a.lattice
    parity = a.parity
    complex = isComplex(E)
  within Accelerator:
    var x = a.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let
        site = l.globalLinear(n, parity)
        r = reflected(site, first, second, kind, N, complex, false)
        zero = singular and singularAt(site)
      for i in 0..<N:
        for j in 0..<N:
          if zero and j == N - 1:
            x[n][i, j] = asElement(E, makeComplex[D](0, 0))
          else: x[n][i, j] = asElement(E, entry(r, i, j))

proc fill*[E; N: static[int]](
  b: var Field[Vector[E, N]];
  which: int
) {.untyped.} =
  ## b = u, the vector numbered which
  let
    l = b.lattice
    parity = b.parity
    complex = isComplex(E)
  within Accelerator:
    var x = b.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, parity)
      for i in 0..<N:
        x[n][i] = asElement(E, vectorEntry(site, which, i, complex))

func largest*(
  site, kind, n: int;
  complex: bool
): float64 {.acceleratorInline.} =
  ## The largest |dₖ|
  result = 0
  for k in 0..<n:
    result = max(result, norm2(diagonalAt(site, kind, n, k, complex)).toDouble)
  result = sqrt(result)

proc singularSites*(l: Lattice[RemixLanes]): int =
  ## The sites of all ranks where singularAt
  result = 0
  for site in 0..<l.globalSites:
    if singularAt(site): inc result

proc fill*[E; N, K: static[int]; G](
  a: var Field[Vector[TaggedMatrix[E, N, G], K]];
  first, second, kind: int;
  singular: bool
) {.untyped.} =
  ## Matrix k is R(u) diag(d) R(w) for the vectors numbered first + 2 k and
  ## second + 2 k. If singular, matrix 1 has a zero last column where
  ## singularAt.
  let
    l = a.lattice
    parity = a.parity
    complex = isComplex(E)
  within Accelerator:
    var x = a.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, parity)
      for k in 0..<K:
        let
          r = reflected(
            site, first + 2*k, second + 2*k, kind, N, complex, false
          )
          zero = singular and singularAt(site) and k == 1
        var m = default(TaggedMatrix[E, N, G])
        for i in 0..<N:
          for j in 0..<N:
            if zero and j == N - 1: m[i, j] = asElement(E, makeComplex[D](0, 0))
            else: m[i, j] = asElement(E, entry(r, i, j))
        x[n][k] = m

proc fill*[E; N, K: static[int]](
  b: var Field[Vector[Vector[E, N], K]];
  which: int
) {.untyped.} =
  ## Vector k is the one numbered which + k.
  let
    l = b.lattice
    parity = b.parity
    complex = isComplex(E)
  within Accelerator:
    var x = b.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      let site = l.globalLinear(n, parity)
      for k in 0..<K:
        var v = default(Vector[E, N])
        for i in 0..<N:
          v[i] = asElement(E, vectorEntry(site, which + k, i, complex))
        x[n][k] = v
