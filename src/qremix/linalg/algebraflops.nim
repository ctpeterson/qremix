#[
file: src/qremix/linalg/algebraflops.nim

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

## Operation counts of the algebra kernels, for the `...Flops` templates of
## the public modules: real floating-point operations per site, counted as
## the kernels of algebrakernels.nim and representationmaps.nim perform
## them, through the same sparse bases. A real add or multiply counts 1, a
## complex add 2, a real number times a complex one 2, a complex multiply 6
## (scalars.nim's helpers); a sign change, a conjugate, a copy or a product
## of two constants of the bases counts 0. Each count is a function of the
## tag S, the fundamental size n and whether the numbers are complex, and
## runs on the host. Not meant for applications.

import qremix/linalg/scalars
import qremix/linalg/algebrabases

func timesFlops(re, im: float64; complex: bool): int =
  ## Operations of algebrakernels' times(z, re, im)
  if not complex: 1
  elif re == 0.0 or im == 0.0: 2
  else: 6

func coordinatesCount*(
  group: GroupKind;
  n: int;
  antihermitian, complex: bool
): int =
  ## coordinatesInto of an n by n matrix
  let pairs = n*(n - 1) div 2

  if isReal(group):
    pairs*(if antihermitian: realTimesFlops(complex) else: addFlops(complex))
  elif group == SymplecticGroup:
    let
      h = n div 2
      half = h*(h - 1) div 2
    half*(if antihermitian: 8 else: 16) + 3*h
  else:
    2*pairs + 4*(n - 1) + (if group == UnitaryGroup: 1 else: 0)

func combinationCount*(group: GroupKind; n: int): int =
  ## combinationInto of n by n matrices
  let pairs = n*(n - 1) div 2

  if isReal(group): 2*pairs
  elif group == SymplecticGroup:
    let h = n div 2
    4*(h*(h - 1) div 2) + 3*h
  else:
    2*pairs + 4*(n - 1) + (if group == UnitaryGroup: 1 else: 0)

func projectionCount*(group: GroupKind; n: int; complex: bool): int =
  ## projectionInto of an n by n matrix
  let entry = addFlops(complex) + realTimesFlops(complex)

  if group == SymplecticGroup:
    let h = n div 2
    6*h*h*entry
  else:
    n*(n + 1) div 2*entry + (if group == SpecialUnitaryGroup: 2*n else: 0)

# The adjoint representation, through the sparse generators

func adjointGroupSparseCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  ## adjointGroupInto, for fundamental matrices of size N
  const
    group = groupKind(S)
    k = algebraDimensionOf(group, N)
  let
    a = addFlops(complex)
    m = multiplyFlops(complex)
  result = k*coordinatesCount(group, N, true, complex)
  for b in 0..<k:
    var t = default(SparseMatrix[N + 2])

    putGenerator(t, group, N, b)
    for e in 0..<t.count:
      result += N*(N + 1) div 2*
        (m + timesFlops(t.entries[e].re, t.entries[e].im, complex) + a)

func adjointAlgebraSparseCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  antihermitian, complex: bool
): int {.untyped.} =
  ## adjointAlgebraInto
  const
    group = groupKind(S)
    k = algebraDimensionOf(group, N)
  let a = addFlops(complex)
  result = k*coordinatesCount(group, N, antihermitian, complex)
  for b in 0..<k:
    var t = default(SparseMatrix[N + 2])

    putGenerator(t, group, N, b)
    for e in 0..<t.count:
      result += 2*N*(timesFlops(t.entries[e].re, t.entries[e].im, complex) + a)

func adjointAlgebraCotangentCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  ## adjointAlgebraCotangentInto
  const
    group = groupKind(S)
    k = algebraDimensionOf(group, N)
  let a = addFlops(complex)
  result = k*(k + combinationCount(group, N))
  for b in 0..<k:
    var t = default(SparseMatrix[N + 2])

    putGenerator(t, group, N, b)
    for e in 0..<t.count:
      result += 2*N*(timesFlops(t.entries[e].re, t.entries[e].im, complex) + a)

func adjointGroupTangentSparseCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  ## adjointGroupTangentInto
  const
    group = groupKind(S)
    k = algebraDimensionOf(group, N)
  let
    a = addFlops(complex)
    m = multiplyFlops(complex)
  result = k*coordinatesCount(group, N, true, complex)
  for b in 0..<k:
    var t = default(SparseMatrix[N + 2])

    putGenerator(t, group, N, b)
    for e in 0..<t.count:
      result += N*(N + 1) div 2*
        (2*m + 2*a + timesFlops(t.entries[e].re, t.entries[e].im, complex))

func adjointGroupCotangentCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  ## adjointGroupCotangentInto
  const
    group = groupKind(S)
    k = algebraDimensionOf(group, N)
  let step = realTimesFlops(complex) + addFlops(complex)
  result = k*k
  for a in 0..<k:
    var t = default(SparseMatrix[N + 2])

    putGenerator(t, group, N, a)
    for b in 0..<k:
      var s = default(SparseMatrix[N + 2])

      putGenerator(s, group, N, b)
      for e in 0..<t.count:
        for f in 0..<s.count:
          let
            x = t.entries[e]
            y = s.entries[f]
          result += step + timesFlops(x.re*y.re - x.im*y.im,
                                      x.re*y.im + x.im*y.re, complex)

# The two-index representations, through their sparse bases

func componentWeightOf(entry: BasisEntry): float64 =
  if entry.row < entry.column: 2.0*entry.re
  elif entry.row == entry.column: entry.re
  else: 0.0

func twoIndexSparseCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  map: int;
  complex: bool
): int {.untyped.} =
  ## The two-index kernels: map 0 twoIndexGroupInto, 1 its tangent, 2 its
  ## cotangent, 3 twoIndexAlgebraInto and 4 its cotangent
  const
    group = groupKind(S)
    kind = representationKind(S)
    k = representationSize(group, kind, N)
  let
    a = addFlops(complex)
    m = multiplyFlops(complex)
    r = realTimesFlops(complex)
  result = if map == 2 or map == 4: k*k*r else: 0
  for aa in 0..<k:
    var e = default(SparseMatrix[N + 2])

    putBasis(e, group, kind, N, aa)
    for bb in 0..<k:
      var f = default(SparseMatrix[N + 2])

      putBasis(f, group, kind, N, bb)
      for i in 0..<e.count:
        let weighted = componentWeightOf(e.entries[i]) != 0.0
        if map == 2 or map == 4 or weighted:
          if map < 2 or map == 3: result += r + a
          for j in 0..<f.count:
            case map
            of 0: result += m + r + a
            of 1: result += 2*m + r + 2*a
            of 2: result += m + r + a
            of 3:
              if f.entries[j].column == e.entries[i].column: result += r + a
              if f.entries[j].row == e.entries[i].row: result += r + a
            else:
              if f.entries[j].row == e.entries[i].column: result += r + a

# The kernels of representationkernels.nim, which the maps use for U(n),
# SU(n), O(n) and SO(n). A multiply by a constant ±1 counts 0.

func adjointStructuredCount*(
  group: GroupKind;
  n: int;
  tangent, complex: bool
): int =
  ## adjointStructuredInto, of Ad (GroupProduct) or of its derivative
  let
    pairs = n*(n - 1) div 2
    m = multiplyFlops(complex)
    a = addFlops(complex)
    product = if tangent: 2*m + a else: m
    realProduct = if tangent: 7 else: 3
    unitary = group == UnitaryGroup
  if isReal(group): return pairs*pairs*(2*product + a)
  # The pair columns, with their Cartan rows
  result = pairs*(pairs*(2*product + 4) + product + (n - 1)*(product + 8) +
                  (if unitary: 2 else: 0))
  # The off-diagonal rows of the Cartan columns
  result += pairs*(product + (n - 1)*(product + 8) + (if unitary: 2 else: 0))
  # Their Cartan rows
  result += n*n*realProduct
  for k in 1..<n + (if unitary: 1 else: 0):
    let central = k == n
    for l in 0..<n:
      result += (if central: n else: k) + (if central: 0 else: 2) + 1 +
        (if l > 0: 3 else: 0) + 1
    if unitary: result += 1

func commutatorEntryCount(
  complex: bool;
  kind, i, j, p, q: int
): int =
  ## commutatorEntry of representationkernels.nim
  let
    a = addFlops(complex)
    r = realTimesFlops(complex)
  if kind == 2:
    let k = i
    var d = 0.0
    if q < k: d = d + 1.0
    elif q == k: d = d - float64(k)
    if p < k: d = d - 1.0
    elif p == k: d = d + float64(k)
    return (if d != 0.0: 2 else: 0)
  result = r
  if q == j: result += a
  if q == i: result += a
  if p == i: result += a
  if p == j: result += a

func adjointAlgebraStructuredCount*(
  group: GroupKind;
  n: int;
  antihermitian, complex: bool
): int =
  ## adjointAlgebraStructuredInto
  let
    real = isReal(group)
    pairs = n*(n - 1) div 2
    step = if real: 1 else: 2
    cartans = if real: 0 else: n - 1
    k = (if real: pairs elif group == UnitaryGroup: n*n else: n*n - 1)
  result = 0
  for b in 0..<k:
    let
      kind =
        if b < step*pairs: (if real: 0 else: b mod 2)
        elif b < step*pairs + cartans: 2
        else: 3
      s = if kind < 2: b div step else: 0
      i = if kind < 2: pairRow(n, s) else: b - step*pairs + 1
      j = if kind < 2: pairColumn(n, s) else: 0
    if kind == 3: continue
    for p in 0..<n:
      for q in p + 1..<n:
        result += commutatorEntryCount(complex, kind, i, j, p, q)
        if not antihermitian:
          result += commutatorEntryCount(complex, kind, i, j, q, p)
        result += (if real: 1 else: 2)
    if not real:
      for l in 0..<n:
        result += commutatorEntryCount(complex, kind, i, j, l, l)
        if l > 0: result += 4
      if group == UnitaryGroup: result += 1

func adjointAlgebraSmallCount*(n: int; antihermitian: bool): int =
  ## adjointAlgebraSmallInto: the coordinates, and for su(3) 48 multiplies
  ## and 4 adds of the structure constants
  coordinatesCount(SpecialUnitaryGroup, n, antihermitian, true) +
    (if n == 3: 52 else: 0)

func twoIndexStructuredCount*(
  representation: RepresentationKind;
  n, map: int;
  complex: bool
): int =
  ## twoIndexStructuredInto (map 0, or 1 for its derivative) and
  ## twoIndexAlgebraStructuredInto (map 3)
  let
    a = addFlops(complex)
    m = multiplyFlops(complex)
    r = realTimesFlops(complex)
    symmetric = representation == SymmetricRepresentation
    product = if map == 1: 2*m + a else: m
  result = 0
  for i in 1..<n:
    for j in 0..<i:
      for k in 1..<n:
        for l in 0..<k:
          if map == 3:
            if i == k: result += a
            if i == l: result += a
            if j == l: result += a
            if j == k: result += a
          else: result += 2*product + a
      if symmetric:
        for d in 0..<n:
          if map == 3:
            result += r + (if i == d: a else: 0) + (if j == d: a else: 0)
          else: result += product + r
  if symmetric:
    for e in 0..<n:
      for k in 1..<n:
        for l in 0..<k:
          if map == 3:
            result += r + (if e == k: a else: 0) + (if e == l: a else: 0)
          else: result += product + r
      for d in 0..<n:
        if map == 3: result += (if e == d: r else: 0)
        else: result += product

# The counts of the maps of representationmaps.nim, which fork as they do

func adjointGroupCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  const group = groupKind(S)
  when group == SymplecticGroup: adjointGroupSparseCount(size, S, complex)
  else: adjointStructuredCount(group, N, false, complex)

func adjointGroupTangentCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  const group = groupKind(S)
  when group == SymplecticGroup:
    adjointGroupTangentSparseCount(size, S, complex)
  else: adjointStructuredCount(group, N, true, complex)

func adjointAlgebraCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  antihermitian, complex: bool
): int {.untyped.} =
  const group = groupKind(S)
  when group == SymplecticGroup:
    adjointAlgebraSparseCount(size, S, antihermitian, complex)
  elif group == SpecialUnitaryGroup and N <= 3:
    adjointAlgebraSmallCount(N, antihermitian)
  else: adjointAlgebraStructuredCount(group, N, antihermitian, complex)

func twoIndexCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  map: int;
  complex: bool
): int {.untyped.} =
  const group = groupKind(S)
  when group == UnitaryGroup or group == SpecialUnitaryGroup:
    if map == 0 or map == 1 or map == 3:
      twoIndexStructuredCount(representationKind(S), N, map, complex)
    else: twoIndexSparseCount(size, S, map, complex)
  else: twoIndexSparseCount(size, S, map, complex)

# One count for each map, which forks on the representation of tag S

func representGroupCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  const kind = representationKind(S)
  when kind == FundamentalRepresentation: 0
  elif kind == AdjointRepresentation: adjointGroupCount(size, S, complex)
  else: twoIndexCount(size, S, 0, complex)

func representGroupTangentCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  const kind = representationKind(S)
  when kind == FundamentalRepresentation: 0
  elif kind == AdjointRepresentation: adjointGroupTangentCount(size, S, complex)
  else: twoIndexCount(size, S, 1, complex)

func representGroupCotangentCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  const kind = representationKind(S)
  when kind == FundamentalRepresentation: 0
  elif kind == AdjointRepresentation:
    adjointGroupCotangentCount(size, S, complex)
  else: twoIndexCount(size, S, 2, complex)

func representAlgebraCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  antihermitian, complex: bool
): int {.untyped.} =
  const kind = representationKind(S)
  when kind == FundamentalRepresentation: 0
  elif kind == AdjointRepresentation:
    adjointAlgebraCount(size, S, antihermitian, complex)
  else: twoIndexCount(size, S, 3, complex)

func representAlgebraCotangentCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  const kind = representationKind(S)
  when kind == FundamentalRepresentation: 0
  elif kind == AdjointRepresentation:
    adjointAlgebraCotangentCount(size, S, complex)
  else: twoIndexCount(size, S, 4, complex)

# The public maps of algebraprojections.nim

func fundamentalCoordinatesCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  ## fundamentalCoordinatesInto: the coordinates of a matrix of any
  ## representation
  const
    group = groupKind(S)
    kind = representationKind(S)
  result = coordinatesCount(group, N, false, complex)
  when kind != FundamentalRepresentation:
    result += representAlgebraCotangentCount(size, S, complex) +
      algebraDimensionOf(group, N)

func algebraProjectionCount*[N: static[int]; S](
  size: typedesc[Dimension[N]];
  tag: typedesc[S];
  complex: bool
): int {.untyped.} =
  ## algebraProjectionInto
  const
    group = groupKind(S)
    kind = representationKind(S)
  when kind == FundamentalRepresentation: projectionCount(group, N, complex)
  else:
    fundamentalCoordinatesCount(size, S, complex) + combinationCount(group, N) +
      representAlgebraCount(size, S, true, complex)
