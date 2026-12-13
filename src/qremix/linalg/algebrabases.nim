#[
file: src/qremix/linalg/algebrabases.nim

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

## The descriptions under the algebra modules: the kind of group and
## representation that a tag names, the sizes that follow from them, which
## the compiler folds into constants, and the bases of the Lie algebras and
## of the two-index representation spaces as sparse matrices. The linalg
## modules import it; it is not meant for applications.
##
## The bases are those of Grid (https://github.com/paboyle/Grid): Grid's
## generators of SU(n) and Sp(2n) in `GaugeGroup.h`, `SUn.impl.h` and
## `Sp2n.impl.h`, times i, and Grid's bases of the two-index representations
## in `GaugeGroupTwoIndex.h`, in the same order. They are written here from
## the mathematics; see ATTRIBUTION.md. The orthogonal groups, which Grid does
## not have, take the real antisymmetric generators of SU(n), and the unitary
## groups add i/sqrt(2n) times the unit matrix to those of SU(n).

import qremix/field/tensors
import qremix/field/groups

import qremix/backend/devicemath

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

type
  GroupKind* = enum
    ## The group that a tag names. SpecialSymplectic is Symplectic.
    OrthogonalGroup
    SpecialOrthogonalGroup
    UnitaryGroup
    SpecialUnitaryGroup
    SymplecticGroup

  RepresentationKind* = enum
    ## The representation that a tag names
    FundamentalRepresentation
    AdjointRepresentation
    SymmetricRepresentation
    AntisymmetricRepresentation

  Dimension*[K: static[int]] = object
    ## A size computed at compile time, carried into a type: the dimension of
    ## an algebra, for example

  BasisEntry* = object
    ## One nonzero entry of a sparse matrix
    row*, column*: int
    re*, im*: float64

  SparseMatrix*[K: static[int]] = object
    ## At most K nonzero entries, the first count of them in use
    count*: int
    entries*: array[K, BasisEntry]

# The kind of a tag, and the sizes that follow, are templates, so that the
# compiler folds them into constants without evaluating a routine: Nimony
# compiles and runs a program for each constant that calls a routine, which
# costs seconds. Overloads match the tag's pattern, since a bare generic such
# as SpecialUnitary does not work with `is`.

template groupKind*[R](t: typedesc[Orthogonal[R]]): GroupKind =
  OrthogonalGroup

template groupKind*[R](t: typedesc[SpecialOrthogonal[R]]): GroupKind =
  SpecialOrthogonalGroup

template groupKind*[R](t: typedesc[Unitary[R]]): GroupKind = UnitaryGroup

template groupKind*[R](t: typedesc[SpecialUnitary[R]]): GroupKind =
  SpecialUnitaryGroup

template groupKind*[R](t: typedesc[Symplectic[R]]): GroupKind =
  SymplecticGroup

template groupKind*[R](t: typedesc[SpecialSymplectic[R]]): GroupKind =
  SymplecticGroup

template groupKind*[G](t: typedesc[Algebra[G]]): GroupKind {.untyped.} =
  groupKind(G)

template representationKind*(
  t: typedesc[Fundamental]
): RepresentationKind =
  FundamentalRepresentation

template representationKind*(t: typedesc[Adjoint]): RepresentationKind =
  AdjointRepresentation

template representationKind*(
  t: typedesc[TwoIndexSymmetric]
): RepresentationKind =
  SymmetricRepresentation

template representationKind*(
  t: typedesc[TwoIndexAntisymmetric]
): RepresentationKind =
  AntisymmetricRepresentation

template representationKind*[R](
  t: typedesc[Orthogonal[R]]
): RepresentationKind {.untyped.} =
  representationKind(R)

template representationKind*[R](
  t: typedesc[SpecialOrthogonal[R]]
): RepresentationKind {.untyped.} =
  representationKind(R)

template representationKind*[R](
  t: typedesc[Unitary[R]]
): RepresentationKind {.untyped.} =
  representationKind(R)

template representationKind*[R](
  t: typedesc[SpecialUnitary[R]]
): RepresentationKind {.untyped.} =
  representationKind(R)

template representationKind*[R](
  t: typedesc[Symplectic[R]]
): RepresentationKind {.untyped.} =
  representationKind(R)

template representationKind*[R](
  t: typedesc[SpecialSymplectic[R]]
): RepresentationKind {.untyped.} =
  representationKind(R)

template representationKind*[G](
  t: typedesc[Algebra[G]]
): RepresentationKind {.untyped.} =
  representationKind(G)

# Sizes, as expressions of the kinds and the size n of the defining
# matrices. isReal and isSpecial also serve at run time.

template isReal*(group: GroupKind): bool =
  ## Whether the matrices of the group and its representations are real
  group == OrthogonalGroup or group == SpecialOrthogonalGroup

template isSpecial*(group: GroupKind): bool =
  ## Whether the group's fundamental matrices have determinant one, which
  ## for the symplectic groups needs no check of its own
  group == SpecialOrthogonalGroup or group == SpecialUnitaryGroup

template algebraDimensionOf*(group, n: untyped): untyped =
  ## The dimension of the Lie algebra of the group of n by n matrices
  (when isReal(group): n*(n - 1) div 2
   elif group == UnitaryGroup: n*n
   elif group == SpecialUnitaryGroup: n*n - 1
   else: n*(n + 1) div 2)

template representationSize*(group, representation, n: untyped): untyped =
  ## The size of the matrices of a representation of the group of n by n
  ## matrices
  (when representation == FundamentalRepresentation: n
   elif representation == AdjointRepresentation:
     algebraDimensionOf(group, n)
   elif representation == SymmetricRepresentation:
     (when isReal(group): n*(n + 1) div 2 - 1 else: n*(n + 1) div 2)
   else:
     (when group == SymplecticGroup: n*(n - 1) div 2 - 1
      else: n*(n - 1) div 2))

template sizeSearch(group, representation, size, n: untyped): untyped =
  ## The least n' >= n, n' <= 64, with matrices of the size given, or 0
  (when n > 64: 0
   elif (group != SymplecticGroup or n mod 2 == 0) and
        representationSize(group, representation, n) == size:
     n
   else: sizeSearch(group, representation, size, n + 1))

template fundamentalSizeOf*(
  group, representation, size: untyped
): untyped =
  ## The n whose representation has matrices of the size given, or 0 if
  ## there is none up to 64. Symplectic groups have even n.
  (when representation == FundamentalRepresentation: size
   else: sizeSearch(group, representation, size, 1))

template isRepresentationOf*(
  group, representation, size, otherGroup, otherSize: untyped
): untyped =
  ## Whether matrices of the size and kinds given represent the group of
  ## fundamental matrices of otherSize
  group == otherGroup and
    fundamentalSizeOf(group, representation, size) == otherSize

template subgroupCountOf*(group, n: untyped): untyped =
  ## The number of SU(2) subgroups of subgroups.nim of the group of n by n
  ## matrices, or 0 where it has none
  (when group == UnitaryGroup or group == SpecialUnitaryGroup:
     n*(n - 1) div 2
   elif group == SymplecticGroup: (n div 2)*(n div 2 + 1) div 2
   else: 0)

func normalizationOf*(
  group: GroupKind;
  representation: RepresentationKind;
  n: int;
  central: bool
): float64 {.acceleratorInline.} =
  ## kappa, where 2 Re tr(t'† t') = kappa for the image t' of a generator
  ## in the representation: 1 in the fundamental one. The index of the
  ## representation, which follows from the traces of squares,
  ## tr' X² = k tr X² + s (tr X)², with tr X² = -1/2 for a generator and
  ## (tr X)² = -n/2 for the central one of U(n). Sp(2m) and the orthogonal
  ## groups have the indices of Slansky, Phys. Rep. 79 (1981) 1.
  let
    m = float64(n)
    k =
      case representation
      of FundamentalRepresentation: 1.0
      of AdjointRepresentation:
        if isReal(group): m - 2.0
        elif group == SymplecticGroup: m + 2.0
        else: 2.0*m
      of SymmetricRepresentation: m + 2.0
      of AntisymmetricRepresentation: m - 2.0
    s =
      case representation
      of FundamentalRepresentation: 0.0
      of AdjointRepresentation: -2.0
      else: 1.0
  if central and representation != FundamentalRepresentation: k + s*m
  else: k

# Pairs of indices, in the order of Grid's su2SubGroupIndex:
# (0, 1), (0, 2), ..., (0, n - 1), (1, 2), ...

func pairStart(n, i: int): int =
  ## The first pair of n indices whose smaller index is i
  i*(2*n - i - 1) div 2

func pairRow*(n, s: int): int {.acceleratorInline.} =
  ## The smaller index of pair s of n indices: the number of rows i ≥ 1 that
  ## start at or before s. The loop takes n - 1 steps whatever s is, so that
  ## it always ends and unrolls on every device; s past the last pair gives
  ## n - 1.
  result = 0
  for i in 1..<n:
    if pairStart(n, i) <= s: inc result

func pairColumn*(n, s: int): int {.acceleratorInline.} =
  ## The larger index of pair s of n indices
  let i = pairRow(n, s)

  s - pairStart(n, i) + i + 1

func pairCount*(n: int): int {.acceleratorInline.} = n*(n - 1) div 2

func put[S](
  m: var S;
  row, column: int;
  re, im: float64
) {.untyped, acceleratorInline.} =
  m.entries[m.count] = BasisEntry(row: row, column: column, re: re, im: im)
  inc m.count

func putGenerator*[S](
  t: var S;
  group: GroupKind;
  n, a: int
) {.untyped, acceleratorInline.} =
  ## Generator a of the Lie algebra of the group of n by n matrices, an
  ## antihermitian (for orthogonal groups antisymmetric) matrix with
  ## 2 Re tr(t_a† t_b) = δ_ab: Grid's generator times i. For SU(n), the
  ## generalized Gell-Mann matrices (Georgi, "Lie Algebras in Particle
  ## Physics", 2nd ed., Westview 1999, chapter 13).
  t.count = 0
  case group
  of OrthogonalGroup, SpecialOrthogonalGroup:
    let
      i = pairRow(n, a)
      j = pairColumn(n, a)
    t.put(i, j, -0.5, 0.0)
    t.put(j, i, 0.5, 0.0)
  of UnitaryGroup, SpecialUnitaryGroup:
    if a < n*(n - 1):
      let
        i = pairRow(n, a div 2)
        j = pairColumn(n, a div 2)
      if a mod 2 == 0:
        t.put(i, j, -0.5, 0.0)
        t.put(j, i, 0.5, 0.0)
      else:
        t.put(i, j, 0.0, 0.5)
        t.put(j, i, 0.0, 0.5)
    elif a < n*n - 1:
      let
        k = a - n*(n - 1) + 1
        c = 1.0/deviceSqrt(2.0*float64(k*(k + 1)))
      for l in 0..<k: t.put(l, l, 0.0, c)
      t.put(k, k, 0.0, -float64(k)*c)
    else:
      let c = 1.0/deviceSqrt(2.0*float64(n))
      for l in 0..<n: t.put(l, l, 0.0, c)
  of SymplecticGroup:
    let
      m = n div 2
      pairs = pairCount(m)
      h = 0.5/deviceSqrt(2.0)
    if a < 4*pairs:
      let
        s = a mod max(pairs, 1)
        i = pairRow(m, s)
        j = pairColumn(m, s)
      case a div max(pairs, 1)
      of 0:
        t.put(i, j, 0.0, h)
        t.put(j, i, 0.0, h)
        t.put(i + m, j + m, 0.0, -h)
        t.put(j + m, i + m, 0.0, -h)
      of 1:
        t.put(i, j, -h, 0.0)
        t.put(j, i, h, 0.0)
        t.put(i + m, j + m, -h, 0.0)
        t.put(j + m, i + m, h, 0.0)
      of 2:
        t.put(i, j + m, 0.0, h)
        t.put(j, i + m, 0.0, h)
        t.put(i + m, j, 0.0, h)
        t.put(j + m, i, 0.0, h)
      else:
        t.put(i, j + m, -h, 0.0)
        t.put(j, i + m, -h, 0.0)
        t.put(i + m, j, h, 0.0)
        t.put(j + m, i, h, 0.0)
    elif a < 4*pairs + m:
      let k = a - 4*pairs
      t.put(k, k + m, 0.0, 0.5)
      t.put(k + m, k, 0.0, 0.5)
    elif a < 4*pairs + 2*m:
      let k = a - 4*pairs - m
      t.put(k, k + m, -0.5, 0.0)
      t.put(k + m, k, 0.5, 0.0)
    else:
      let k = a - 4*pairs - 2*m
      t.put(k, k, 0.0, 0.5)
      t.put(k + m, k + m, 0.0, -0.5)

func isCentral*(group: GroupKind; n, a: int): bool {.acceleratorInline.} =
  ## Whether generator a is the central one of U(n), i/sqrt(2n) times one
  group == UnitaryGroup and a == n*n - 1

# The bases of the two-index representation spaces, orthonormal under
# tr(e_A† e_B), in Grid's order: the pairs (i, j) with i > j, i from 1 and j
# from 0, then the diagonal.

func twoIndexPairs(n: int; skip: int): int {.acceleratorInline.} =
  ## The pairs before the diagonal part, leaving out pair (skip, 0)
  if skip > 0: pairCount(n) - 1 else: pairCount(n)

func putBasis*[S](
  t: var S;
  group: GroupKind;
  representation: RepresentationKind;
  n, index: int
) {.untyped, acceleratorInline.} =
  ## Basis matrix e_index of the space of a two-index representation of the
  ## group of n by n matrices: symmetric matrices, traceless for orthogonal
  ## groups, or antisymmetric ones, Ω-traceless for symplectic groups: the
  ## tensor products of two fundamental representations of Georgi, "Lie
  ## Algebras in Particle Physics", 2nd ed., chapter 10, less their trace.
  let
    r = 1.0/deviceSqrt(2.0)
    sign = if representation == SymmetricRepresentation: 1.0 else: -1.0
    m = if group == SymplecticGroup: n div 2 else: 0
    skipped =
      if group == SymplecticGroup and
         representation == AntisymmetricRepresentation: m
      else: 0
  var
    counter = 0
    found = false

  t.count = 0
  for i in 1..<n:
    for j in 0..<i:
      if not found and not (i == skipped and j == 0 and skipped > 0):
        if counter == index:
          found = true
          if skipped > 0 and i == m + j:
            let c = r/deviceSqrt(float64(j*(j + 1)))
            for k in 0..j:
              let v = if k < j: c else: -float64(j)*c
              t.put(k, k + m, v, 0.0)
              t.put(k + m, k, -v, 0.0)
          else:
            t.put(j, i, r, 0.0)
            t.put(i, j, sign*r, 0.0)
        inc counter
  if not found:
    let d = index - twoIndexPairs(n, skipped)
    if isReal(group):
      let
        k = d + 1
        c = 1.0/deviceSqrt(float64(k*(k + 1)))
      for l in 0..<k: t.put(l, l, c, 0.0)
      t.put(k, k, -float64(k)*c, 0.0)
    else: t.put(d, d, 1.0, 0.0)
