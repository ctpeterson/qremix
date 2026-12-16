#[
file: src/qremix/field/blocks.nim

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

## Fields of block sums, as multigrid uses them. A coarse lattice of the
## family of a field's lattice divides it in blocks, `fine.coarsen(size)`
## or a lattice that `extend` made a field's lattice from. These return
## fields on it, at double precision, or move between the two with a basis:
##
##   let c = u.blockProject(basis, coarse)  # Σ dot(basis[n][k], u[n])
##   let v = c.blockPromote(basis)          # Σ basis[n][k] c[x][k]
##
## A basis is one field of Vector[T, N], the N vectors of each site of a
## field of T. Each sum adds the sites of a block in the same order whatever
## the threads or ranks. Like blockSum, blockInnerProduct, blockProject and
## blockPromote in Grid (https://github.com/paboyle/Grid); see ATTRIBUTION.md.

import qremix/backend/execution
import expressions

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

template eachKind(packed: bool; body: untyped) {.untyped.} =
  ## body with `blockKind` Packed, for packed fields, or Dense
  if packed:
    const blockKind {.inject.} = Packed
    body
  else:
    const blockKind {.inject.} = Dense
    body

proc sumAt[T](
  f: Field[T];
  coarse: Lattice[RemixLanes];
  target: Location
): Field[wideType(T)] {.untyped.} =
  let fine = f.lattice
  atLocation(target):
    let v = f.view(Read)
    eachKind(f.fieldLayout == AoSoA):
      result = remixBlockSum(coarse):
        for n in fine.sites(blockKind): return v[n]

template blockSum*[T](f: Field[T]; coarse: Lattice[RemixLanes]): untyped =
  ## The sums of f over the blocks of the sites of coarse
  sumAt(f, coarse, operationLocation())

proc dotAt[T, C](
  a, b: Field[T];
  coarse: Lattice[RemixLanes];
  target: Location;
  scalar: typedesc[C]
): Field[wideType(C)] {.untyped.} =
  let fine = a.lattice
  atLocation(target):
    let
      v = a.view(Read)
      w = b.view(Read)
    eachKind(a.fieldLayout == AoSoA and b.fieldLayout == AoSoA):
      result = remixBlockSum(coarse):
        for n in fine.sites(blockKind): return dot(v[n], w[n])

template blockInnerProduct*[T](
  a, b: Field[T];
  coarse: Lattice[RemixLanes]
): untyped =
  ## The sums of conj(a)*b over the components and the sites of each block
  dotAt(a, b, coarse, operationLocation(), scalarType(T))

proc normAt[T](
  f: Field[T];
  coarse: Lattice[RemixLanes];
  target: Location
): Field[Real[D]] {.untyped.} =
  let fine = f.lattice
  atLocation(target):
    let v = f.view(Read)
    eachKind(f.fieldLayout == AoSoA):
      result = remixBlockSum(coarse):
        for n in fine.sites(blockKind): return norm2(v[n])

template blockNorm2*[T](f: Field[T]; coarse: Lattice[RemixLanes]): untyped =
  ## The sums of the squared moduli of the components of f in each block
  normAt(f, coarse, operationLocation())

func projection[T; N: static[int]](
  basis: Vector[T, N];
  x: T
): Vector[scalarType(T), N] {.untyped, acceleratorInline.} =
  ## dot(basis[k], x) for each k
  result = default(Vector[scalarType(T), N])
  for k in 0..<N: result.data[k] = dot(basis.data[k], x)

proc projectAt[T, C; N: static[int]](
  f: Field[T];
  basis: Field[Vector[T, N]];
  coarse: Lattice[RemixLanes];
  target: Location;
  scalar: typedesc[C]
): Field[Vector[wideType(C), N]] {.untyped.} =
  let fine = f.lattice
  atLocation(target):
    let
      v = f.view(Read)
      w = basis.view(Read)
    eachKind(f.fieldLayout == AoSoA and basis.fieldLayout == AoSoA):
      result = remixBlockSum(coarse):
        for n in fine.sites(blockKind): return projection(w[n], v[n])

template blockProject*[T; N: static[int]](
  f: Field[T];
  basis: Field[Vector[T, N]];
  coarse: Lattice[RemixLanes]
): untyped =
  ## The components of f along the basis in each block of coarse: the sums
  ## of dot(basis[k], f) for k in 0..<N
  projectAt(f, basis, coarse, operationLocation(), scalarType(T))

func promotion[T, S; N: static[int]](
  basis: Vector[T, N];
  c: Vector[S, N]
): T {.untyped, acceleratorInline.} =
  ## The sum of basis[k] c[k], at the precision of the basis
  result = default(T)
  for k in 0..<N:
    result = result +
      basis.data[k]*convertPrecision(scalarType(T), c.data[k])

proc promoteAt[T, S; N: static[int]](
  c: Field[Vector[S, N]];
  basis: Field[Vector[T, N]];
  target: Location
): Field[T] {.untyped.} =
  let
    fine = basis.lattice
    coarse = c.lattice
  result = fine.newField(T)
  atLocation(target):
    let
      z = c.view(Read)
      w = basis.view(Read)
    var v = result.view(WriteDiscard)
    eachKind(c.fieldLayout == AoSoA and basis.fieldLayout == AoSoA):
      parallel for n in fine.sites(blockKind):
        v[n] = promotion(w[n], z[n -> coarse])

template blockPromote*[T, S; N: static[int]](
  c: Field[Vector[S, N]];
  basis: Field[Vector[T, N]]
): untyped =
  ## The field on the lattice of the basis whose sites are the sums of
  ## basis[k] c[k], with c at the site of its block
  promoteAt(c, basis, operationLocation())
