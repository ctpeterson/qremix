#[
file: src/qremix/field/blockreductions.nim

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

## Sums by block: `reduce(coarse) for n in fine.sites(Packed)` gives a field
## on the coarser lattice whose sites have the sums of what the sites of their
## blocks return, and `c := reduce(coarse) for ...` writes them to c. A first
## loop sums parts of blocks on a lattice between the two, with at most
## MaxParts parts in a block, and a second adds the parts of each block. The
## parts and their order depend on the lattices alone, so sums do not depend
## on threads or ranks. Like blockSum in Grid (https://github.com/paboyle/Grid);
## see ATTRIBUTION.md.

const MaxParts = 16

type
  KnownParts = object
    fine, coarse: int
    parts: Lattice[RemixLanes]

  PartsCache = ref object
    known: seq[KnownParts] ## The oldest first

let recentParts = PartsCache(known: @[])

template remixCoarseOf(how: typed): untyped {.untyped.} =
  ## The lattice of `reduce(how) for`
  when how is Lattice[RemixLanes]: how
  else:
    {.error: "a reduction is a sum, min or max, or by the blocks of a " &
             "coarser lattice, `reduce(coarse) for`".}

template remixBlockSample(x: untyped): untyped {.untyped.} =
  ## What a block sum has for what a site returns
  remixBlockValue(x)

proc remixPartsOf(
  fine, coarse: Lattice[RemixLanes]
): Lattice[RemixLanes] =
  ## The lattice whose sites are the parts of the blocks of coarse in fine
  for i in 0..<recentParts.known.len:
    if recentParts.known[i].fine == fine.geometry.identity and
        recentParts.known[i].coarse == coarse.geometry.identity:
      return recentParts.known[i].parts
  let
    m = latticeMap(fine, coarse)
    g = fine.geometry
    shift = g.rank - coarse.geometry.rank
  var
    size = newSeq[int](g.rank)
    parts = 1
  # Each dimension splits its blocks in as many parts as the rest allow.
  for d in 0..<g.rank:
    let ratio = if d < shift: g.reduced[d] else: int(m.ratio[d - shift])
    var split = 1
    for c in 1..ratio:
      if ratio mod c == 0 and parts*c <= MaxParts: split = c
    parts *= split
    size[d] = ratio div split
  result = fine.coarsen(size)
  if recentParts.known.len == 4: recentParts.known.delete 0
  recentParts.known.add KnownParts(
    fine: fine.geometry.identity, coarse: coarse.geometry.identity,
    parts: result
  )

proc remixBlockTarget[T](
  f: Field[T];
  coarse: Lattice[RemixLanes]
): T {.untyped.} =
  ## Nothing, of the type of the sites of f, which has to be on coarse
  require(
    f.lattice.geometry.identity == coarse.geometry.identity,
    "a block sum goes to a field on the lattice of the reduce"
  )
  default(T)

# What a block sum has for what its sites return: one value at double
# precision, as a field holds it

func remixBlockValue[T: SomeFloat](x: T): Real[D] {.untyped.} =
  real[D](float64(x))

func remixBlockValue[P: static[int]](x: Real[P]): Real[D] {.untyped.} =
  widen(x)
func remixBlockValue[P: static[int]](x: Complex[P]): Complex[D] {.untyped.} =
  widen(x)

func remixBlockValue[T: SomeFloat; L: static[int]](
  x: Word[T, L]
): Real[D] {.untyped.} =
  remixBlockValue(x.data[0])

func remixBlockValue[P, L: static[int]](
  x: Word[Real[P], L]
): Real[D] {.untyped.} =
  widen(x.data[0])

func remixBlockValue[P, L: static[int]](
  x: PackedComplex[P, L]
): Complex[D] {.untyped.} =
  widen(laneValue(x, 0))

# Vectors and matrices of complex numbers or of reals, in words or not

func remixBlockValue[P, N: static[int]](
  x: Vector[Complex[P], N]
): Vector[Complex[D], N] {.untyped.} =
  result = default(Vector[Complex[D], N])
  for i in 0..<N: result.data[i] = remixBlockValue(x.data[i])

func remixBlockValue[P, L, N: static[int]](
  x: Vector[PackedComplex[P, L], N]
): Vector[Complex[D], N] {.untyped.} =
  result = default(Vector[Complex[D], N])
  for i in 0..<N: result.data[i] = remixBlockValue(x.data[i])

func remixBlockValue[P, N: static[int]](
  x: Vector[Real[P], N]
): Vector[Real[D], N] {.untyped.} =
  result = default(Vector[Real[D], N])
  for i in 0..<N: result.data[i] = remixBlockValue(x.data[i])

func remixBlockValue[P, L, N: static[int]](
  x: Vector[Word[Real[P], L], N]
): Vector[Real[D], N] {.untyped.} =
  result = default(Vector[Real[D], N])
  for i in 0..<N: result.data[i] = remixBlockValue(x.data[i])

func remixBlockValue[P, N: static[int]; G](
  x: Matrix[Complex[P], N, G]
): Matrix[Complex[D], N] {.untyped.} =
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      result.data[i][j] = remixBlockValue(x.data[i][j])

func remixBlockValue[P, L, N: static[int]; G](
  x: Matrix[PackedComplex[P, L], N, G]
): Matrix[Complex[D], N] {.untyped.} =
  result = default(Matrix[Complex[D], N])
  for i in 0..<N:
    for j in 0..<N:
      result.data[i][j] = remixBlockValue(x.data[i][j])

func remixBlockValue[P, N: static[int]; G](
  x: Matrix[Real[P], N, G]
): Matrix[Real[D], N] {.untyped.} =
  result = default(Matrix[Real[D], N])
  for i in 0..<N:
    for j in 0..<N:
      result.data[i][j] = remixBlockValue(x.data[i][j])

func remixBlockValue[P, L, N: static[int]; G](
  x: Matrix[Word[Real[P], L], N, G]
): Matrix[Real[D], N] {.untyped.} =
  result = default(Matrix[Real[D], N])
  for i in 0..<N:
    for j in 0..<N:
      result.data[i][j] = remixBlockValue(x.data[i][j])

template remixBlockZero(
  e: typed;
  lanes: static[int];
  kind: typedesc
): untyped {.untyped.} =
  ## The sum of nothing, for sites or for words
  when kind is PackedWord: default(packedType(typeof(e), lanes))
  else: default(typeof(e))

func remixBlockPart[P, T](
  target: typedesc[P];
  x: T
): P {.untyped, acceleratorInline.} =
  ## What a site returns, in the type of the sum
  when T is P: x
  elif T is SomeFloat:
    when P is Real: real[D](float64(x))
    else:
      result = default(P)
      for lane in 0..<len(result.data):
        result.data[lane] = real[D](float64(x))
  else: convertPrecision(P, x)

template remixBlockStored(
  c: typed;
  sum: typed;
  lanes: static[int];
  kind: typedesc
): untyped {.untyped.} =
  ## The sum in the type of the sites of the field that gets it
  when kind is PackedWord: convertPrecision(packedType(typeof(c), lanes), sum)
  else: convertPrecision(typeof(c), sum)

proc remixReadBack[T](
  v: FieldView[T, WriteDiscard]
): FieldView[T, Read] {.untyped.} =
  ## The parts that the first loop wrote, for the second
  FieldView[T, Read](
    lease: v.lease, order: v.order, identity: v.identity, tag: v.tag,
    count: v.count
  )

proc remixClose[T, M](ctx: Context; v: FieldView[T, M]) {.untyped.} =
  ## Close the view through which the sums were written before its context
  ## ends, so that the field that has them can have views after the reduce
  let
    scope = active(ctx)
    lease = v.lease
    buffer = lease.buffer
  if buffer == nil: return
  if lease.coverage.data != nil:
    waitWithProgress(scope.work)
    checkCoverage(lease, bytes(buffer))
  close(buffer, lease.onDevice, lease.mode)
  lease.buffer = nil
  lease.scope = nil
  lease.coverage = Scratch()
  for i in 0..<scope.leases.len:
    if scope.leases[i] == lease:
      scope.leases.delete i
      break
