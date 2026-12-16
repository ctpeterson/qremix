#[
file: src/qremix/field/fieldaccess.nim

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

## FieldView checks the lease on host access. An outlined kernel uses the same
## index maps with a KernelView carrying the storage order and raw addresses.
##
## Reading and writing a packed field one lane at a time on a GPU follows the
## coalesced accesses of Grid (https://github.com/paboyle/Grid). See
## ATTRIBUTION.md.

type
  HostAddress = object
    lease: Lease
  KernelAddress = object
    base, shadow: pointer

type
  SiteCell[T, A] = object
    ## A site, or a part of one, at a byte offset from an address. Lane -1
    ## means it is stored whole, otherwise it is one lane of packed words.
    address: A
    offset, lane: int

proc baseAt[T, M; L: static[int]](
  v: FieldView[T, M];
  n: LaneIndex[L]
): pointer =
  require(
    v.identity == n.identity and n.outer >= 0 and n.outer < v.count div L and
      n.lane >= 0 and n.lane < L and n.slot >= 0 and n.slot < v.count,
    "invalid scalar-site token"
  )
  hostData(v.lease)

proc baseAt[T, M; L: static[int]](
  v: FieldView[T, M];
  n: PackedIndex[L]
): pointer =
  require(
    v.identity == n.identity and n.outer >= 0 and n.outer < v.count div L and
      v.order == AoSoA,
    "invalid packed-site token"
  )
  hostData(v.lease)

func baseAt[T, M, I](
  v: KernelView[T, M];
  n: I
): pointer {.acceleratorInline.} = v.data

func offsetPointer(
  base: pointer;
  offset: int
): pointer {.acceleratorInline.} =
  # The sum of integers would hide from compilers what it points into.
  let bytes = cast[ptr UncheckedArray[uint8]](base)
  cast[pointer](addr bytes[offset])

proc address[T, M](v: FieldView[T, M]): HostAddress =
  HostAddress(lease: v.lease)

func address[T, M](v: KernelView[T, M]): KernelAddress =
  KernelAddress(base: v.data, shadow: v.shadow)

proc base(a: HostAddress): pointer = hostData(a.lease)

func base(a: KernelAddress): pointer {.acceleratorInline.} = a.base

proc shadow(a: HostAddress): pointer = coverageMap(a.lease)

func shadow(a: KernelAddress): pointer {.acceleratorInline.} = a.shadow

template checkBytes(a, offset, T, lane, writing: untyped) {.untyped.} =
  when defined(remixCheckDiscard):
    shadowAccess(
      shadow(a),
      offset,
      sizeof(T),
      leafBytes(default(T)),
      RemixLanes,
      lane,
      writing
    )

# A lane component may be discontinuous (e.g. the real/imaginary parts).
# Read and write only this lane. This also permits two work items in the same
# packed word to update their respective nested tensor components concurrently.
proc readValue[T](p: pointer; lane: int): T {.untyped, acceleratorInline.} =
  if lane < 0: result = cast[ptr T](p)[]
  else:
    let size = leafBytes(default(T))

    result = default(T)
    let
      src = cast[ptr UncheckedArray[uint8]](p)
      dst = cast[ptr UncheckedArray[uint8]](addr result)

    for c in 0..<sizeof(T) div size:
      for b in 0..<size: dst[c*size + b] = src[(c*RemixLanes + lane)*size + b]

proc writeValue[T](
  p: pointer;
  lane: int;
  x: T
) {.untyped, acceleratorInline, noinline.} =
  ## A call on a processor: inlined there, the stores of a whole site spread
  ## through the code that computes it, which takes longer than one copy of
  ## the finished site (a twelfth longer for the force of a gauge field).
  if lane < 0: cast[ptr T](p)[] = x
  else:
    let
      size = leafBytes(default(T))
      src = cast[ptr UncheckedArray[uint8]](addr x)
      dst = cast[ptr UncheckedArray[uint8]](p)

    for c in 0..<sizeof(T) div size:
      for b in 0..<size: dst[(c*RemixLanes + lane)*size + b] = src[c*size + b]

func laneOffset[T; L: static[int]](
  n: LaneIndex[L];
  order: FieldLayout;
  t: typedesc[T]
): int {.acceleratorInline.} =
  if order == Lexicographic: n.slot*sizeof(T) else: n.outer*L*sizeof(T)

proc getLane[T, M, V; L: static[int]](
  v: V;
  n: LaneIndex[L];
  site: typedesc[T];
  mode: typedesc[M]
): T {.untyped, acceleratorInline.} =
  let p = baseAt(v, n)

  checkBytes(
    address(v),
    laneOffset(n, v.order, T),
    T,
    (if v.order == Lexicographic: -1 else: n.lane),
    false
  )
  if v.order == Lexicographic: cast[ptr UncheckedArray[T]](p)[n.slot]
  else:
    type P = packedType(T, L)
    laneValue(cast[ptr UncheckedArray[P]](p)[n.outer], n.lane)

proc putSite[T, M, V; L: static[int]](
  v: V;
  n: LaneIndex[L];
  x: T;
  mode: typedesc[M]
) {.untyped, acceleratorInline.} =
  when M is Read: {.error: "cannot write a Read view".}
  let p = baseAt(v, n)

  checkBytes(
    address(v),
    laneOffset(n, v.order, T),
    T,
    (if v.order == Lexicographic: -1 else: n.lane),
    true
  )
  if v.order == Lexicographic: cast[ptr UncheckedArray[T]](p)[n.slot] = x
  else:
    type P = packedType(T, L)
    putLane(cast[ptr UncheckedArray[P]](p)[n.outer], n.lane, x)

proc loadCell[T, A](v: SiteCell[T, A]): T {.untyped, acceleratorInline.} =
  checkBytes(v.address, v.offset, T, v.lane, false)
  readValue[T](offsetPointer(base(v.address), v.offset), v.lane)

converter value*[T, A; N: static[int]](
  v: SiteCell[Vector[T, N], A]
): Vector[T, N] {.untyped, sideEffect, acceleratorInline.} =
  ## Load what a cell refers to.
  loadCell(v)

converter value*[T, A; N: static[int]; G](
  v: SiteCell[TaggedMatrix[T, N, G], A]
): TaggedMatrix[T, N, G] {.untyped, sideEffect, acceleratorInline.} =
  loadCell(v)

func value*[T](v: T): T {.acceleratorInline.} =
  ## Anything else is its own value.
  v

# Templates find these from modules that import only a part of QrEmiX.
func loaded[T](x: T): T {.acceleratorInline.} = x
proc loaded[T, A](
  x: SiteCell[T, A]
): T {.untyped, acceleratorInline.} = loadCell(x)

template norm2*[T, A](x: SiteCell[T, A]): untyped {.untyped.} = norm2(loaded(x))

proc putPacked[T, M, V, X; L: static[int]](
  v: V;
  n: PackedIndex[L];
  site: typedesc[T];
  x: X;
  mode: typedesc[M]
) {.untyped.} =
  when M is Read: {.error: "cannot write a Read view".}
  type P = packedType(T, L)
  let
    p = cast[ptr UncheckedArray[P]](baseAt(v, n))
    item = value(x)

  checkBytes(address(v), n.outer*sizeof(P), P, -1, true)
  when typeof(item) is T:
    for lane in 0..<L: putLane(p[n.outer], lane, item)
  else: p[n.outer] = item

proc element[T, A, U](
  v: SiteCell[T, A];
  i: int;
  component: typedesc[U]
): SiteCell[U, A] {.untyped, acceleratorInline.} =
  let stride = if v.lane < 0: sizeof(U) else: sizeof(U)*RemixLanes

  SiteCell[U, A](address: v.address, offset: v.offset + i*stride, lane: v.lane)

proc `[]`*[T, A; N: static[int]](
  v: SiteCell[Vector[T, N], A];
  i: int
): T {.untyped, acceleratorInline.} =
  loadCell(element(v, componentIndex(i, N - 1), T))

proc `[]`*[T, A; N, K: static[int]; G](
  v: SiteCell[Vector[TaggedMatrix[T, K, G], N], A];
  i: int
): SiteCell[TaggedMatrix[T, K, G], A] {.untyped, acceleratorInline.} =
  element(v, componentIndex(i, N - 1), TaggedMatrix[T, K, G])

proc `[]`*[T, A; N, K: static[int]](
  v: SiteCell[Vector[Vector[T, K], N], A];
  i: int
): SiteCell[Vector[T, K], A] {.untyped, acceleratorInline.} =
  element(v, componentIndex(i, N - 1), Vector[T, K])

proc `[]`*[T, A; N: static[int]; G](
  v: SiteCell[TaggedMatrix[T, N, G], A];
  i: int,
  j: int
): T {.untyped, acceleratorInline.} =
  loadCell(element(v, componentIndex(i, N - 1)*N + componentIndex(j, N - 1), T))

proc `[]`*[T, A; N, K: static[int]; G, H](
  v: SiteCell[TaggedMatrix[TaggedMatrix[T, K, H], N, G], A];
  i: int,
  j: int
): SiteCell[TaggedMatrix[T, K, H], A] {.untyped, acceleratorInline.} =
  element(
    v,
    componentIndex(i, N - 1)*N + componentIndex(j, N - 1),
    TaggedMatrix[T, K, H]
  )

proc `[]`*[T, A; N, K: static[int]; G](
  v: SiteCell[TaggedMatrix[Vector[T, K], N, G], A];
  i: int,
  j: int
): SiteCell[Vector[T, K], A] {.untyped.} =
  element(
    v,
    componentIndex(i, N - 1)*N + componentIndex(j, N - 1),
    Vector[T, K]
  )

proc writeCell[T, A, X](
  e: SiteCell[T, A];
  x: X
) {.untyped, acceleratorInline.} =
  let
    item = value(x)
    location = offsetPointer(base(e.address), e.offset)

  checkBytes(e.address, e.offset, T, e.lane, true)
  when typeof(item) is T: writeValue(location, e.lane, item)
  elif packedType(typeof(item), RemixLanes) is T:
    writeValue(location, e.lane, broadcast(item, RemixLanes))
  else:
    let converted: T = item
    writeValue(location, e.lane, converted)

proc `[]=`*[T, A, X; N: static[int]](
  v: SiteCell[Vector[T, N], A];
  i: int;
  x: X
) {.untyped, acceleratorInline.} =
  writeCell(element(v, componentIndex(i, N - 1), T), x)

proc `[]=`*[T, A, X; N: static[int]; G](
  v: SiteCell[TaggedMatrix[T, N, G], A];
  i: int,
  j: int;
  x: X
) {.untyped, acceleratorInline.} =
  writeCell(
    element(v, componentIndex(i, N - 1)*N + componentIndex(j, N - 1), T),
    x
  )

proc `[]`*[T, M; L: static[int]](
  v: FieldView[T, M];
  n: LaneIndex[L]
): T {.untyped.} =
  getLane(v, n, T, M)

proc `[]`*[T, M; L: static[int]](
  v: FieldView[T, M];
  n: PackedIndex[L]
): packedType(T, L) {.untyped.} =
  ## The word of L sites at n. The field has to be packed.
  type P = packedType(T, L)
  let p = cast[ptr UncheckedArray[P]](baseAt(v, n))

  checkBytes(address(v), n.outer*sizeof(P), P, -1, false)
  p[n.outer]

proc `[]=`*[T, M; L: static[int]](
  v: FieldView[T, M];
  n: LaneIndex[L];
  x: T
) {.untyped.} =
  putSite(v, n, x, M)

proc `[]=`*[T, M, A; L: static[int]](
  v: FieldView[T, M];
  n: LaneIndex[L];
  x: SiteCell[T, A]
) {.untyped.} =
  putSite(v, n, loadCell(x), M)

proc `[]=`*[T, M, X; L: static[int]](
  v: FieldView[T, M];
  n: PackedIndex[L];
  x: X
) {.untyped.} =
  putPacked(v, n, T, x, M)

proc `[]`*[T; M: Write|WriteDiscard; L, N: static[int]](
  v: FieldView[Vector[T, N], M];
  n: LaneIndex[L]
): SiteCell[Vector[T, N], HostAddress] {.untyped.} =
  ## A cell for the site at n, whose components can be assigned one at a
  ## time. In a packed field, only the site's lane is written.
  discard baseAt(v, n)
  SiteCell[Vector[T, N], HostAddress](
    address: address(v),
    offset: laneOffset(n, v.order, Vector[T, N]),
    lane: if v.order == Lexicographic: -1 else: n.lane
  )

proc `[]`*[T; M: Write|WriteDiscard; L, N: static[int]; G](
  v: FieldView[TaggedMatrix[T, N, G], M];
  n: LaneIndex[L]
): SiteCell[TaggedMatrix[T, N, G], HostAddress] {.untyped.} =
  discard baseAt(v, n)
  SiteCell[TaggedMatrix[T, N, G], HostAddress](
    address: address(v),
    offset: laneOffset(n, v.order, TaggedMatrix[T, N, G]),
    lane: if v.order == Lexicographic: -1 else: n.lane
  )

proc `[]`*[T; M: Write|WriteDiscard; L, N: static[int]](
  v: FieldView[Vector[T, N], M];
  n: PackedIndex[L]
): SiteCell[Vector[packedType(T, L), N], HostAddress] {.untyped.} =
  type P = Vector[packedType(T, L), N]
  discard baseAt(v, n)
  SiteCell[P, HostAddress](
    address: address(v),
    offset: n.outer*sizeof(P),
    lane: -1
  )

proc `[]`*[T; M: Write|WriteDiscard; L, N: static[int]; G](
  v: FieldView[TaggedMatrix[T, N, G], M];
  n: PackedIndex[L]
): SiteCell[TaggedMatrix[packedType(T, L), N, G], HostAddress] {.untyped.} =
  type P = TaggedMatrix[packedType(T, L), N, G]
  discard baseAt(v, n)
  SiteCell[P, HostAddress](
    address: address(v),
    offset: n.outer*sizeof(P),
    lane: -1
  )

proc `[]`*[T, M; L: static[int]](
  v: KernelView[T, M];
  n: LaneIndex[L]
): T {.untyped, acceleratorInline.} =
  getLane(v, n, T, M)

proc wordAt[T, M; L: static[int]](
  v: KernelView[T, M];
  n: PackedIndex[L]
): ptr packedType(T, L) {.untyped, inline.} =
  type P = packedType(T, L)
  checkBytes(address(v), n.outer*sizeof(P), P, -1, false)
  cast[ptr P](offsetPointer(baseAt(v, n), n.outer*sizeof(P)))

template `[]`*[T, M; L: static[int]](
  v: KernelView[T, M];
  n: PackedIndex[L]
): untyped {.untyped.} =
  wordAt(v, n)[]

proc `[]=`*[T, M; L: static[int]](
  v: KernelView[T, M];
  n: LaneIndex[L];
  x: T
) {.untyped, acceleratorInline.} =
  putSite(v, n, x, M)

proc `[]=`*[T, M, A; L: static[int]](
  v: KernelView[T, M];
  n: LaneIndex[L];
  x: SiteCell[T, A]
) {.untyped.} =
  putSite(v, n, loadCell(x), M)

proc `[]=`*[T, M, X; L: static[int]](
  v: KernelView[T, M];
  n: PackedIndex[L];
  x: X
) {.untyped.} =
  putPacked(v, n, T, x, M)

proc `[]`*[T; M: Write|WriteDiscard; L, N: static[int]](
  v: KernelView[Vector[T, N], M];
  n: LaneIndex[L]
): SiteCell[Vector[T, N], KernelAddress] {.untyped, acceleratorInline.} =
  discard baseAt(v, n)
  SiteCell[Vector[T, N], KernelAddress](
    address: address(v),
    offset: laneOffset(n, v.order, Vector[T, N]),
    lane: if v.order == Lexicographic: -1 else: n.lane
  )

proc `[]`*[T; M: Write|WriteDiscard; L, N: static[int]; G](
  v: KernelView[TaggedMatrix[T, N, G], M];
  n: LaneIndex[L]
): SiteCell[TaggedMatrix[T, N, G], KernelAddress] {.
  untyped, acceleratorInline
.} =
  discard baseAt(v, n)
  SiteCell[TaggedMatrix[T, N, G], KernelAddress](
    address: address(v),
    offset: laneOffset(n, v.order, TaggedMatrix[T, N, G]),
    lane: if v.order == Lexicographic: -1 else: n.lane
  )

proc `[]`*[T; M: Write|WriteDiscard; L, N: static[int]](
  v: KernelView[Vector[T, N], M];
  n: PackedIndex[L]
): SiteCell[Vector[packedType(T, L), N], KernelAddress] {.untyped.} =
  type P = Vector[packedType(T, L), N]
  discard baseAt(v, n)
  SiteCell[P, KernelAddress](
    address: address(v),
    offset: n.outer*sizeof(P),
    lane: -1
  )

proc `[]`*[T; M: Write|WriteDiscard; L, N: static[int]; G](
  v: KernelView[TaggedMatrix[T, N, G], M];
  n: PackedIndex[L]
): SiteCell[TaggedMatrix[packedType(T, L), N, G], KernelAddress] {.untyped.} =
  type P = TaggedMatrix[packedType(T, L), N, G]
  discard baseAt(v, n)
  SiteCell[P, KernelAddress](
    address: address(v),
    offset: n.outer*sizeof(P),
    lane: -1
  )

# A kernel that indexes the site it reads, as in v[n][mu], loads that component
# alone. The outliner calls these.

proc readPart[T, M, C; L: static[int]](
  v: KernelView[T, M];
  n: LaneIndex[L];
  i: int;
  part: typedesc[C]
): C {.untyped, acceleratorInline.} =
  type P = packedType(C, L)
  checkBytes(
    address(v),
    laneOffset(n, v.order, T) +
      (if v.order == Lexicographic: i*sizeof(C) else: i*sizeof(P)),
    C,
    (if v.order == Lexicographic: -1 else: n.lane),
    false
  )
  if v.order == Lexicographic:
    cast[ptr C](
      offsetPointer(baseAt(v, n), n.slot*sizeof(T) + i*sizeof(C))
    )[]
  else:
    laneValue(
      cast[ptr P](
        offsetPointer(baseAt(v, n), n.outer*L*sizeof(T) + i*sizeof(P))
      )[],
      n.lane
    )

proc partAt[V, T, P; L: static[int]](
  v: V;
  n: PackedIndex[L];
  i: int;
  site: typedesc[T];
  part: typedesc[P];
  writing: static[bool]
): ptr P {.untyped, inline.} =
  let offset = n.outer*sizeof(packedType(T, L)) + i*sizeof(P)

  checkBytes(address(v), offset, P, -1, writing)
  cast[ptr P](offsetPointer(baseAt(v, n), offset))

template readPart[T, M, C; L: static[int]](
  v: KernelView[T, M];
  n: PackedIndex[L];
  i: int;
  part: typedesc[C]
): untyped {.untyped.} =
  partAt(v, n, i, T, packedType(C, L), false)[]

template sitePart[T, M, I; N: static[int]](
  v: KernelView[Vector[T, N], M];
  n: I;
  i: int
): untyped {.untyped.} =
  readPart(v, n, componentIndex(i, N - 1), T)

template sitePart[T, M, I; N: static[int]; G](
  v: KernelView[TaggedMatrix[T, N, G], M];
  n: I;
  i: int,
  j: int
): untyped {.untyped.} =
  readPart(v, n, componentIndex(i, N - 1)*N + componentIndex(j, N - 1), T)

proc putProduct[M: Write|WriteDiscard; P, L, N: static[int]; G, GX, GY](
  z: KernelView[TaggedMatrix[Complex[P], N, G], M];
  n: PackedIndex[L];
  x: KernelView[TaggedMatrix[Complex[P], N, GX], Read],
  y: KernelView[TaggedMatrix[Complex[P], N, GY], Read]
) {.untyped.} =
  # The sets of the matrices only decide what the product's type is, which
  # its assignment checks: the layout is the same.
  type
    Site = TaggedMatrix[PackedComplex[P, L], N, G]
    Left = TaggedMatrix[PackedComplex[P, L], N, GX]
    Right = TaggedMatrix[PackedComplex[P, L], N, GY]
  let
    offset = sizeof(Site)*n.outer
    a = cast[ptr Left](offsetPointer(baseAt(x, n), offset))
    b = cast[ptr Right](offsetPointer(baseAt(y, n), offset))
    c = cast[ptr Site](offsetPointer(baseAt(z, n), offset))

  checkBytes(address(x), offset, Left, -1, false)
  checkBytes(address(y), offset, Right, -1, false)
  checkBytes(address(z), offset, Site, -1, true)

  # A fused assignment may borrow both reads from the output lease.
  # Read the complete product before overwriting either aliased input.
  if c == cast[ptr Site](a) or c == cast[ptr Site](b):
    let product = a[]*b[]
    c[] = product
  else:
    when fillsRegisters(L): multiplyInto(c[], a[], b[])
    else: contractPacked[Site, Left, Right, L, N](c[], a, b)

# For example, a dense-site field may itself contain an already packed tensor.
# Its mathematical operator is the same, but its addressing is different.
proc putProduct[Z, I, X, Y](z: Z; n: I; x: X; y: Y) {.untyped.} =
  z[n] = x[n]*y[n]

template storePackedProduct(z, n, x, y: typed) {.untyped.} =
  putProduct(z, n, x, y)
