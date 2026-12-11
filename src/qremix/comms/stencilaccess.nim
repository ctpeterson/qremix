#[
file: src/qremix/comms/stencilaccess.nim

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

## Field-independent neighborhood geometry. Each Halo scope owns its field
## bindings, and each submitted execution context pins the buffers it reads.
##
## Packed offsets, local and halo reads, and lane permutations follow Grid's
## stencil views (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

const
  # Checkerboard stencils may select different destination parities per entry.
  MixedDestinations = -2

  # Native route tables encode permutations and irregular words in these bits.
  permutationFlag = 1 shl 61
  mixedLimit = -(3 shl 61)

type
  ResourceOwner = object
    handle: pointer
  Resource = ref ResourceOwner

type
  StencilGeometry* = ref object
    ## Periodic offsets and their compiled routes on one lattice.
    grid: Lattice[RemixLanes]
    identity, srcParity, dstParity: int
    offsets: seq[Coordinates]
    parities: seq[int]
    route: ResourceOwner

type
  HaloBuffer = ref StorageOwner
  HaloBinding = object
    stencil: StencilGeometry
    field, revision, version: int
    data: HaloBuffer
  HaloScope* = ref object
    ## Owns the exchanged buffers of fields. See Halo.
    stencils: seq[StencilGeometry]
    bindings: seq[HaloBinding]

type
  StencilTable = ptr UncheckedArray[int]
  StencilCore* = object
    ## A read view tied to the context that opened the stencil.
    stencil, context, count: int
  StencilPoint* = object
    ## A single entry selected by name, family indices, or flat ordinal.
    ordinal: int
  ShiftedSite[I] = object
    site: I
    point: StencilPoint
  StencilInput[T, K] {.view.} = object
    local, halo: pointer
    table, mixed: StencilTable
    parities: nil pointer
    stride, entries, outputParity: int
    order: FieldLayout

proc newIdentity(): int {.importc: "remix_identity".}
proc contextId(c: pointer): int {.importc: "remix_context_id".}
proc captureParity(ctx: pointer): int {.importc: "remix_capture_parity".}
proc captureStorage(
  lease, ctx: pointer
): pointer {.importc: "remix_capture_storage".}
proc fieldId(f: pointer): int {.importc: "remix_buffer_id".}
proc revision(f: pointer): int {.importc: "remix_buffer_version".}
proc deviceCurrent(f: pointer): bool {.importc: "remix_buffer_on_device".}
proc bufferRead(
  ctx, buffer: pointer
): pointer {.importc: "remix_buffer_read".}
proc resource(
  data: pointer;
  destroy: proc(p: pointer) {.cdecl.}
): pointer {.importc: "remix_resource".}
proc resourceData(resource: pointer): pointer {.importc: "remix_resource_data".}
proc pin(c, resource: pointer): pointer {.importc: "remix_pin_resource".}
proc drop(resource: pointer) {.importc: "remix_drop_resource".}

proc stencilDeclare(points, parity: int) {.importc: "qcomm_declare".}
proc stencilNew(
  n, points, lanes: int;
  owners, sources, packed, parities: ptr int;
  signature: uint64
): pointer {.importc: "qcomm_make_stencil".}
proc stencilFree(p: pointer) {.cdecl, importc: "qcomm_free_stencil".}
proc stencilParities(
  p, ctx: pointer
): pointer {.importc: "qcomm_stencil_parities".}
proc stencilTable(
  p: pointer;
  packed: int;
  ctx: pointer
): StencilTable {.importc: "qcomm_stencil_table".}
proc stencilWords(
  p: pointer;
  lanes: int;
  ctx: pointer
): StencilTable {.importc: "qcomm_stencil_words".}
proc stencilMixed(
  p: pointer;
  lanes: int;
  ctx: pointer
): StencilTable {.importc: "qcomm_stencil_mixed".}
proc stencilExchange(
  p, src: pointer;
  bytes, leaf, lanes, packed, gpu: int
): pointer {.importc: "qcomm_stencil_exchange".}

proc `=destroy`(r: ResourceOwner) = drop(r.handle)
proc `=wasMoved`(r: var ResourceOwner) = r.handle = nil
proc `=copy`(dst: var ResourceOwner; src: ResourceOwner) {.error.}
proc `=dup`(src: ResourceOwner): ResourceOwner {.error.}

var haloScopes {.threadvar.}: seq[HaloScope]

proc beginSequestration*(s: HaloScope): HaloScope =
  haloScopes.add(s)
  s

proc endSequestration*(s: HaloScope) = discard haloScopes.pop()

proc newStencilGeometry*(
  l: Lattice[RemixLanes];
  sourceParity: int = UnsetParity
): StencilGeometry =
  if l.geometry.checker < 0:
    require(sourceParity == UnsetParity, "full lattice has no stencil parity")
  else:
    require(
      sourceParity == Even or sourceParity == Odd,
      "checkerboard stencil needs a source parity"
    )

  StencilGeometry(
    grid: l, identity: newIdentity(), srcParity: sourceParity,
    route: ResourceOwner(handle: cast[pointer](0)), offsets: @[], parities: @[]
  )

proc newStencil*(l: Lattice[RemixLanes]): StencilGeometry =
  ## Build a stencil incrementally with add. Entries are numbered from zero.
  newStencilGeometry(l)

func points*(g: StencilGeometry): int = g.offsets.len

proc addStencilEntry*(g: StencilGeometry; delta: openArray[int]): int =
  let grid = g.grid.geometry
  var
    offset = default(Coordinates)
    parity = g.srcParity

  require(
    delta.len == grid.rank, "stencil displacement rank differs from lattice"
  )
  for d in 0..<grid.rank:
    offset[d] = delta[d]
    if grid.checker >= 0: parity = parity xor (grid.mask[d] and delta[d] and 1)

  if g.route.handle != nil:
    g.route = ResourceOwner(handle: cast[pointer](0))
    g.identity = newIdentity()

  result = g.points
  if result == 0: g.dstParity = parity
  elif g.dstParity != parity: g.dstParity = MixedDestinations
  g.offsets.add(offset)
  g.parities.add(parity)

proc add*(g: StencilGeometry; delta: openArray[int]): int {.discardable.} =
  ## Append a displacement and return its flat ordinal.
  addStencilEntry(g, delta)

proc finishStencil*(g: StencilGeometry) =
  ## Collectively build the route table shared by all exchanges of this stencil.
  if g.route.handle != nil: return
  let
    l = g.grid
    grid = l.geometry
    n = l.localSites

  stencilDeclare(g.points, g.srcParity)
  require(g.points > 0 and g.points <= high(int) div n, "invalid stencil size")

  var
    owners = newSeq[int](n*g.points)
    sources = newSeq[int](n*g.points)
    packed = newSeq[int](n)
    signature = uint64(grid.rank)

  for d in 0..<grid.rank:
    for part in [grid.globalDims[d], grid.rankGrid[d], grid.mask[d]]:
      signature = (signature xor cast[uint64](part))*1099511628211'u64
  signature = signature xor cast[uint64](grid.checker)

  for i in 0..<n: packed[i] = l.packedSlot(i)
  for k in 0..<g.points:
    let delta = g.offsets[k]
    for d in 0..<grid.rank:
      signature = (signature xor cast[uint64](delta[d]))*1099511628211'u64
    for i in 0..<n:
      var x = l.globalCoords(i, g.parities[k])
      for d in 0..<grid.rank:
        x[d] = periodicShift(x[d], delta[d], grid.globalDims[d])
      owners[k*n+i] = l.ownerRank(x)
      sources[k*n+i] = l.localSlot(x)

  let raw = stencilNew(
    n, g.points, RemixLanes, addr owners[0], addr sources[0],
    addr packed[0], addr g.parities[0], signature
  )
  g.route = ResourceOwner(handle: resource(raw, stencilFree))

func geometry*(g: StencilGeometry): StencilGeometry = g

proc fetch[T](
  scope: HaloScope;
  g: StencilGeometry;
  f: Field[T]
) {.untyped.} =
  require(
    g.grid.geometry.identity == f.lattice.geometry.identity and
      g.srcParity == f.parity,
    "stencil exchange lattice or parity mismatch"
  )
  finishStencil(g)

  # Exchange where the source is current. Only the compact halo needs to
  # migrate if a later view opens at the other location.
  let location = if deviceCurrent(f.owner.handle): Accelerator else: Host
  var ctx = newContext(location)
  let
    v = acquireRead(ctx, f)
    raw = stencilExchange(
      resourceData(g.route.handle), viewData(v.lease.handle, false),
      sizeof(T), componentBytes(f), storageLanes(f), ord(f.order == AoSoA),
      ord(isDeviceView(v))
    )
  let binding = HaloBinding(
    stencil: g, version: g.identity, field: fieldId(f.owner.handle),
    revision: revision(f.owner.handle),
    data: HaloBuffer(handle: raw)
  )
  for i in 0..<scope.bindings.len:
    if scope.bindings[i].stencil == g and
        scope.bindings[i].field == binding.field:
      scope.bindings[i] = binding
      return
  scope.bindings.add(binding)

proc newHaloScope*[S](s: S): HaloScope {.untyped.} =
  ## Part of Halo.
  HaloScope(stencils: @[s.geometry], bindings: @[])

proc including*[S](scope: HaloScope; s: S): HaloScope {.untyped.} =
  ## Part of Halo.
  scope.stencils.add(s.geometry)
  scope

template Halo*(stencil: untyped; others: varargs[untyped]): untyped
    {.plugin: "../compiler/stencilsyntax".}
  ## Name the stencils to sequester. `sequester Halo(near, far)` keeps the
  ## halos that its exchanges fetch until the scope ends.

proc haloScope(): HaloScope =
  require(haloScopes.len > 0, "exchange requires sequester Halo(stencil)")
  haloScopes[haloScopes.len-1]

proc exchange*[S, T](s: S; f: Field[T]) {.untyped.} =
  ## Collectively exchange the field's remote sites for one stencil and
  ## retain its halo until the enclosing Halo scope ends. Subsequent kernels
  ## reuse that snapshot.
  fetch(haloScope(), s.geometry, f)

proc exchange*[T](scope: HaloScope; f: Field[T]) {.untyped.} =
  ## Exchange the field for every stencil of the scope.
  for i in 0..<scope.stencils.len: fetch(scope, scope.stencils[i], f)

proc exchange*[T](f: Field[T]) {.untyped.} =
  ## Exchange the field for every stencil of the innermost Halo scope.
  exchange(haloScope(), f)

proc exchange*[T, U](f: Field[T]; g: Field[U]) {.untyped.} =
  exchange(f)
  exchange(g)

# What exchanges the other arguments of an exchange with three or more.
proc exchanger*[S](s: S): StencilGeometry {.untyped.} = s.geometry
proc exchanger*[T](f: Field[T]): HaloScope {.untyped.} =
  exchange(f)
  haloScope()

template exchange*(stencil, first, second: untyped; others: varargs[untyped])
    {.plugin: "../compiler/stencilsyntax".}

proc refresh*[T](f: Field[T]) {.untyped.} =
  ## Refresh every stencil bound to this field in the current Halo scope.
  ## All participating ranks call refresh after writing the source.
  require(haloScopes.len > 0, "refresh requires sequester Halo(stencil)")
  let
    id = fieldId(f.owner.handle)
    scope = haloScopes[haloScopes.len-1]
  var found = false
  for i in 0..<scope.bindings.len:
    if scope.bindings[i].field == id:
      fetch(scope, scope.bindings[i].stencil, f)
      found = true
  require(found, "refresh requires an exchanged field")

proc openStencil(ctx: Context; g: StencilGeometry): StencilCore =
  require(
    g.route.handle != nil,
    "finish or exchange the stencil before opening its view"
  )
  # Packed views share the geometry on this device across fields, kernels
  # and Halo scopes. The scalar expansion is needed only for Dense loops.
  let route = pin(ctx.handle, g.route.handle)

  discard stencilWords(route, RemixLanes, ctx.handle)
  discard stencilMixed(route, RemixLanes, ctx.handle)
  StencilCore(
    stencil: g.identity, context: contextId(ctx.handle), count: g.points
  )

proc acquireRead(ctx: Context; g: StencilGeometry): StencilCore =
  openStencil(ctx, g)

func core*(s: StencilCore): StencilCore = s
func `[]`*(s: StencilCore; k: int): StencilPoint =
  StencilPoint(ordinal: componentIndex(k, s.count-1))

func stencilOrdinal(k: int): StencilPoint = StencilPoint(ordinal: k)

func `->`*[I](n: I; entry: StencilPoint): ShiftedSite[I] =
  ## Select the neighbor of this site when indexing a field in a kernel.
  ShiftedSite[I](site: n, point: entry)

proc bindStencil[T, S, K; L: static[int]](
  v: FieldView[T, Read];
  s: S;
  ctx: Context;
  d: Domain[K, L]
): StencilInput[T, K] {.untyped.} =
  let selected = s.core
  require(
    selected.context == contextId(ctx.handle),
    "stencil view belongs to a different execution context"
  )
  require(haloScopes.len > 0, "shifted reads require sequester Halo(stencil)")
  require(
    v.identity == d.lattice.geometry.identity,
    "field and loop lattice identities differ"
  )
  let
    storage = captureStorage(v.lease.handle, ctx.handle)
    id = fieldId(storage)

  let scope = haloScopes[haloScopes.len-1]
  for i in 0..<scope.bindings.len:
    let
      binding = scope.bindings[i]
      g = binding.stencil

    if binding.field != id or binding.version != selected.stencil or
        g.identity != selected.stencil: continue
    require(
      binding.revision == revision(storage),
      "stale halo: call field.refresh()"
    )

    let
      route = pin(ctx.handle, g.route.handle)
      loopParity =
        if g.dstParity == MixedDestinations: captureParity(ctx.handle)
        else: g.dstParity

    result = StencilInput[T, K](
      local: captureData(v.lease.handle, ctx.handle, loopParity),
      halo: bufferRead(ctx.handle, binding.data.handle),
      order: v.order, entries: g.points,
      outputParity: loopParity, parities: nil,
      table: cast[StencilTable](0), mixed: cast[StencilTable](0)
    )
    if g.dstParity == MixedDestinations and loopParity != MixedDestinations:
      result.parities = stencilParities(route, ctx.handle)

    when K is PackedWord or K is PackedLane:
      require(v.order == AoSoA, "sites(Packed) requires a packed field")
      result.table = stencilWords(route, L, ctx.handle)
      result.mixed = stencilMixed(route, L, ctx.handle)
      result.stride = g.grid.geometry.outer
    else:
      let packed = ord(v.order == AoSoA)
      result.table = stencilTable(route, packed, ctx.handle)
      result.stride = g.grid.localSites
    return

  panic("field has no exchange for this stencil in the active Halo scope")

func permutedLane(word, lane, lanes: int): int =
  let offset = (word and (permutationFlag-1)) mod lanes
  if word < 2*permutationFlag: lane xor offset
  else: (lane + offset) mod lanes

proc readPhysical[T, K; L: static[int]](
  v: StencilInput[T, K];
  slot: int
): T {.untyped.} =
  let base = if slot >= 0: v.local else: v.halo
  let i = if slot >= 0: slot else: not slot
  type P = packedType(T, L)
  laneValue(cast[ptr UncheckedArray[P]](base)[i div L], i mod L)

func stencilRow[T, K](
  v: StencilInput[T, K];
  entry: StencilPoint
): int {.untyped.} =
  let k = componentIndex(entry.ordinal, v.entries-1)
  if v.parities != nil:
    let tag = cast[ptr UncheckedArray[int]](v.parities)[k]
    discard componentIndex(ord(tag != v.outputParity), 0)
  k*v.stride

proc stencilRead[T, K; L: static[int]](
  v: StencilInput[T, K];
  n: LaneIndex[L];
  entry: StencilPoint
): T {.untyped.} =
  let start = stencilRow(v, entry)
  when K is PackedLane:
    let code = v.table[start+n.outer]
    if code < mixedLimit:
      return readPhysical[T, K, L](v, v.mixed[(code-low(int))+n.lane])
    let word = if code >= 0: code else: not code
    let base = if code >= 0: v.local else: v.halo
    type P = packedType(T, L)
    let p = cast[ptr UncheckedArray[P]](base)
    if word < permutationFlag: return laneValue(p[word], n.lane)
    let source = (word and (permutationFlag-1)) div L
    laneValue(p[source], permutedLane(word, n.lane, L))
  else:
    if v.order == Lexicographic:
      let slot = v.table[start+n.slot]
      if slot >= 0: cast[ptr UncheckedArray[T]](v.local)[slot]
      else: cast[ptr UncheckedArray[T]](v.halo)[not slot]
    else:
      readPhysical[T, K, L](v, v.table[start+n.outer*L+n.lane])

proc stencilRead[T, K; L: static[int]](
  v: StencilInput[T, K];
  n: PackedIndex[L];
  entry: StencilPoint
): packedType(T, L) {.untyped.} =
  type P = packedType(T, L)
  let start = stencilRow(v, entry)
  let code = v.table[start+n.outer]
  if code < mixedLimit:
    result = default(P)
    for lane in 0..<L:
      let slot = v.mixed[(code-low(int))+lane]
      putLane(result, lane, readPhysical[T, K, L](v, slot))
  else:
    let word = if code >= 0: code else: not code
    let base = if code >= 0: v.local else: v.halo
    let p = cast[ptr UncheckedArray[P]](base)
    if word < permutationFlag: return p[word]
    let source = p[(word and (permutationFlag-1)) div L]
    result = default(P)
    for lane in 0..<L:
      putLane(result, lane, laneValue(source, permutedLane(word, lane, L)))

# These overloads type the original body. The outliner binds the field and
# stencil together before launch and specializes stencilRead for the domain.
proc `[]`*[T; L: static[int]](
  v: FieldView[T, Read];
  n: ShiftedSite[LaneIndex[L]]
): T {.untyped.} =
  panic("shifted field indexing requires a parallel site loop")

proc `[]`*[T; L: static[int]](
  v: FieldView[T, Read];
  n: ShiftedSite[PackedIndex[L]]
): packedType(T, L) {.untyped.} =
  panic("shifted field indexing requires a parallel site loop")
