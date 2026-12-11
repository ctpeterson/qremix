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
## bindings, and each execution context holds the buffers that it reads.
##
## Packed offsets, local and halo reads, and lane permutations follow Grid's
## stencil views (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

const
  # Checkerboard stencils may select different destination parities per entry.
  MixedDestinations = -2

type
  StencilGeometry* = ref object
    ## Periodic offsets and their compiled routes on one lattice.
    grid: Lattice[RemixLanes]
    identity, srcParity, dstParity: int
    offsets: seq[Coordinates]
    parities: seq[int]
    route: nil StencilRoute

type
  HaloBinding = object
    stencil: StencilGeometry
    field, revision, version: int
    data: Buffer
  HaloScope* = ref object
    ## Owns the exchanged buffers of fields. See Halo.
    stencils: seq[StencilGeometry]
    bindings: seq[HaloBinding]

type
  StencilTable = unchecked ptr UncheckedArray[int]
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
    table, mixed, parities: StencilTable
    stride, entries, outputParity: int
    order: FieldLayout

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
    route: nil, offsets: @[], parities: @[]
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

  if g.route != nil:
    g.route = nil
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
  if g.route != nil: return
  let
    grid = g.grid.geometry
    points = g.points
  agree(
    activeJob(), DeclaringPlan, agreed(points), agreed(g.srcParity),
    always = true
  )
  require(
    points > 0 and points <= high(int) div g.grid.localSites,
    "invalid stencil size"
  )

  var signature = uint64(grid.rank)
  for d in 0..<grid.rank:
    for part in [grid.globalDims[d], grid.rankGrid[d], grid.mask[d]]:
      signature = (signature xor agreed(part))*1099511628211'u64
    for k in 0..<points:
      signature = (signature xor agreed(g.offsets[k][d]))*1099511628211'u64
  signature = signature xor agreed(grid.checker)
  g.route = newStencilRoute(g.grid, g.offsets, g.parities, signature)

func geometry*(g: StencilGeometry): StencilGeometry = g

proc compiled(g: StencilGeometry): StencilRoute =
  let route = g.route
  if route == nil:
    panic("finish or exchange the stencil before opening its view\n")
  route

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
  let location = if onDevice(f.owner.buffer): Accelerator else: Host
  var ctx = newContext(location)
  let
    v = acquireRead(ctx, f)
    packed = f.order == AoSoA
    data = fetch(
      compiled(g).packets, places(completedData(v.lease), packed),
      SiteShape(bytes: sizeof(T), leaf: componentBytes(f)), packed,
      isDeviceView(v)
    )
    binding = HaloBinding(
      stencil: g, version: g.identity, field: identity(f.owner.buffer),
      revision: version(f.owner.buffer), data: data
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
    id = identity(f.owner.buffer)
    scope = haloScopes[haloScopes.len-1]
  var found = false
  for i in 0..<scope.bindings.len:
    if scope.bindings[i].field == id:
      fetch(scope, scope.bindings[i].stencil, f)
      found = true
  require(found, "refresh requires an exchanged field")

proc tableOf(ctx: Context; b: Buffer): StencilTable =
  cast[StencilTable](reading(ctx, b))

proc openStencil(ctx: Context; g: StencilGeometry): StencilCore =
  # Packed views share the geometry on this device across fields, kernels
  # and Halo scopes. The scalar expansion is needed only for Dense loops.
  let route = compiled(g)

  discard tableOf(ctx, route.wordTable)
  discard tableOf(ctx, route.mixedTable)
  StencilCore(
    stencil: g.identity, context: active(ctx).identity, count: g.points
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
    selected.context == active(ctx).identity,
    "stencil view belongs to a different execution context"
  )
  require(haloScopes.len > 0, "shifted reads require sequester Halo(stencil)")
  require(
    v.identity == d.lattice.geometry.identity,
    "field and loop lattice identities differ"
  )
  let
    storage = leased(v.lease, ctx)
    id = identity(storage)
    scope = haloScopes[haloScopes.len-1]
  for i in 0..<scope.bindings.len:
    let
      binding = scope.bindings[i]
      g = binding.stencil

    if binding.field != id or binding.version != selected.stencil or
        g.identity != selected.stencil: continue
    require(
      binding.revision == version(storage),
      "stale halo: call field.refresh()"
    )

    let
      route = compiled(g)
      loopParity =
        if g.dstParity == MixedDestinations: active(ctx).parity
        else: g.dstParity

    result = StencilInput[T, K](
      local: captureData(v.lease, ctx, loopParity),
      halo: reading(ctx, binding.data),
      order: v.order, entries: g.points, outputParity: loopParity,
      parities: nil, table: nil, mixed: nil
    )
    if g.dstParity == MixedDestinations and loopParity != MixedDestinations:
      result.parities = tableOf(ctx, route.parityTable)

    when K is PackedWord or K is PackedLane:
      require(v.order == AoSoA, "sites(Packed) requires a packed field")
      result.table = tableOf(ctx, route.wordTable)
      result.mixed = tableOf(ctx, route.mixedTable)
      result.stride = g.grid.geometry.outer
    else:
      result.table = tableOf(ctx, slotTable(route, v.order == AoSoA))
      result.stride = g.grid.localSites
    return

  panic("field has no exchange for this stencil in the active Halo scope")

func permutedLane(word, lane, lanes: int): int =
  let offset = (word and (ExclusiveLanes - 1)) mod lanes
  if word < RotatedLanes: lane xor offset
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
    let tag = v.parities[k]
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
    if code < MixedLanes:
      return readPhysical[T, K, L](v, v.mixed[(code-low(int))+n.lane])
    let word = if code >= 0: code else: not code
    let base = if code >= 0: v.local else: v.halo
    type P = packedType(T, L)
    let p = cast[ptr UncheckedArray[P]](base)
    if word < ExclusiveLanes: return laneValue(p[word], n.lane)
    let source = (word and (ExclusiveLanes - 1)) div L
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
  if code < MixedLanes:
    result = default(P)
    for lane in 0..<L:
      let slot = v.mixed[(code-low(int))+lane]
      putLane(result, lane, readPhysical[T, K, L](v, slot))
  else:
    let word = if code >= 0: code else: not code
    let base = if code >= 0: v.local else: v.halo
    let p = cast[ptr UncheckedArray[P]](base)
    if word < ExclusiveLanes: return p[word]
    let source = p[(word and (ExclusiveLanes - 1)) div L]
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
