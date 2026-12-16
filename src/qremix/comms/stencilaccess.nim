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
  StencilEntry* = object
    ## Original displacement, before periodic wrapping, and its flat index.
    ordinal*, dimensions*: int
    offset*: Coordinates

  ProjectionRoute = ref object
    keys: seq[int]
    table: Buffer
    route: StencilRoute

  StencilGeometry* = ref object
    ## Periodic offsets and their compiled routes on one lattice.
    grid: Lattice[RemixLanes]
    identity, srcParity, dstParity: int
    offsets: seq[Coordinates]
    parities: seq[int]
    route: nil StencilRoute
    projections: seq[ProjectionRoute]

type
  ExchangeMode* = enum
    ## How `sequester` runs the exchanges in it. Sync completes each one at
    ## once. Async lets kernels compute interior sites while halos arrive.
    Sync, Async

type
  Projection = ref object
    id: int
    source: Buffer
    layout: FieldLayout
    shape: SiteShape
    pack: SitePacker
    plan: ProjectionRoute

  HaloBinding = object
    projection: nil Projection
    route: StencilRoute
    stencil: StencilGeometry
    field, revision, version: int
    data: Buffer
    pending: nil PendingFetch
  HaloExchangeScope = ref object
    mode: ExchangeMode
    holds: seq[HaloHold]
  HaloHold = object
    source: Buffer
    onDevice: bool
    binding: int

  CombinedPartition = object
    routes: seq[StencilRoute]
    words: bool
    sites: SitePartition

  MappedRoute = object
    ## A route read at the sites of a coarser lattice than the loop's
    route: StencilRoute
    map: LatticeMap[RemixLanes]

  MappedPartition = object
    routes, mapped: seq[StencilRoute]
    source, target: seq[int]
    words: bool
    sites: SitePartition

  HaloScope* = ref object
    ## Owns the exchanged buffers of fields. See Halo.
    stencils: seq[StencilGeometry]
    bindings: seq[HaloBinding]
    exchanges: seq[HaloExchangeScope]
    partitions: seq[CombinedPartition]
    mappedPartitions: seq[MappedPartition]

type
  ProjectedHalo*[T, U, P] = object
    ## A projected exchange in the current Halo scope. No field storage.
    id: int
  ProjectedView*[T, U, P] = object
    ## Only shifted reads are defined. The stencil point selects the key.
    id: int
    source: FieldView[T, Read]

  StencilCore* = object
    ## A read view tied to the context that opened the stencil.
    stencil, context, count: int
  StencilPoint* = object
    ## A single entry selected by name, family indices, or flat ordinal.
    ordinal: int
  ShiftedSite[I] = object
    site: I
    point: StencilPoint

type
  Numbers[T] = unchecked ptr UncheckedArray[T]
  StencilInput[T, K] {.view.} = object
    local: pointer
    apart: int ## Bytes from the field to its halo
    rows: Numbers[uint32]
    entries, mixed: Numbers[int32]
    parities: Numbers[int]
    points, outputParity: int
    order: FieldLayout

type
  StencilSchedule = object
    routes: seq[StencilRoute]
    mapped: seq[MappedRoute]
    pending: seq[PendingFetch]
    interior: int
    order: unchecked ptr UncheckedArray[int32]

var haloScopes {.threadvar.}: seq[HaloScope]

proc beginSequestration*(s: HaloScope): HaloScope =
  haloScopes.add(s)
  s

proc endSequestration*(s: HaloScope) = discard haloScopes.pop()

proc beginSequestration*(mode: ExchangeMode): HaloExchangeScope =
  ## Enter `sequester Sync` or `sequester Async` within a Halo scope.
  require(haloScopes.len > 0, "exchange modes require sequester Halo(stencil)")
  result = HaloExchangeScope(mode: mode, holds: @[])
  haloScopes[haloScopes.len-1].exchanges.add result

proc endSequestration*(s: HaloExchangeScope) =
  ## Collectively finish the scope's pending exchanges, and release the fields
  ## that they read.
  let halo = haloScopes[haloScopes.len-1]
  for i in 0..<s.holds.len:
    let
      hold = s.holds[i]
      pending = halo.bindings[hold.binding].pending
    if pending != nil: finishFetch(pending)
    halo.bindings[hold.binding].pending = nil
    close(hold.source, hold.onDevice, Reading)
  discard halo.exchanges.pop()

proc newStencilGeometry*(
  l: Lattice[RemixLanes];
  sourceParity: int = UnsetParity
): StencilGeometry =
  ## A stencil without entries. On a checkerboard it takes the parity of its
  ## source fields; a full lattice has none.
  if l.geometry.checker < 0:
    require(sourceParity == UnsetParity, "full lattice has no stencil parity")
  else:
    require(
      sourceParity == Even or sourceParity == Odd,
      "checkerboard stencil needs a source parity"
    )

  StencilGeometry(
    grid: l, identity: newIdentity(), srcParity: sourceParity,
    route: nil, offsets: @[], parities: @[], projections: @[]
  )

proc newStencil*(l: Lattice[RemixLanes]): StencilGeometry =
  ## Build a stencil incrementally with add. Entries are numbered from zero.
  newStencilGeometry(l)

func points*(g: StencilGeometry): int = g.offsets.len

proc addStencilEntry*(g: StencilGeometry; delta: openArray[int]): int =
  ## Append a displacement and return its flat ordinal. A finished stencil
  ## gets a new identity, and its route is built again when it is next
  ## finished or exchanged. On an extended lattice, a displacement without
  ## the dimensions in front moves within the others, as a stencil of the
  ## lattice it was extended from would.
  let
    grid = g.grid.geometry
    missing = grid.rank - delta.len
  var
    offset = default(Coordinates)
    parity = g.srcParity

  require(
    missing >= 0 and missing <= grid.extension,
    "stencil displacement rank differs from lattice"
  )
  for d in 0..<grid.rank:
    offset[d] = if d < missing: 0 else: delta[d - missing]
    if grid.checker >= 0:
      parity = parity xor (grid.mask[d] and offset[d] and 1)

  if g.route != nil:
    g.route = nil
    g.projections = @[]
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
  var signature = uint64(grid.rank)
  agree(
    activeJob(), DeclaringPlan, agreed(points), agreed(g.srcParity),
    always = true
  )
  require(
    points > 0 and points <= high(int) div g.grid.localSites,
    "invalid stencil size"
  )

  # A collective route must identify the same stencil on every rank.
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

func projectionId(p: nil Projection): int =
  if p == nil: 0 else: p.id

func projectionId[T](v: FieldView[T, Read]): int = 0

func projectionId[T, U, P](v: ProjectedView[T, U, P]): int = v.id

func sourceView[T](v: FieldView[T, Read]): FieldView[T, Read] = v

func sourceView[T, U, P](v: ProjectedView[T, U, P]): FieldView[T, Read] =
  v.source

func order[T, U, P](v: ProjectedView[T, U, P]): FieldLayout = v.source.order

proc fetchBuffer(
  scope: HaloScope;
  g: StencilGeometry;
  source: Buffer;
  shape: SiteShape;
  packed: bool;
  projection: nil Projection = nil
) =
  # Exchange where the source is current. Only the compact halo needs to
  # migrate if a later view opens at the other location.
  let
    device = onDevice(source)
    route = if projection == nil: compiled(g) else: projection.plan.route
    packets = route.packets
    pack: nil SitePacker = if projection == nil: nil else: projection.pack
    asynchronous = scope.exchanges.len > 0 and
      scope.exchanges[scope.exchanges.len-1].mode == Async
  var
    i = 0
    pending: nil PendingFetch = nil

  # The field's binding to this stencil, if it has one
  while i < scope.bindings.len:
    if scope.bindings[i].field == identity(source) and
        scope.bindings[i].stencil == g and
        projectionId(scope.bindings[i].projection) == projectionId(projection):
      break
    inc i
  if i < scope.bindings.len:
    require(
      scope.bindings[i].pending == nil,
      "halo exchange already pending for this field and stencil"
    )

  let
    sites = places(open(source, device, Reading), packed)
    data =
      if asynchronous:
        let transfer = startFetch(packets, sites, shape, packed, device, pack)
        pending = transfer
        scope.exchanges[scope.exchanges.len-1].holds.add(
          HaloHold(source: source, onDevice: device, binding: i)
        )
        transfer.data
      else:
        let buffer = fetch(packets, sites, shape, packed, device, pack)
        close(source, device, Reading)
        buffer
    binding = HaloBinding(
      stencil: g, field: identity(source), revision: version(source),
      version: g.identity, data: data, pending: pending,
      projection: projection, route: route
    )
  if observingCommunication():
    # Count at initiation, including async work that completes later.
    let
      interior = partition(@[route], false).interior
      n = received(packets)
    recordHalo(n, n*shape.bytes, receivedMessages(packets),
               interior, g.grid.localSites - interior)
  if i == scope.bindings.len: scope.bindings.add binding
  else: scope.bindings[i] = binding

proc fetch[T](scope: HaloScope; g: StencilGeometry; f: Field[T]) {.untyped.} =
  require(
    g.grid.geometry.identity == f.lattice.geometry.identity and
      g.srcParity == f.parity,
    "stencil exchange lattice or parity mismatch"
  )
  finishStencil(g)

  fetchBuffer(
    scope, g, f.owner.buffer,
    SiteShape(bytes: sizeof(T), leaf: componentBytes(f)), f.order == AoSoA
  )

proc newHaloScope*[S](s: S): HaloScope {.untyped.} =
  ## Part of Halo.
  HaloScope(stencils: @[s.geometry], bindings: @[])

proc including*[S](scope: HaloScope; s: S): HaloScope {.untyped.} =
  ## Part of Halo.
  scope.stencils.add(s.geometry)
  scope

template Halo*(
  stencil: untyped;
  others: varargs[untyped]
): untyped {.plugin: "../compiler/stencilsyntax".}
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

template exchange*(
  stencil: untyped,
  first: untyped,
  second: untyped;
  others: varargs[untyped]
) {.plugin: "../compiler/stencilsyntax".}
  ## Exchange three or more fields. If the first argument is a stencil, the
  ## fields are exchanged for it, else for every stencil of the innermost
  ## Halo scope.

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
      let
        b = scope.bindings[i]
        p = b.projection
      if p == nil:
        fetch(scope, b.stencil, f)
      else:
        require(b.version == b.stencil.identity and
                f.parity == b.stencil.srcParity,
                "repeat projected exchange after changing stencil or parity")
        fetchBuffer(scope, b.stencil, p.source, p.shape, p.layout == AoSoA, p)
      found = true
  require(found, "refresh requires an exchanged field")

proc openStencil(ctx: Context; g: StencilGeometry): StencilCore =
  discard compiled(g)
  StencilCore(
    stencil: g.identity, context: active(ctx).identity, count: g.points
  )

proc acquireRead(ctx: Context; g: StencilGeometry): StencilCore =
  openStencil(ctx, g)

func core*(s: StencilCore): StencilCore {.acceleratorInline.} = s

func `[]`*(s: StencilCore; k: int): StencilPoint {.acceleratorInline.} =
  StencilPoint(ordinal: componentIndex(k, s.count - 1))

func stencilOrdinal(
  k: int
): StencilPoint {.acceleratorInline.} = StencilPoint(ordinal: k)

func `->`*[I](n: I; entry: StencilPoint): ShiftedSite[I] =
  ## Select the neighbor of this site when indexing a field in a kernel.
  ShiftedSite[I](site: n, point: entry)

func newStencilSchedule(): StencilSchedule = StencilSchedule()

func interiorOrder(plan: StencilSchedule): unchecked ptr UncheckedArray[int32] =
  plan.order

func stencilIndex(
  order: unchecked ptr UncheckedArray[int32];
  i: int
): int {.acceleratorInline.} =
  if order == nil: i else: int(order[i])

proc needHalo[V, S, K; L: static[int]](
  plan: var StencilSchedule;
  field: V;
  stencil: S;
  ctx: Context;
  d: Domain[K, L]
) {.untyped.} =
  if haloScopes.len == 0: return # bindStencil diagnoses a missing scope.
  let scope = haloScopes[haloScopes.len-1]
  if scope.exchanges.len == 0: return
  require(
    sourceView(field).identity == d.lattice.geometry.identity,
    "field and loop lattice identities differ"
  )
  require(
    stencil.core.context == active(ctx).identity,
    "stencil view belongs to a different execution context"
  )
  let id = identity(leased(sourceView(field).lease, ctx))
  for i in 0..<scope.bindings.len:
    let
      b = scope.bindings[i]
      t = b.pending
    if b.version == stencil.core.stencil and b.field == id and t != nil and
        projectionId(b.projection) == projectionId(field):
      if not available(t):
        let route = b.route
        if route notin plan.routes: plan.routes.add route
        if t notin plan.pending: plan.pending.add t
      return

proc needMappedHalo[V, S, K; L: static[int]](
  plan: var StencilSchedule;
  field: V;
  stencil: S;
  ctx: Context;
  d: Domain[K, L];
  m: LatticeMap[L]
) {.untyped.} =
  ## As needHalo, for a field of a coarser lattice than the loop's, read at
  ## the neighbours of the sites that hold the loop's.
  if haloScopes.len == 0: return
  let scope = haloScopes[haloScopes.len-1]
  if scope.exchanges.len == 0: return
  require(
    sourceView(field).identity == m.target.identity,
    "a field read at `n -> lattice` has to be on that lattice"
  )
  require(
    stencil.core.context == active(ctx).identity,
    "stencil view belongs to a different execution context"
  )
  let id = identity(leased(sourceView(field).lease, ctx))
  for i in 0..<scope.bindings.len:
    let
      b = scope.bindings[i]
      t = b.pending
    if b.version == stencil.core.stencil and b.field == id and t != nil and
        projectionId(b.projection) == projectionId(field):
      if not available(t):
        let route = b.route
        var known = false
        for k in 0..<plan.mapped.len:
          if plan.mapped[k].route == route and
              plan.mapped[k].map.source.identity == m.source.identity:
            known = true
        if not known: plan.mapped.add MappedRoute(route: route, map: m)
        if t notin plan.pending: plan.pending.add t
      return

proc awaitHalo[V, S](
  field: V;
  stencil: S;
  ctx: Context
) {.untyped.} =
  ## Wait for a halo that a loop reads at the sites of an inner loop.
  if haloScopes.len == 0: return
  let
    scope = haloScopes[haloScopes.len-1]
    id = identity(leased(sourceView(field).lease, ctx))
  for i in 0..<scope.bindings.len:
    let
      b = scope.bindings[i]
      t = b.pending
    if b.version == stencil.core.stencil and b.field == id and t != nil and
        projectionId(b.projection) == projectionId(field):
      if not available(t): makeReady(t)
      return

proc mappedCombined(
  scope: HaloScope;
  plan: StencilSchedule;
  words: bool;
  count: int
): SitePartition =
  ## The partition of a loop that reads halos at the sites of coarser
  ## lattices too
  var
    mapped: seq[StencilRoute] = @[]
    source: seq[int] = @[]
    target: seq[int] = @[]
  for k in 0..<plan.mapped.len:
    mapped.add plan.mapped[k].route
    source.add plan.mapped[k].map.source.identity
    target.add plan.mapped[k].map.target.identity
  for i in 0..<scope.mappedPartitions.len:
    let cached = scope.mappedPartitions[i]
    if cached.words == words and cached.routes == plan.routes and
        cached.mapped == mapped and cached.source == source and
        cached.target == target:
      return cached.sites

  # Where each site or word of the loop is on the coarser lattices
  var images: seq[seq[int32]] = @[]
  for k in 0..<plan.mapped.len:
    let m = plan.mapped[k].map
    var image = newSeq[int32](count)
    for i in 0..<count:
      image[i] =
        if words: int32(targetOuter(m, i))
        else:
          int32(targetOuter(m, i div RemixLanes)*RemixLanes + i mod RemixLanes)
    images.add image
  result = partition(plan.routes, mapped, images, words, count)
  scope.mappedPartitions.add MappedPartition(
    routes: plan.routes, mapped: mapped, source: source, target: target,
    words: words, sites: result
  )

proc combined(
  scope: HaloScope;
  routes: seq[StencilRoute];
  words: bool
): SitePartition =
  if routes.len == 1: return partition(routes, words)
  for i in 0..<scope.partitions.len:
    let cached = scope.partitions[i]
    if cached.words == words and cached.routes == routes: return cached.sites
  result = partition(routes, words)
  scope.partitions.add CombinedPartition(
    routes: routes, words: words, sites: result
  )

proc scheduleSites(
  plan: var StencilSchedule;
  ctx: Context;
  words: bool;
  count: int
) =
  plan.interior = count
  if plan.pending.len == 0: return
  let
    scope = haloScopes[haloScopes.len-1]
    sites =
      if plan.mapped.len == 0: combined(scope, plan.routes, words)
      else: mappedCombined(scope, plan, words, count)
    indices = sites.order
  plan.interior = sites.interior
  if indices != nil:
    plan.order = cast[unchecked ptr UncheckedArray[int32]](
      reading(ctx, indices)
    )

proc schedule[K; L: static[int]](
  plan: var StencilSchedule;
  ctx: Context;
  d: var Domain[K, L];
  count: int
) {.untyped.} =
  scheduleSites(plan, ctx, K is PackedWord, count)
  # The partition numbers scalar sites in packed order for every layout.
  if plan.order != nil: d.packed = true

proc finishBoundary(plan: StencilSchedule) =
  for i in 0..<plan.pending.len: makeReady(plan.pending[i])

func boundaryOrder(plan: StencilSchedule): unchecked ptr UncheckedArray[int32] =
  if plan.order == nil: return nil
  cast[unchecked ptr UncheckedArray[int32]](
    cast[uint](plan.order) + uint(plan.interior*sizeof(int32))
  )

template launchStencil(
  ctx: untyped,
  name: untyped,
  env: untyped,
  count: untyped,
  plan: untyped,
  body: untyped,
  bindBoundary: untyped
) {.untyped.} =
  launch(ctx, name, addr env, plan.interior, body)
  if plan.interior < count:
    finishBoundary(plan)
    bindBoundary
    env.order = boundaryOrder(plan)
    launch(ctx, name, addr env, count - plan.interior, body)

proc haloData(
  ctx: Context;
  binding: HaloBinding;
  plan: StencilSchedule
): pointer =
  let pending = binding.pending
  if pending != nil and not pending.ready:
    require(pending in plan.pending, "unplanned read of a pending halo")
    return cast[pointer](0)
  reading(ctx, binding.data)

proc bindInput[T, S, K; L: static[int]](
  v: FieldView[T, Read];
  projection: int;
  s: S;
  ctx: Context;
  d: Domain[K, L];
  plan: StencilSchedule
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
        g.identity != selected.stencil or
        projectionId(binding.projection) != projection: continue
    require(
      binding.revision == version(storage),
      "stale halo: call field.refresh()"
    )

    let
      route = binding.route
      loopParity =
        if g.dstParity == MixedDestinations: active(ctx).parity
        else: g.dstParity

    when K is PackedWord or K is PackedLane:
      require(v.order == AoSoA, "sites(Packed) requires a packed field")
    let
      local = captureData(v.lease, ctx, loopParity)
      halo = haloData(ctx, binding, plan)
      # A GPU has no use for entries of words. Compilers move arithmetic past
      # the branches that it takes to read them, so that all neighbours are in
      # registers at once.
      table =
        when K is PackedWord: route.wordTable
        else: slotTable(route, v.order == AoSoA)

    result = StencilInput[T, K](
      local: local, apart: cast[int](halo) - cast[int](local),
      order: v.order, outputParity: loopParity, points: g.points,
      rows: cast[Numbers[uint32]](reading(ctx, table.rows)),
      entries: cast[Numbers[int32]](reading(ctx, table.entries)),
      parities: nil, mixed: nil
    )
    when K is PackedWord:
      result.mixed = cast[Numbers[int32]](reading(ctx, route.mixedTable))
    if g.dstParity == MixedDestinations and loopParity != MixedDestinations:
      result.parities = cast[Numbers[int]](reading(ctx, route.parityTable))
    return

  panic("field has no exchange for this stencil in the active Halo scope")

func partAt[C](
  base: pointer;
  offset: int
): ptr C {.untyped, acceleratorInline.} =
  cast[ptr C](offsetPointer(base, offset))

# These read the component C at an offset in each site, which may be all of it.

proc readPhysical[C, T, K; L: static[int]](
  v: StencilInput[T, K];
  slot: int,
  offset: int
): C {.untyped, acceleratorInline.} =
  # There is one base, whose memory a GPU then knows. With a choice of two,
  # compilers may load either from an address on the stack.
  type P = packedType(T, L)
  let
    received = slot shr 63
    i = slot xor received
    at = wordOf(i, L)*sizeof(P) + offset + (received and v.apart)
  laneValue(partAt[packedType(C, L)](v.local, at)[], laneOf(i, L))

func neighbour[T, K](
  v: StencilInput[T, K];
  site: int,
  step: int;
  point: StencilPoint
): int {.untyped, acceleratorInline.} =
  ## The entry of a site for a point of the stencil
  let k = componentIndex(point.ordinal, v.points - 1)
  if v.parities != nil:
    let tag = v.parities[k]
    discard componentIndex(ord(tag != v.outputParity), 0)
  site*step + int(v.entries[int(v.rows[site])*v.points + k])

proc readShifted[T, K, C; L: static[int]](
  v: StencilInput[T, K];
  n: LaneIndex[L];
  entry: StencilPoint;
  offset: int;
  part: typedesc[C]
): C {.untyped, acceleratorInline.} =
  when K is PackedLane:
    readPhysical[C, T, K, L](
      v, neighbour(v, n.outer*L + n.lane, 1, entry), offset
    )
  else:
    if v.order == Lexicographic:
      let
        slot = neighbour(v, n.slot, 1, entry)
        received = slot shr 63
        # The components of a scalar site are smaller than those of a word.
        at = (slot xor received)*sizeof(T) + offset div L
      partAt[C](v.local, at + (received and v.apart))[]
    else:
      readPhysical[C, T, K, L](
        v, neighbour(v, n.outer*L + n.lane, 1, entry), offset
      )

proc gather[T, K, C, Q; L: static[int]](
  v: StencilInput[T, K];
  n: PackedIndex[L];
  entry: int,
  offset: int;
  part: typedesc[C];
  room: var Q
) {.untyped, noinline.} =
  ## The lanes of a word that is not stored as such
  type P = packedType(T, L)
  let
    received = entry shr 63
    code = entry xor received
    kind = code and (LaneKinds - 1)
    first = wordOf(code, LaneKinds)
  if kind == MixedLanes:
    for lane in 0..<L:
      let slot = int(v.mixed[first + lane])
      putLane(room, lane, readPhysical[C, T, K, L](v, slot, offset))
  else:
    let at = wordOf(first, L)*sizeof(P) + offset + (received and v.apart)
    room = rearrange(
      partAt[Q](v.local, at)[], laneOf(first, L), kind == RotatedLanes
    )

proc placeShifted[T, K, C, Q; L: static[int]](
  v: StencilInput[T, K];
  n: PackedIndex[L];
  entry: StencilPoint;
  offset: int;
  part: typedesc[C];
  room: var Q
): ptr Q {.untyped, inline.} =
  ## Where the word is. Most are in the field, and need no copy.
  type P = packedType(T, L)
  let
    found = neighbour(v, n.outer, LaneKinds*L, entry)
    received = found shr 63
    code = found xor received
  if (code and (LaneKinds - 1)) == StraightLanes:
    let at = wordOf(code, LaneKinds*L)*sizeof(P) + offset
    partAt[Q](v.local, at + (received and v.apart))
  else:
    gather(v, n, found, offset, C, room)
    addr room

template readShifted[T, K, C; L: static[int]](
  v: StencilInput[T, K];
  n: PackedIndex[L];
  entry: StencilPoint;
  offset: int;
  part: typedesc[C]
): untyped {.untyped.} =
  type Room = packedType(C, L)
  var room {.noinit.}: Room
  placeShifted(v, n, entry, offset, C, room)[]

template bindStencil(v, s, ctx, d, plan: untyped): untyped {.untyped.} =
  bindView(v, s, ctx, d, plan)

proc bindView[T, S, K; L: static[int]](
  v: FieldView[T, Read];
  s: S;
  ctx: Context;
  d: Domain[K, L];
  plan: StencilSchedule
): StencilInput[T, K] {.untyped.} =
  bindInput(v, 0, s, ctx, d, plan)

template stencilRead(v, n, entry: untyped): untyped {.untyped.} =
  readEntry(v, n, entry)

template stencilPart(v, n, entry, i: untyped): untyped {.untyped.} =
  readPart(v, n, entry, i)

template stencilPart(v, n, entry, i, j: untyped): untyped {.untyped.} =
  readPart(v, n, entry, i, j)

template readEntry[T, K, I](
  v: StencilInput[T, K];
  n: I;
  entry: StencilPoint
): untyped {.untyped.} =
  readShifted(v, n, entry, 0, T)

template readPart[T, K, I; N: static[int]](
  v: StencilInput[Vector[T, N], K];
  n: I;
  entry: StencilPoint;
  i: int
): untyped {.untyped.} =
  readShifted(
    v, n, entry, componentIndex(i, N - 1)*sizeof(packedType(T, RemixLanes)), T
  )

template readPart[T, K, I; N: static[int]; G](
  v: StencilInput[TaggedMatrix[T, N, G], K];
  n: I;
  entry: StencilPoint;
  i: int,
  j: int
): untyped {.untyped.} =
  readShifted(
    v, n, entry,
    (componentIndex(i, N - 1)*N + componentIndex(j, N - 1))*
      sizeof(packedType(T, RemixLanes)),
    T
  )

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

include qremix/comms/projections
