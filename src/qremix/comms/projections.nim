#[
file: src/qremix/comms/projections.nim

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

## Directional projection. A single projection function serves two purposes.
## It transforms outgoing sites during packing and local sites on demand.
## Included in execution.nim to share its private view and kernel operations.
## Projection during packing follows Grid (https://github.com/paboyle/Grid).
## See ATTRIBUTION.md.

type
  PacketRange = object
    count: int
  ProjectSites[T, U, P] = object
    source: SitePlaces
    target: Numbers[U]
    keys: Numbers[int]
  ProjectedInput[T, U, P, K] {.view.} = object
    sites: StencilInput[T, K]
    keys: Numbers[int]

# The pack kernel runs over the outgoing packet, including repeated sites
# with different keys. Its indices do not belong to the source lattice.
func loopCount(d: PacketRange): int = d.count
func kernelDomain(d: PacketRange): PacketRange = d
func siteAt(d: PacketRange; i: int): int {.acceleratorInline.} = i
func storageSite(d: PacketRange; i: int): int {.acceleratorInline.} = i
iterator siteIndices(d: PacketRange): int =
  for i in 0..<d.count: yield i

func capture[T, U, P](m: ProjectSites[T, U, P]): ProjectSites[T, U, P] = m

proc loadSlot[T](data: Address; slot: int; packed: bool): T {.
  untyped, acceleratorInline
.} =
  if packed:
    type W = packedType(T, RemixLanes)
    let words = cast[Numbers[W]](data)
    laneValue(words[wordOf(slot, RemixLanes)], laneOf(slot, RemixLanes))
  else: cast[Numbers[T]](data)[slot]

proc projectSite[T, U, P](m: ProjectSites[T, U, P]; i: int) {.
  untyped, acceleratorInline
.} =
  let
    slot = slotOf(m.source, i)
    x = loadSlot[T](m.source.data, slot, m.source.packed)
  m.target[i] = project(P, x, m.keys[i])

proc packProjection[T, U, P](
  source: SitePlaces; target, keys: Address; count: int; device: bool
) {.untyped.} =
  let m = ProjectSites[T, U, P](
    source: source, target: cast[Numbers[U]](target),
    keys: cast[Numbers[int]](keys)
  )
  if device:
    within Accelerator:
      let parallelRegion = ParallelRegion()
      for i in siteIndices(PacketRange(count: count)): projectSite(m, i)
    finish(mainStream())
  else:
    proc run(m: ptr ProjectSites[T, U, P]; first, past: int) {.cdecl.} =
      for i in first..<past: projectSite(m[], i)
    shareRange(count, addr m, cast[RangeBody](run))

proc projectedRoute[P](g: StencilGeometry): ProjectionRoute {.untyped.} =
  finishStencil(g)
  var
    keys = newSeq[int](g.points)
    signature = uint64(g.points)
  for i in 0..<g.points:
    keys[i] = projectionKey(P, StencilEntry(
      ordinal: i, dimensions: g.grid.geometry.rank, offset: g.offsets[i]
    ))
    signature = (signature xor agreed(keys[i]))*1099511628211'u64
  for i in 0..<g.projections.len:
    let plan = g.projections[i]
    if plan.keys == keys: return plan
  let route = newStencilRoute(g.grid, g.offsets, g.parities, signature, keys)
  result = ProjectionRoute(keys: keys, table: newTable(keys), route: route)
  g.projections.add result

proc exchangeProjected[T, U, P](
  f: Field[T]; output: typedesc[U]; projection: typedesc[P]
): ProjectedHalo[T, U, P] {.untyped.} =
  discard capture(default(U))
  let
    scope = haloScope()
    id = newIdentity()
    shape = SiteShape(bytes: sizeof(U), leaf: leafBytes(default(U)))
  for i in 0..<scope.stencils.len:
    let g = scope.stencils[i]
    require(
      g.grid.geometry.identity == f.lattice.geometry.identity and
        g.srcParity == f.parity,
      "stencil exchange lattice or parity mismatch"
    )
    let p = Projection(
      id: id, source: f.owner.buffer, layout: f.order, shape: shape,
      pack: packProjection[T, U, P], plan: projectedRoute[P](g)
    )
    fetchBuffer(scope, g, p.source, shape, f.order == AoSoA, p)
  ProjectedHalo[T, U, P](id: id)

template exchange*[T, P](
  f: Field[T]; projection: typedesc[P]
): untyped {.untyped.} =
  ## Exchange just the requested projection of each remote site.
  exchangeProjected(f, typeof(project(P, default(T), 0)), P)

proc openProjected[T, U, P](
  ctx: Context; h: ProjectedHalo[T, U, P]
): ProjectedView[T, U, P] {.untyped.} =
  let scope = haloScope()
  for i in 0..<scope.bindings.len:
    let b = scope.bindings[i]
    let p = b.projection
    if p != nil and p.id == h.id:
      recordFieldView(bytes(p.source), true, false)
      return ProjectedView[T, U, P](
        id: h.id, source: FieldView[T, Read](
          lease: lend(ctx, p.source, Reading), order: p.layout,
          identity: b.stencil.grid.geometry.identity, tag: b.stencil.srcParity,
          count: b.stencil.grid.localSites
        )
      )
  panic("projected exchange belongs to a different Halo scope")

template view*[T, U, P](
  h: ProjectedHalo[T, U, P]; mode: typedesc[Read]
): ProjectedView[T, U, P] {.untyped.} =
  openProjected(executionContext, h)

proc bindView[T, U, P, S, K; L: static[int]](
  v: ProjectedView[T, U, P]; s: S; ctx: Context; d: Domain[K, L];
  plan: StencilSchedule
): ProjectedInput[T, U, P, K] {.untyped.} =
  let sites = bindInput(v.source, v.id, s, ctx, d, plan)
  let scope = haloScope()
  for i in 0..<scope.bindings.len:
    let b = scope.bindings[i]
    let p = b.projection
    if p != nil and p.id == v.id and b.version == s.core.stencil:
      return ProjectedInput[T, U, P, K](
        sites: sites, keys: cast[Numbers[int]](reading(ctx, p.plan.table))
      )
  panic("missing projected halo")

proc projectedLane[T, U, P, K](
  v: ProjectedInput[T, U, P, K]; slot, key: int
): U {.untyped, acceleratorInline.} =
  let packed = v.sites.order == AoSoA
  if slot < 0:
    let halo = offsetPointer(v.sites.local, v.sites.apart)
    loadSlot[U](halo, not slot, packed)
  else:
    project(P, loadSlot[T](v.sites.local, slot, packed), key)

proc readEntry[T, U, P, K; L: static[int]](
  v: ProjectedInput[T, U, P, K]; n: LaneIndex[L]; entry: StencilPoint
): U {.untyped, acceleratorInline.} =
  let
    i = if v.sites.order == AoSoA: n.outer*L + n.lane else: n.slot
    slot = neighbour(v.sites, i, 1, entry)
  projectedLane(v, slot, v.keys[entry.ordinal])

proc readEntry[T, U, P, K; L: static[int]](
  v: ProjectedInput[T, U, P, K]; n: PackedIndex[L]; entry: StencilPoint
): packedType(U, L) {.untyped, acceleratorInline.} =
  let
    found = neighbour(v.sites, n.outer, LaneKinds*L, entry)
    key = v.keys[entry.ordinal]
    code = if found < 0: not found else: found
    kind = code mod LaneKinds
    first = code div LaneKinds
  type
    Source = packedType(T, L)
    Target = packedType(U, L)
  if kind != MixedLanes:
    # Permute after projection so only the smaller word needs rearranging.
    let word = first div L
    var value = default(Target)
    if found < 0:
      let halo = offsetPointer(v.sites.local, v.sites.apart)
      value = cast[Numbers[Target]](halo)[word]
    else:
      let x = cast[Numbers[Source]](v.sites.local)[word]
      when compiles(project(P, x, key)):
        value = project(P, x, key)
      else:
        for lane in 0..<L:
          putLane(value, lane, project(P, laneValue(x, lane), key))
    if kind == StraightLanes: return value
    return rearrange(value, first mod L, kind == RotatedLanes)
  result = default(Target)
  for lane in 0..<L:
    let slot = int(v.sites.mixed[first + lane])
    putLane(result, lane, projectedLane(v, slot, key))

template readPart[T, U, P, K, I](
  v: ProjectedInput[T, U, P, K]; n: I; entry: StencilPoint; i: int
): untyped {.untyped.} =
  readEntry(v, n, entry)[i]

template readPart[T, U, P, K, I](
  v: ProjectedInput[T, U, P, K]; n: I; entry: StencilPoint; i, j: int
): untyped {.untyped.} =
  readEntry(v, n, entry)[i, j]

proc `[]`*[T, U, P; L: static[int]](
  v: ProjectedView[T, U, P]; n: ShiftedSite[LaneIndex[L]]
): U {.untyped.} =
  panic("shifted field indexing requires a parallel site loop")

proc `[]`*[T, U, P; L: static[int]](
  v: ProjectedView[T, U, P]; n: ShiftedSite[PackedIndex[L]]
): packedType(U, L) {.untyped.} =
  panic("shifted field indexing requires a parallel site loop")
