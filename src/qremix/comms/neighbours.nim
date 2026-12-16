#[
file: src/qremix/comms/neighbours.nim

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

## Periodic shifts with Cshift and the deprecated NeighbourPlan API.
## Use newStencil and sequester Halo for neighbour reads in a kernel.
##
## Cshift comes from Grid (https://github.com/paboyle/Grid). Plans follow its
## stencils, and projection before an exchange follows their compressors. See
## ATTRIBUTION.md.

import qremix/backend/execution
import qremix/comms/job
import qremix/comms/packets
import qremix/field/private/nativeaccess

# The routes kept for reuse. A lattice has no more than this many neighbours
# in four dimensions.
const KeptRoutes = 16

type
  Route = ref object
    sites: SiteRoute
    destinationParity: int

type
  NeighbourPlan* {.deprecated: "use Stencil".} = ref object
    ## Reusable routes to the neighbours at each of several displacements
    domain: Lattice[RemixLanes]
    sourceParity: int
    routes: seq[Route]

  NeighbourPoint* {.deprecated: "use a stencil entry".} = object
    ## One displacement of a plan
    owner: NeighbourPlan
    index: int

type
  KnownRoute = object
    lattice, sourceParity: int
    delta: Coordinates
    route: Route

  RouteCache = ref object
    known: seq[KnownRoute] ## The last one used last

# Cshift looks its routes up here.
let recent = RouteCache(known: @[])

proc routeTo(
  l: Lattice[RemixLanes];
  displacement: openArray[int];
  sourceParity: int
): Route =
  let g = l.geometry
  var
    delta = default(Coordinates)
    tag = sourceParity
    signature = uint64(g.rank)
    owners: seq[int32] = @[]
    places: seq[int32] = @[]

  require(displacement.len == g.rank, "displacement rank differs from lattice")
  for d in 0..<g.rank:
    delta[d] = displacement[d]
    if g.checker >= 0 and g.mask[d] != 0: tag = tag xor (delta[d] and 1)

  # A collective plan must identify the same displacement on every rank.
  for d in 0..<g.rank:
    for part in [g.globalDims[d], g.rankGrid[d], g.mask[d], delta[d]]:
      signature = (signature xor agreed(part))*1099511628211'u64
  signature = signature xor agreed(g.checker)
  agree(
    activeJob(), MakingRoute, signature, agreed(sourceParity), always = true
  )

  # Reuse a route that is kept.
  for i in 0..<recent.known.len:
    let known = recent.known[i]
    if known.lattice == g.identity and known.sourceParity == sourceParity and
        known.delta == delta:
      recent.known.delete i
      recent.known.add known
      return known.route

  # Plan a new one and keep it. A full cache drops the least recently used.
  shiftedSites(l, delta, tag, owners, places)
  result = Route(
    sites: newRoute(l, l, @[], owners, places, false), destinationParity: tag
  )
  if recent.known.len == KeptRoutes: recent.known.delete 0
  recent.known.add KnownRoute(
    lattice: g.identity, sourceParity: sourceParity, delta: delta,
    route: result
  )

proc newNeighbourPlan*[V](
  l: Lattice[RemixLanes];
  displacements: openArray[V];
  sourceParity: int = UnsetParity
): NeighbourPlan {.untyped, deprecated: "use newStencil".} =
  ## Build a reusable route for each displacement on this lattice. A
  ## checkerboard plan also binds the parity of its source fields.
  agree(
    activeJob(), DeclaringPlan, agreed(displacements.len),
    agreed(sourceParity), always = true
  )
  require(displacements.len > 0, "empty displacement set")
  if l.geometry.checker < 0:
    require(sourceParity == UnsetParity, "full lattice has no source parity")
  else:
    require(
      sourceParity == Even or sourceParity == Odd,
      "plan needs a source parity"
    )

  result = NeighbourPlan(domain: l, sourceParity: sourceParity, routes: @[])
  for v in displacements: result.routes.add(routeTo(l, v, sourceParity))

func points*(p: NeighbourPlan): int {.deprecated: "use a stencil".} =
  p.routes.len

proc point*(p: NeighbourPlan; index: int): NeighbourPoint {.
  deprecated: "use a stencil entry".} =
  ## The plan's displacement of this ordinal, for prepare
  require(index >= 0 and index < p.routes.len, "point outside displacement set")
  NeighbourPoint(owner: p, index: index)

func ordinal(p: NeighbourPoint): int = p.index

proc destinationParity*(p: NeighbourPoint): int {.
  deprecated: "use a checkerboard stencil".} =
  ## The parity of a field shifted by this point
  require(p.owner != nil, "uninitialized neighbour point")
  p.owner.routes[p.index].destinationParity

proc shiftedBy[T](
  f: Field[T];
  route: Route;
  target: Location
): Field[T] {.untyped.} =
  result = newLike(f, route.destinationParity)
  atLocation(target):
    let src = f.view(Read)
    var dst = result.view(WriteDiscard)
    apply(
      route.sites, sitesOf(f, src), sitesOf(result, dst), shapeOf(f),
      isDeviceView(src)
    )

proc shifted[T](
  plan: NeighbourPlan;
  f: Field[T];
  p: NeighbourPoint;
  target: Location
): Field[T] {.untyped.} =
  require(
    plan != nil and p.owner == plan,
    "neighbour point belongs to another plan"
  )
  require(
    f.lattice.geometry.identity == plan.domain.geometry.identity,
    "neighbour source domain mismatch"
  )
  require(f.parity == plan.sourceParity, "neighbour source parity mismatch")
  shiftedBy(f, plan.routes[p.index], target)

template prepare*(plan, source, point: untyped): untyped {.
  untyped, deprecated: "use sequester Halo and field.exchange()".} =
  ## The source read lease and the completed neighbour data have the enclosing
  ## context's lifetime. The returned view is captured like any Read view.
  block:
    let held = source.view(Read)
    var snapshot = shifted(plan, source, point, executionLocation)

    snapshot.view(Read)

template prepare*(
  plan: untyped,
  source: untyped,
  point: untyped,
  wireType: untyped,
  project: untyped
): untyped {.untyped, deprecated: "exchange an explicitly projected field".} =
  ## Apply a point-dependent, device-callable projection before packing the
  ## halo. Both local and remote neighbours have the projected site type.
  block:
    let
      held = source.view(Read)
      grid = source.lattice
      leg = ordinal(point)
    var projected = grid.fieldWithLayout(wireType, fieldLayout(source))

    if source.parity != UnsetParity: projected.setParity(source.parity)

    const location = executionLocation
    within location:
      let input = source.view(Read)
      var output = projected.view(WriteDiscard)

      parallel for n in grid.sites(Dense): output[n] = project(input[n], leg)

    var snapshot = shifted(plan, projected, point, location)
    snapshot.view(Read)

proc shiftDirection[T](
  f: Field[T];
  mu: int,
  displacement: int;
  target: Location
): Field[T] {.untyped.} =
  let l = f.lattice
  var delta = newSeq[int](l.geometry.rank)

  require(mu >= 0 and mu < l.geometry.rank, "invalid Cshift dimension")
  delta[mu] = displacement
  shiftedBy(f, routeTo(l, delta, f.parity), target)

template Cshift*(field, mu, displacement: untyped): untyped {.untyped.} =
  ## Return a completed periodic shift along the selected axis.
  when declared(executionLocation):
    shiftDirection(field, mu, displacement, executionLocation)
  else: shiftDirection(field, mu, displacement, Accelerator)
