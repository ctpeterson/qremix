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

## A point plan describes out(x) = source(x + displacement). Geometry and
## routing tables are reusable. Every acquisition exchanges current field data.
##
## Cshift comes from Grid (https://github.com/paboyle/Grid). Plans follow its
## stencils, and projection before an exchange follows their compressors. See
## ATTRIBUTION.md.

import qremix/field/private/nativeaccess
import qremix/backend/execution

type
  RouteRecord = object
    handle: pointer
    destinationParity: int
  Route = ref RouteRecord

type
  NeighbourPlan* = ref object
    domain: Lattice[RemixLanes]
    sourceParity: int
    routes: seq[Route]

  NeighbourPoint* = object
    owner: NeighbourPlan
    index: int

proc declarePlan(points, sourceParity: int) {.importc: "qcomm_declare".}

proc makeRoute(
  n: int;
  owners: ptr int,
  sources: ptr int,
  packed: ptr int;
  signature: uint64
): pointer {.importc: "qcomm_make_plan".}

proc freeRoute(p: pointer) {.importc: "qcomm_free_plan".}

proc exchange(
  p: pointer,
  src: pointer,
  dst: pointer;
  bytes: int,
  leaf: int,
  lanes: int,
  packed: int,
  gpu: int
) {.importc: "qcomm_apply".}

proc `=destroy`(p: RouteRecord) = freeRoute(p.handle)

proc `=wasMoved`(p: var RouteRecord) = p.handle = nil

func wrap(x, delta, extent: int): int =
  ## Safe for large positive or negative displacements, including low(int).
  let step = delta mod extent

  if step < 0:
    if x < -step: extent - (-step - x) else: x + step
  elif x >= extent - step: x - (extent - step)
  else: x + step

proc newPoint(
  l: Lattice[RemixLanes];
  delta: openArray[int];
  sourceParity: int
): Route =
  let g = l.geometry

  require(delta.len == g.rank, "displacement rank differs from lattice")

  var tag = sourceParity
  if g.checker >= 0:
    for d in 0..<g.rank:
      if g.mask[d] != 0: tag = tag xor (delta[d] and 1)

  # A collective plan must identify the same displacement on every rank.
  var signature = uint64(g.rank)
  for d in 0..<g.rank:
    for part in [g.globalDims[d], g.rankGrid[d], g.mask[d], delta[d]]:
      signature = (signature xor cast[uint64](part))*1099511628211'u64
  signature = signature xor cast[uint64](g.checker)

  let n = l.localSites
  var
    owners = newSeq[int](n)
    sources = newSeq[int](n)
    packed = newSeq[int](n)

  for i in 0..<n:
    var x = l.globalCoords(i, tag)
    for d in 0..<g.rank: x[d] = wrap(x[d], delta[d], g.globalDims[d])
    owners[i] = l.ownerRank(x)
    sources[i] = l.localSlot(x)
    packed[i] = l.packedSlot(i)

  Route(
    handle: makeRoute(
      n, addr owners[0], addr sources[0], addr packed[0], signature
    ),
    destinationParity: tag
  )

proc newNeighbourPlan*[V](
  l: Lattice[RemixLanes];
  displacements: openArray[V];
  sourceParity: int = UnsetParity
): NeighbourPlan {.untyped.} =
  ## Build a reusable route for each displacement on this lattice. A
  ## checkerboard plan also binds the parity of its source fields.
  declarePlan(displacements.len, sourceParity)
  require(displacements.len > 0, "empty displacement set")
  if l.geometry.checker < 0:
    require(sourceParity == UnsetParity, "full lattice has no source parity")
  else:
    require(
      sourceParity == Even or sourceParity == Odd,
      "plan needs a source parity"
    )

  result = NeighbourPlan(domain: l, sourceParity: sourceParity, routes: @[])
  for v in displacements: result.routes.add(newPoint(l, v, sourceParity))

func points*(p: NeighbourPlan): int = p.routes.len

proc point*(p: NeighbourPlan; index: int): NeighbourPoint =
  require(index >= 0 and index < p.routes.len, "point outside displacement set")
  NeighbourPoint(owner: p, index: index)

func ordinal(p: NeighbourPoint): int = p.index

proc destinationParity*(p: NeighbourPoint): int =
  require(p.owner != nil, "uninitialized neighbour point")
  p.owner.routes[p.index].destinationParity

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

  let route = plan.routes[p.index]
  result = newLike(f, route.destinationParity)

  let
    handle = route.handle
    leaf = componentBytes(f)
    lanes = storageLanes(f)
    packed = ord(fieldLayout(f) == AoSoA)

  if target == Host:
    within Host:
      let src = f.view(Read)
      var dst = result.view(WriteDiscard)

      exchange(
        handle, viewBuffer(src), viewBuffer(dst),
        sizeof(T), leaf, lanes, packed, 0
      )
  else:
    within Accelerator:
      let src = f.view(Read)
      var dst = result.view(WriteDiscard)

      exchange(
        handle, viewBuffer(src), viewBuffer(dst),
        sizeof(T), leaf, lanes, packed, ord(isDeviceView(src))
      )

template prepare*(plan, source, point: untyped): untyped {.untyped.} =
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
): untyped {.untyped.} =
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

  require(mu >= 0 and mu < l.geometry.rank, "invalid Cshift dimension")

  var delta = newSeq[int](l.geometry.rank)
  delta[mu] = displacement

  let plan = newNeighbourPlan(l, [delta], f.parity)
  shifted(plan, f, plan.point(0), target)

template Cshift*(field, mu, displacement: untyped): untyped {.untyped.} =
  ## Return a completed periodic shift along the selected axis.
  when declared(executionLocation):
    shiftDirection(field, mu, displacement, executionLocation)
  else: shiftDirection(field, mu, displacement, Accelerator)
