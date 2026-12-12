#[
file: src/qremix/comms/gather.nim

The MIT License (MIT)

Copyright (c) 2026 Curtis Taylor Peterson
Copyright (c) 2017 James C. Osborn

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

## Reusable point-to-point coordinate transfers. In a gather the local site is
## a destination and the remote coordinates identify its source. In a scatter
## the local site is a source and the coordinates identify its destination.
## Each destination has at most one writer. Sources can be used repeatedly.

import qremix/backend/execution
import qremix/comms/job
import qremix/comms/packets
import qremix/field/private/nativeaccess
import qremix/field/expressions

type
  SiteTransfer* = object
    ## A local site and the global coordinates of its partner on any rank
    local*: LaneIndex[RemixLanes]
    remote*: Coordinates

  CoordinatePlan* = ref object
    ## A reusable gather or scatter between the sites of two lattices
    route: SiteRoute
    source, destination: Lattice[RemixLanes]
    sourceParity, destinationParity: int

proc buildPlan(
  source: Lattice[RemixLanes],
  destination: Lattice[RemixLanes];
  sites: openArray[SiteTransfer];
  sourceParity: int,
  destinationParity: int;
  scatter: bool
): CoordinatePlan =
  let
    local = if scatter: source else: destination
    remote = if scatter: destination else: source
    remoteParity = if scatter: destinationParity else: sourceParity
  var
    signature = 14695981039346656037'u64
    localSlots: seq[int32] = @[]
    owners: seq[int32] = @[]
    remoteSlots: seq[int32] = @[]

  # Check the parities, and sign both lattices for the ranks to compare.
  for pair in [(source, sourceParity), (destination, destinationParity)]:
    let g = pair[0].geometry
    if g.checker < 0:
      require(pair[1] == UnsetParity, "a full lattice has no field parity")
    else:
      require(pair[1] == Even or pair[1] == Odd, "select checkerboard parity")
    for part in [pair[1], g.rank, g.checker]:
      signature = (signature xor agreed(part))*1099511628211'u64
    for d in 0..<g.rank:
      for part in [g.globalDims[d], g.rankGrid[d], g.simd[d], g.mask[d]]:
        signature = (signature xor agreed(part))*1099511628211'u64

  agree(
    activeJob(), if scatter: MakingScatter else: MakingGather,
    agreed(local.localSites), agreed(remote.localSites), signature, true
  )

  # The owner and slot of every remote site
  for i in 0..<sites.len:
    let entry = sites[i]
    require(
      entry.local.identity == local.geometry.identity,
      "coordinate transfer has a site from another lattice"
    )
    require(
      entry.local.slot >= 0 and entry.local.slot < local.localSites,
      "coordinate transfer has an invalid local site"
    )
    if remote.geometry.checker >= 0:
      require(
        remote.siteParity(entry.remote) == remoteParity,
        "remote coordinate has the wrong checkerboard parity"
      )
    localSlots.add int32(entry.local.slot)
    owners.add int32(remote.ownerRank(entry.remote))
    remoteSlots.add int32(remote.localSlot(entry.remote))

  CoordinatePlan(
    route: newRoute(local, remote, localSlots, owners, remoteSlots, scatter),
    source: source, destination: destination,
    sourceParity: sourceParity, destinationParity: destinationParity
  )

proc newGatherPlan*(
  source: Lattice[RemixLanes],
  destination: Lattice[RemixLanes];
  sites: openArray[SiteTransfer];
  sourceParity: int = UnsetParity;
  destinationParity: int = UnsetParity
): CoordinatePlan =
  ## Collectively prescribe the source coordinates for local destinations.
  buildPlan(source, destination, sites, sourceParity, destinationParity, false)

proc newScatterPlan*(
  source: Lattice[RemixLanes],
  destination: Lattice[RemixLanes];
  sites: openArray[SiteTransfer];
  sourceParity: int = UnsetParity;
  destinationParity: int = UnsetParity
): CoordinatePlan =
  ## Collectively prescribe destinations for the listed local source sites.
  buildPlan(source, destination, sites, sourceParity, destinationParity, true)

proc transferViews[T](
  plan: CoordinatePlan;
  dst: var Field[T];
  src: Field[T];
  target: Location
) {.untyped.} =
  atLocation(target):
    let input = src.view(Read)
    var output = fusionWrite(executionContext, dst, not plan.route.whole)
    apply(
      plan.route, sitesOf(src, input), sitesOf(dst, output), shapeOf(src),
      isDeviceView(input)
    )

proc transferAt*[T](
  plan: CoordinatePlan;
  dst: var Field[T];
  src: Field[T];
  target: Location
) {.untyped.} =
  ## Complete a coordinate transfer in the selected execution context. A
  ## partial map preserves previously initialized, unselected sites.
  require(plan != nil, "uninitialized coordinate plan")
  require(
    src.lattice.geometry.identity == plan.source.geometry.identity and
      dst.lattice.geometry.identity == plan.destination.geometry.identity,
    "fields differ from coordinate transfer domains"
  )
  require(
    src.parity == plan.sourceParity and dst.parity == plan.destinationParity,
    "field parity differs from map"
  )

  require(not sameStorage(dst, src), "use the single-field in-place transfer")
  transferViews(plan, dst, src, target)

template apply*[T](
  plan: CoordinatePlan;
  dst: var Field[T];
  src: Field[T]
) {.untyped.} =
  ## Complete a coordinate transfer in the enclosing execution context, or on
  ## the accelerator outside one.
  transferAt(plan, dst, src, operationLocation())

proc transferInPlace[T](
  plan: CoordinatePlan;
  field: var Field[T];
  target: Location
) {.untyped.} =
  var snapshot = newLike(field, field.parity)
  assignFieldAt(snapshot, field, target)
  transferAt(plan, field, snapshot, target)

template apply*[T](plan: CoordinatePlan; field: var Field[T]) {.untyped.} =
  ## Read from a snapshot when source and destination are the same field.
  transferInPlace(plan, field, operationLocation())
