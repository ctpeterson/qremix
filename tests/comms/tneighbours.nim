#[
file: tests/comms/tneighbours.nim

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

## Coordinate oracle for the same program on CPU, HIP and CUDA. Run under MPI
## to exercise shared windows, device IPC, or the forced global route.

import qremix/comms/communicator
import qremix/backend/execution
import qremix/comms/neighbours
import fixtures/axialhalos

import std/envvars

func component(v: Vector[Real[D], 2]; leg: int): Real[D] = v[leg]

proc checkShift(
  l: Lattice[RemixLanes];
  tag: int;
  layout: FieldLayout
) {.untyped.} =
  let
    width = l.geometry.globalDims[0]
    height = l.geometry.globalDims[1]
    diagonal = l.newStencil(tag)
    corner = diagonal.add([-3, 1])
    # Keep the direction-dependent projection until stencils support it.
    offsets = [[-3, 1], [1 - width, 0]]
    plan = l.newNeighbourPlan(offsets, tag)
    axialPoint = plan.point(1)
    axialParity = axialPoint.destinationParity
    expectedTag = if tag == UnsetParity: tag else: tag xor 1
  var f = l.fieldWithLayout(Vector[Real[D], 2], layout)

  if tag != UnsetParity: f.setParity(tag)
  for epoch in 0..<2:
    var
      sample = newLike(f, tag)
      reduced = l.fieldWithLayout(Real[D], layout)

    if tag != UnsetParity: reduced.setParity(axialParity)
    within Host:
      var v = f.view(WriteDiscard)

      for n in l.sites(Dense):
        let x = l.globalCoords(n, tag)
        var value = default(Vector[Real[D], 2])

        value[0] = makeReal[D](x[0] + width*x[1] + 100000*epoch)
        value[1] = -value[0] - makeReal[D](1)
        v[n] = value

    # Reuse the stencil after changing the source. This displacement
    # preserves parity on the checkerboard.
    within Accelerator:
      let v = f.view(Read)
      var outp = sample.view(WriteDiscard)

      sequester Halo(diagonal):
        f.exchange()
        let s = diagonal.view(Read)

        parallel for n in l.sites(Dense): outp[n] = v[n -> s[corner]]
    within Host:
      let view = sample.view(Read)

      for n in l.sites(Dense):
        let
          x = l.globalCoords(n, tag)
          a = (x[0] + width - 3) mod width
          b = (x[1] + 1) mod height
          expected = makeReal[D](a + width*b + 100000*epoch)

        require(
          view[n][0] == expected and view[n][1] == -expected - makeReal[D](1),
          "diagonal stencil mismatch"
        )

    within Accelerator:
      let projected = plan.prepare(f, axialPoint, Real[D], component)
      var outp = reduced.view(WriteDiscard)

      parallel for n in l.sites(Dense): outp[n] = projected[n]
    within Host:
      let view = reduced.view(Read)

      for n in l.sites(Dense):
        let
          x = l.globalCoords(n, axialParity)
          expected = makeReal[D](
            (x[0] + 1) mod width + width*x[1] + 100000*epoch
          )

        require(
          view[n] == -expected - makeReal[D](1),
          "point-dependent projection mismatch"
        )

    var shifted = Cshift(f, 0, 1 - width)

    require(shifted.parity == expectedTag, "Cshift parity mismatch")
    within Host:
      let view = shifted.view(Read)

      for n in l.sites(Dense):
        let
          x = l.globalCoords(n, expectedTag)
          a = (x[0] + 1) mod width
          expected = makeReal[D](a + width*x[1] + 100000*epoch)

        require(
          view[n][0] == expected and view[n][1] == -expected - makeReal[D](1),
          "Cshift mismatch"
        )

proc checkRebinding(l: Lattice[RemixLanes]) =
  let
    width = l.geometry.globalDims[0]
    rank = worldRank()
    stencil = l.newStencil:
      east: [1, 0]

  for epoch in 0..<3:
    let
      packed = ((rank + epoch) and 1) == 0
      layout = if packed: AoSoA else: Lexicographic
    var
      src = l.fieldWithLayout(Real[D], layout)
      dest = newLike(src)

    template copyShift(location: static[Location]) {.untyped.} =
      within location:
        var init = src.view(WriteDiscard)

        parallel for n in l.sites(Dense):
          init[n] = makeReal[D](l.globalLinear(n, UnsetParity) + 10000*epoch)

      sequester Halo(stencil):
        src.exchange()
        within location:
          let
            v = src.view(Read)
            s = stencil.view(Read)
          var outp = dest.view(WriteDiscard)

          parallel for n in l.sites(Dense): outp[n] = v[n -> s.east]

    # Rebind the stencil to different layouts and locations on each rank.
    if packed: copyShift(Host)
    else: copyShift(Accelerator)
    within Host:
      let outp = dest.view(Read)

      for n in l.sites(Dense):
        let x = l.globalCoords(n, UnsetParity)

        require(
          outp[n] == makeReal[D](
            (x[0] + 1) mod width + width*x[1] + 10000*epoch
          ),
          "rebound halo mismatch"
        )

remix.init()
let ranks = worldSize()

require(
  nodeRankOf(worldRank()) == nodeRank(),
  "local communicator rank mismatch"
)
require(globalSum(worldRank()) == ranks*(ranks - 1) div 2, "global rank sum")
require(globalSum(1.0) == float64(ranks), "global real sum")
let
  # Keep an even number of checkerboard sites per folded lane.
  width = max(16, 4*RemixLanes)
  l = newLattice([width*ranks, 8], mpi = [ranks, 1], simd = [RemixLanes, 1])
  cb = l.newCheckerboardLattice()

checkShift(l, UnsetParity, AoSoA)
checkShift(l, UnsetParity, Lexicographic)
checkShift(cb, Even, AoSoA)
checkShift(cb, Odd, Lexicographic)

let expectedRoute = getEnv("REMIX_TEST_EXPECT_TRANSPORT")
if expectedRoute == "mixed":
  require(
    ranks == 4 and nodeSize() == 2,
    "mixed test needs two two-rank shared domains"
  )
  let grid = newLattice([16, 16], mpi = [2, 2], simd = [RemixLanes, 1])
  var source = grid.newField(Real[D])

  within Host:
    var v = source.view(WriteDiscard)

    for n in grid.sites(Dense):
      v[n] = makeReal[D](grid.globalLinear(n, UnsetParity))

  let
    stencil = grid.newStencil:
      corner: [-1, 1]
    priorShared = transportBytes(SharedMemory)
    priorMpi = transportBytes(GlobalMpi)

  var sample = source.newLike()
  sequester Halo(stencil):
    source.exchange()
    within Host:
      let
        v = source.view(Read)
        s = stencil.view(Read)
      var w = sample.view(WriteDiscard)

      parallel for n in grid.sites(Dense): w[n] = v[n -> s.corner]

  within Host:
    let v = sample.view(Read)

    for n in grid.sites(Dense):
      let x = grid.globalCoords(n, UnsetParity)

      require(
        v[n] == makeReal[D]((x[0] + 15) mod 16 + 16*((x[1] + 1) mod 16)),
        "mixed route site mismatch"
      )

  # Sixteen is the global extent. An 8x8 local box has seven same-node
  # samples on the same-node face and eight on the off-node face/corner.
  require(
    transportBytes(SharedMemory) - priorShared == 7*8,
    "mixed local byte count"
  )
  require(
    transportBytes(GlobalMpi) - priorMpi == 8*8,
    "mixed global byte count"
  )

let
  shared = globalSum(transportBytes(SharedMemory))
  peer = globalSum(transportBytes(DevicePeer))
  mpi = globalSum(transportBytes(GlobalMpi))

if ranks > 1: require(shared + peer + mpi > 0, "expected a distributed halo")
case expectedRoute
of "shared":
  require(
    shared > 0 and peer == 0 and mpi == 0,
    "expected shared-memory traffic only"
  )
of "peer":
  require(
    peer > 0 and shared == 0 and mpi == 0,
    "expected device IPC traffic only"
  )
of "global":
  require(
    mpi > 0 and shared == 0 and peer == 0,
    "expected global MPI traffic only"
  )
of "mixed":
  require(mpi > 0 and shared > 0, "expected shared and global traffic")
of "": discard
else: panic("unknown expected test transport")

checkRebinding(l)
checkAxialHalos()
print "checked neighbours; ranks=", ranks, " shared=", shared, " peer=", peer,
  " mpi=", mpi
remix.finalize()
