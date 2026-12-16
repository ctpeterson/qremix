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

type Component = object

func projectionKey(p: typedesc[Component]; entry: StencilEntry): int =
  ord(entry.offset[0] < 0)

func project(
  p: typedesc[Component]; v: Vector[Real[D], 2]; key: int
): Real[D] = v[key]

proc checkShift(
  l: Lattice[RemixLanes];
  tag: int;
  layout: FieldLayout
) =
  let
    width = l.geometry.globalDims[0]
    height = l.geometry.globalDims[1]
    diagonal = l.newStencil(tag)
    corner = diagonal.add([-3, 1])
    axial = l.newStencil(tag)
    point = axial.add([1 - width, 0])
    expectedTag = if tag == UnsetParity: tag else: tag xor 1
  var f = l.fieldWithLayout(Vector[Real[D], 2], layout)

  if tag != UnsetParity: f.setParity(tag)
  for epoch in 0..<2:
    var
      sample = newLike(f, tag)
      reduced = l.fieldWithLayout(Real[D], layout)

    if tag != UnsetParity: reduced.setParity(expectedTag)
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

    sequester Halo(axial):
      let half = f.exchange(Component)
      within Accelerator:
        let
          projected = half.view(Read)
          s = axial.view(Read)
        var outp = reduced.view(WriteDiscard)

        parallel for n in l.sites(Dense): outp[n] = projected[n -> s[point]]
    within Host:
      let view = reduced.view(Read)

      for n in l.sites(Dense):
        let
          x = l.globalCoords(n, expectedTag)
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

proc checkProjection(l: Lattice[RemixLanes]; diagonal: bool) =
  # A +1 shift lies inside the +3 face. Its periodic alias selects the
  # other component. The diagonal, when present, reuses the +1 face.
  let
    width = l.geometry.globalDims[0]
    height = l.geometry.globalDims[1]
    st = l.newStencil()
    near = st.add([1, 0])
    far = st.add([3, 0])
    alias = st.add([1 - width, 0])
    extra = if diagonal: st.add([1, 1]) else: st.add([1, 0])
  var
    src = l.newField(Vector[Real[D], 2])
    dst = l.newField(Real[D])

  proc bytes(): int =
    transportBytes(GlobalMpi) + transportBytes(SharedMemory) +
      transportBytes(DevicePeer)

  template initialize(epoch: int) {.untyped.} =
    within Accelerator:
      var w = src.view(WriteDiscard)
      parallel for n in l.sites(Dense):
        var x = default(Vector[Real[D], 2])
        x[0] = makeReal[D](l.globalLinear(n, UnsetParity) + epoch)
        x[1] = x[0] + makeReal[D](1000)
        w[n] = x

  initialize(0)
  sequester Halo(st):
    let
      before = bytes()
      half = src.exchange(Component)
      count = if worldSize() == 1: 0 else: 4*height
    require(bytes() - before == count*sizeof(Real[D]),
            "wrong number of distinct projected sites")
    src.exchange()
    for epoch in 0..<2:
      if epoch > 0:
        initialize(epoch)
        src.refresh()
      within Accelerator:
        let
          h = half.view(Read)
          f = src.view(Read)
          s = st.view(Read)
        var w = dst.view(WriteDiscard)
        parallel for n in l.sites(Packed):
          w[n] = h[n -> s[near]] + h[n -> s[far]] + h[n -> s[alias]] +
            h[n -> s[extra]] + f[n -> s[alias]][0]
      within Host:
        let v = dst.view(Read)
        for n in l.sites(Dense):
          let
            x = l.globalCoords(n, UnsetParity)
            a = (x[0] + 1) mod width + width*x[1]
            b = (x[0] + 3) mod width + width*x[1]
            c = (x[0] + 1) mod width + width*((x[1] + ord(diagonal)) mod height)
          require(v[n] == makeReal[D](3*a + b + c + 1000 + 5*epoch),
                  "projected and full halos differ")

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
checkProjection(l, false)
checkProjection(l, true)
print "checked neighbours; ranks=", ranks, " shared=", shared, " peer=", peer,
  " mpi=", mpi
remix.finalize()
