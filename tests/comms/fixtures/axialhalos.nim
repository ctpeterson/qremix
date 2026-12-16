#[
file: tests/comms/fixtures/axialhalos.nim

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

## Check the sites and bytes of axial halos against individual coordinates.
## A plane can be needed by several hops, including across a periodic seam.

import qremix/backend/execution
import qremix/comms/communicator

type Offset = array[2, int]

proc receivedBytes(): int =
  transportBytes(GlobalMpi) + transportBytes(SharedMemory) +
    transportBytes(DevicePeer)

proc check(
  l: Lattice[RemixLanes];
  source: int;
  layout: FieldLayout;
  offsets: openArray[Offset]
) =
  let
    g = l.geometry
    stencil = l.newStencil(source)
    rank = worldRank()
  var
    src = l.fieldWithLayout(Real[D], layout)
    dst = l.fieldWithLayout(Real[D], layout)
    seen = newSeq[bool](l.globalSites)
    unique = 0

  for delta in offsets: discard stencil.add(delta)
  src.setParity(source)
  within Host:
    var v = src.view(WriteDiscard)

    for n in l.sites(Dense):
      v[n] = makeReal[D](l.globalLinear(n, source) + 1)

  let before = receivedBytes()
  sequester Halo(stencil):
    src.exchange()
    for k in 0..<offsets.len:
      let delta = offsets[k]
      var target = source

      # A lower-dimensional stencil on an extended lattice leaves its
      # leading coordinates unchanged.
      for d in 0..<2:
        target = target xor (delta[d] and g.mask[g.rank - 2 + d] and 1)
      dst.setParity(target)

      template readStep(order: untyped) {.untyped.} =
        within Accelerator:
          let
            v = src.view(Read)
            s = stencil.view(Read)
          var outp = dst.view(WriteDiscard)

          parallel for n in l.sites(order): outp[n] = v[n -> s[k]]

      if layout == AoSoA: readStep(Packed)
      else: readStep(Dense)
      within Host:
        let v = dst.view(Read)

        for n in l.sites(Dense):
          var
            x = l.globalCoords(n, target)
            value = 0

          for d in 0..<2:
            let mu = g.rank - 2 + d
            x[mu] = periodicShift(x[mu], delta[d], g.globalDims[mu])
          for d in countdown(g.rank - 1, 0):
            value = value*g.globalDims[d] + x[d]
          require(v[n] == makeReal[D](value + 1), "wrong stencil neighbour")
          let owner = l.ownerRank(x)
          if owner != rank:
            let i = owner*l.localSites + l.localSlot(x)
            if not seen[i]:
              seen[i] = true
              inc unique

    require(receivedBytes() - before == unique*sizeof(Real[D]),
            "halo did not receive every remote site exactly once")

proc checkAxialHalos*() =
  let
    ranks = worldSize()
    width = 4*RemixLanes
    height = if ranks mod 2 == 0: 5 else: 6
    grid = newLattice([width, height*ranks], mpi = [1, ranks],
                      simd = [RemixLanes, 1])
    half = grid.newCheckerboardLattice()
    hops = [[0, 1], [0, 3], [0, -1], [0, -3], [0, 1], [0, 0],
            [0, height*ranks + 3], [0, -2*height - 1], [width, -1],
            [1, 0], [0, high(int)], [0, low(int)]]

  # An odd extent on each rank changes the parity of the next rank's origin.
  check(grid, UnsetParity, AoSoA, hops)
  check(half, Even, AoSoA, hops)
  check(half, Odd, Lexicographic, hops)
  check(grid.extend(3), UnsetParity, AoSoA, hops)

  # Split the halved dimension across ranks and lanes. When this is the
  # only masked axis, a whole physical plane can be absent.
  let
    split = newLattice([width*ranks, 6], mpi = [ranks, 1],
                       simd = [RemixLanes, 1])
    steps = [[1, 0], [3, 0], [-3, 0], [2*width + 1, 0], [-width, 0],
             [1 - width*ranks, 0], [0, -1]]

  check(split.newCheckerboardLattice(), Odd, AoSoA, steps)
  check(split.newCheckerboardLattice([1, 0]), Even, Lexicographic, steps)

  # Distribute both axes and halve the second. Several displacements
  # reach the same rank from opposite ends, leaving a gap or overlapping.
  if ranks mod 2 == 0:
    let
      tiles = newLattice([2*width, 8*(ranks div 2)], mpi = [2, ranks div 2],
                         simd = [RemixLanes, 1])
      checker = tiles.newCheckerboardLattice(checkerDim = 1)

    check(checker, Even, AoSoA, [[-1, 0], [2, 0], [0, 3], [0, -2]])
    check(checker, Odd, Lexicographic,
          [[width - 1, 0], [-2, 0], [0, 5], [0, -4]])

  # The unmasked axis can have odd extent. A shift by its full period
  # leaves only the other component of [1, 5].
  let odd = newLattice([width*ranks, 5], mpi = [ranks, 1],
                       simd = [RemixLanes, 1])
  check(odd.newCheckerboardLattice([1, 0]), Odd, AoSoA,
        [[1, 0], [-1, 0], [0, 2], [1, 5], [-2, 0]])

  # A diagonal alongside axial hops uses the general site table.
  check(grid, UnsetParity, AoSoA, [[0, 1], [1, 1], [0, -1]])
