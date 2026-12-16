#[
file: tests/comms/tstencil.nim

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

## Exercise reusable stencil halos and the lifetime of a sequestration.

import qremix
import fixtures/stencilproducer

# Exercise the extension hooks independently of any halo implementation.
type LifetimeProbe = object

var probes {.threadvar.}: int

proc beginSequestration(kind: typedesc[LifetimeProbe]): int =
  inc probes
  probes

proc endSequestration(level: int) =
  require(level == probes, "sequestration exit order")
  dec probes

proc leaveEarly(grid: Lattice[RemixLanes]) =
  sequester LifetimeProbe, Halo(grid.newStencil()):
    sequester LifetimeProbe:
      require(probes == 2, "compound sequestration entry order")
      return

proc exchangedBytes(): int =
  transportBytes(GlobalMpi) + transportBytes(SharedMemory) +
    transportBytes(DevicePeer)

proc run(grid: Lattice[RemixLanes]) =
  let
    width = grid.geometry.globalDims[0]
    stencil = grid.newStencil()
    east = stencil.add([1, 0])
    west = stencil.add([-1, 0])
  var
    psi = grid.newField(Real[D])
    chi = psi.newLike()
    outp = psi.newLike()

  discard stencil.add([1, 0])
  within Host:
    var
      p = psi.view(WriteDiscard)
      c = chi.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      p[n] = makeReal[D](grid.coordinate(n, 0, UnsetParity))
      c[n] = makeReal[D](100)

  let prior = exchangedBytes()
  sequester Halo(stencil):
    stencil.exchange(psi, chi)
    let sent = exchangedBytes()

    if worldSize() > 1:
      # Two distinct faces per field, including when both have the same peer.
      require(sent - prior == 2*2*8*sizeof(Real[D]),
              "duplicate stencil entry sent duplicate data")

    for epoch in 0..<2:
      within Accelerator:
        let
          p = psi.view(Read)
          c = chi.view(Read)
          s = stencil.view(Read)
        var d = outp.view(WriteDiscard)

        parallel for n in grid.sites(Packed):
          d[n] = p[n -> s[east]] - p[n -> s[west]] + c[n -> s[east]]

      within Host:
        let d = outp.view(Read)

        for n in grid.sites(Dense):
          let
            x = grid.coordinate(n, 0, UnsetParity)
            diff = (x + 1) mod width - (x + width - 1) mod width

          require(d[n] == makeReal[D](diff + 100 + epoch),
                  "packed stencil mismatch")

      if epoch == 0:
        require(sent == exchangedBytes(), "a kernel repeated the halo exchange")
        within Accelerator:
          var c = chi.view(Write)

          parallel for n in grid.sites(Packed): c[n] = c[n] + makeReal[D](1)
        chi.refresh()

  # A surrounding execution context can finish after the Halo scope exits.
  within Accelerator:
    let p = psi.view(Read)
    var d = outp.view(WriteDiscard)

    sequester Halo(stencil):
      stencil.exchange(psi)
      let s = stencil.view(Read)

      parallel for n in grid.sites(Packed): d[n] = p[n -> s[east]]
  within Host:
    let d = outp.view(Read)

    for n in grid.sites(Dense):
      let x = grid.coordinate(n, 0, UnsetParity)

      require(d[n] == makeReal[D]((x + 1) mod width),
              "in-flight kernel lost its halo on scope exit")

proc checkTensor(
  grid: Lattice[RemixLanes];
  sourceParity: int,
  destParity: int;
  layout: FieldLayout
) =
  type Site = Vector[Real[D], 2]
  let st = grid.newStencil(sourceParity)

  # The origin comes first, so k is the second entry.
  discard st.add([0, 0])
  let
    k = st.add([1, 2])
    second = grid.newStencil(sourceParity)
    back = second.add([-1, -2])
    width = grid.geometry.globalDims[0]
    height = grid.geometry.globalDims[1]
  var
    src = grid.fieldWithLayout(Site, layout)
    dst = grid.fieldWithLayout(Site, layout)

  if sourceParity != UnsetParity:
    src.setParity(sourceParity)
    dst.setParity(destParity)
  within Accelerator:
    var v = src.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      let x = makeReal[D](grid.globalLinear(n, sourceParity))

      v[n][0] = x
      v[n][1] = 3.0*x + makeReal[D](2)

  sequester Halo(st, second):
    template evaluate(location, order: untyped) {.untyped.} =
      within location:
        let
          p = src.view(Read)
          f = st.view(Read)
          b = second.view(Read)
        var d = dst.view(WriteDiscard)

        parallel for n in grid.sites(order):
          d[n] = p[n -> f[k]] - p[n -> b[back]]

    template checkResult() {.untyped.} =
      within Host:
        let v = dst.view(Read)

        for n in grid.sites(Dense):
          let
            pos = grid.globalCoords(n, destParity)
            f = (pos[0] + 1) mod width + width*((pos[1] + 2) mod height)
            b = (pos[0] + width - 1) mod width +
                width*((pos[1] + height - 2) mod height)
            diff = makeReal[D](f - b)

          require(v[n][0] == diff and v[n][1] == 3.0*diff,
                  "tensor stencil mismatch")

    sequester Async:
      src.exchange()
      if layout == AoSoA: evaluate(Accelerator, Packed)
      else: evaluate(Accelerator, Dense)
    checkResult()

    # Reopen the same two snapshots at the other memory location.
    if layout == AoSoA: evaluate(Host, Packed)
    else: evaluate(Host, Dense)
    checkResult()

    # A refresh reaches both stencils. The sum cancels in the result.
    within Accelerator:
      var v = src.view(Write)

      parallel for n in grid.sites(Dense): v[n][0] = v[n][0] + makeReal[D](1)
    sequester Async:
      src.refresh()
      if layout == AoSoA: evaluate(Accelerator, Packed)
      else: evaluate(Accelerator, Dense)
    checkResult()

proc named(grid: Lattice[RemixLanes]) =
  let
    st = grid.newAxialStencil()
    width = grid.geometry.globalDims[0]
    height = grid.geometry.globalDims[1]
  var
    src = grid.newField(Real[D])
    dst = src.newLike()
    other = grid.newField(Real[S])
    last = grid.newField(Real[D])

  require(st.points == 9 and st.add([0, 0]) == 9,
          "named stencil ordinal after append")
  other.fill(makeReal[S](1))
  last.fill(makeReal[D](7))
  within Host:
    var p = src.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      p[n] = makeReal[D](grid.globalLinear(n, UnsetParity))

  sequester Halo(st):
    exchange(src, other, last)
    within Accelerator:
      let
        s = st.view(Read)
        p = last.view(Read)
      var d = dst.view(WriteDiscard)

      parallel for n in grid.sites(Packed): d[n] = p[n -> s.origin]
    within Host:
      let d = dst.view(Read)

      for n in grid.sites(Dense):
        require(d[n] == makeReal[D](7), "third exchanged field mismatch")

    for mu in 0..<dimensions:
      within Accelerator:
        let
          s = st.view(Read)
          p = src.view(Read)
        var d = dst.view(WriteDiscard)

        parallel for n in grid.sites(Packed):
          let
            near = p[n -> s.forward[mu]] - p[n -> s.backward[mu]]
            far = p[n -> s.longHop[mu, 1]] - p[n -> s.longHop[mu, -1]]

          d[n] = p[n -> s.origin] + near + far - p[n -> s[0]]
      within Host:
        let d = dst.view(Read)

        for n in grid.sites(Dense):
          let
            x = grid.coordinate(n, mu, UnsetParity)
            ext = if mu == 0: width else: height
            stride = if mu == 0: 1 else: width
            near = (x + 1) mod ext - (x + ext - 1) mod ext
            far = (x + 3) mod ext - (x + ext - 3) mod ext
            diff = near + far

          require(
            d[n] == makeReal[D](stride*diff), "named stencil family mismatch"
          )

proc exchangePair(east, west: StencilGeometry; x, y: Field[Real[D]]) =
  east.exchange(x)
  west.exchange(y)

proc refreshAndLeave(x: Field[Real[D]]) =
  sequester Async:
    x.refresh()
    return

proc interruptRefresh(x: Field[Real[D]]) {.raises.} =
  sequester Async:
    x.refresh()
    raise ValueError

proc checkOverlap(grid: Lattice[RemixLanes]; layout: FieldLayout) =
  let
    east = grid.newStencil()
    west = grid.newStencil()
    far = grid.newStencil()
    e = east.add([1, 0])
    w = west.add([-2, 0])
    hop = far.add([grid.geometry.full[0], 0])
  var
    x = grid.fieldWithLayout(Real[D], layout)
    y = x.newLike()
    middle = x.newLike()
    output = x.newLike()
    reference = x.newLike()
    visits = x.newLike()

  template chain(mode, order: untyped) {.untyped.} =
    visits.fill(makeReal[D](0))
    middle.fill(makeReal[D](-12345))
    output.fill(makeReal[D](-67890))
    sequester Halo(east, west):
      sequester mode:
        exchangePair(east, west, x, y)
        # Ranks may consume different pending halos before the next exchange.
        if worldRank() mod 2 == 0:
          within Host:
            let
              p = x.view(Read)
              st = east.view(Read)
            var tmp = output.view(WriteDiscard)

            parallel for n in grid.sites(Dense): tmp[n] = p[n -> st[e]]

        within Accelerator:
          let
            a = x.view(Read)
            b = y.view(Read)
            s = east.view(Read)
            t = west.view(Read)
          var
            m = middle.view(WriteDiscard)
            count = visits.view(Write)

          parallel for n in grid.sites(order):
            count[n] = count[n] + makeReal[D](1)
            m[n] = a[n -> s[e]] + b[n -> t[w]]
          parallel for n in grid.sites(order): m[n] = m[n] + a[n]

        # Every boundary result of the producer is part of the next input.
        east.exchange(middle)
        within Accelerator:
          let
            src = middle.view(Read)
            next = east.view(Read)
          var d = output.view(WriteDiscard)

          parallel for n in grid.sites(order): d[n] = src[n -> next[e]] - src[n]
        require(norm2(output) > 0.0, "reduction of the chained result")

  within Host:
    var
      a = x.view(WriteDiscard)
      b = y.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      let t = makeReal[D](grid.globalLinear(n, UnsetParity))

      a[n] = 2.0*t
      b[n] = t + makeReal[D](3)

  if layout == AoSoA:
    chain(Sync, Packed)
    within Host: reference := output
    chain(Async, Packed)
  else:
    chain(Sync, Dense)
    within Host: reference := output
    chain(Async, Dense)
  require(norm2(reference - output) == 0.0, "chained asynchronous halos")
  within Host:
    let counts = visits.view(Read)

    for n in grid.sites(Dense):
      require(
        counts[n] == makeReal[D](1), "a stencil site was skipped or repeated"
      )

  # Among multiple ranks every site is on the boundary for this displacement.
  sequester Halo(far):
    sequester Async:
      x.exchange()
      within Accelerator:
        let
          p = x.view(Read)
          s = far.view(Read)
        var d = output.view(WriteDiscard)

        parallel for n in grid.sites(Dense): d[n] = p[n -> s[hop]]
  within Host:
    let d = output.view(Read)

    for n in grid.sites(Dense):
      let
        coords = grid.globalCoords(n, UnsetParity)
        width = grid.geometry.globalDims[0]
        nx = (coords[0] + grid.geometry.full[0]) mod width

      require(
        d[n] == makeReal[D](2*(nx + width*coords[1])), "all-boundary loop"
      )

  sequester Halo(east):
    var caught = false

    x.exchange()
    x.fill(makeReal[D](9))
    refreshAndLeave(x)
    try: interruptRefresh(x)
    except ErrorCode as error: caught = error == ValueError
    require(caught, "exception did not leave Async")
    within Host:
      let
        a = x.view(Read)
        s = east.view(Read)
      var d = output.view(WriteDiscard)

      parallel for n in grid.sites(Dense): d[n] = a[n -> s[e]]
    require(norm2(output - x) == 0.0, "early return from an async refresh")

remix.init()
let
  ranks = worldSize()
  lattice = newLattice([4*RemixLanes*ranks, 8],
                       mpi = [ranks, 1], simd = [RemixLanes, 1])
leaveEarly(lattice)
require(probes == 0, "sequestration did not unwind on return")
run(lattice)
checkOverlap(lattice, AoSoA)
checkOverlap(lattice, Lexicographic)
named(lattice)
let cb = lattice.newCheckerboardLattice()
checkTensor(lattice, UnsetParity, UnsetParity, AoSoA)
if ranks > 1:
  let localOrder = if worldRank() mod 2 == 0: Lexicographic else: AoSoA
  checkTensor(lattice, UnsetParity, UnsetParity, localOrder)
checkTensor(cb, Even, Odd, AoSoA)
checkTensor(cb, Odd, Even, Lexicographic)
remix.finalize()
