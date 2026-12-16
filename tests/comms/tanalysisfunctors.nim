#[
file: tests/comms/tanalysisfunctors.nim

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

## Rank-local operation models and the payload of actual stencil exchanges.

import qremix

type
  Pair = Vector[Real[D], 2]
  Component = object

func projectionKey(p: typedesc[Component]; e: StencilEntry): int =
  ord(e.offset[0] < 0)

func project(p: typedesc[Component]; x: Pair; key: int): Real[D] {.inline.} =
  x[key]

proc axpy(
  y: var Field[Real[D]]; x: Field[Real[D]]; a: float64
) =
  let l = x.lattice
  within Accelerator:
    let v = x.view(Read)
    var w = y.view(Write)
    parallel for n in l.sites(Packed): w[n] = w[n] + a*v[n]

proc multiply(y: var Field[Pair]; x: Field[Matrix[Real[D], 2]]) =
  let l = x.lattice
  within Accelerator:
    let v = x.view(Read)
    var w = y.view(Write)
    parallel for n in l.sites(Dense): w[n] = v[n]*w[n]

func twice(x: Real[D]): Real[D] {.inline.} = x + x

proc opaque(y: var Field[Real[D]]; x: Field[Real[D]]) =
  let l = x.lattice
  within Accelerator:
    let v = x.view(Read)
    var w = y.view(WriteDiscard)
    parallel for n in l.sites(Dense): w[n] = twice(v[n])

proc custom(y: var Field[Real[D]]; x: Field[Real[D]]) =
  let
    n = x.lattice.localSites
    bytes = n*sizeof(Real[D])
  modelCost(n, bytes, bytes):
    opaque(y, x)

proc checkCost(l: Lattice[RemixLanes]) =
  let
    n = l.localSites
    bytes = n*sizeof(Real[D])
  var
    x = l.newField(Real[D])
    y = x.newLike()
    m = l.newField(Matrix[Real[D], 2])
    v = l.newField(Pair)
    cost = newFunctor(Cost)
    outer = newFunctor(Cost)
  x.fill(makeReal[D](3))
  y.fill(makeReal[D](1))
  m.fill(default(Matrix[Real[D], 2]))
  v.fill(default(Pair))

  outer.apply cost.apply axpy(y, x, 2.0)
  require(cost.flops == 2*n and cost.unmodeledKernels == 0, "AXPY FLOPs")
  require(cost.bytesRead == 2*bytes and cost.bytesWritten == bytes,
          "AXPY traffic")
  require(cost.arithmeticIntensity == 2.0/24.0, "arithmetic intensity")
  require(outer.flops == cost.flops, "nested cost")
  within Host:
    let resultView = y.view(Read)
    for i in l.sites(Dense):
      require(resultView[i] == makeReal[D](7), "call must run once")

  cost.apply multiply(v, m)
  require(cost.flops == 6*n and cost.kernels == 1, "matrix-vector product")
  cost.apply opaque(y, x)
  require(cost.flops == 0 and cost.unmodeledKernels == 1, "opaque kernel")
  cost.apply custom(y, x)
  require(cost.flops == n and cost.bytesRead == bytes and
          cost.bytesWritten == bytes and cost.explicitModels == 1 and
          cost.unmodeledKernels == 0, "custom cost replaces opaque kernel")

proc exchangeBoth(src: Field[Pair]; s: StencilGeometry): int =
  sequester Halo(s), Async:
    src.exchange()
    discard src.exchange(Component)
  globalSum(1)

proc checkCommunication(l: Lattice[RemixLanes]) =
  let
    ranks = worldSize()
    width = l.geometry.globalDims[0]
    face = if ranks == 1: 0 else: l.geometry.full[1]
    s = l.newStencil()
  discard s.add([1, 0])
  discard s.add([3, 0])
  discard s.add([1 - width, 0])
  var
    x = l.newField(Pair)
    comm = newFunctor(Communication)
  x.fill(default(Pair))
  let
    before = transportBytes(SharedMemory) + transportBytes(DevicePeer) +
      transportBytes(GlobalMpi)
    count = comm.apply exchangeBoth(x, s)
    after = transportBytes(SharedMemory) + transportBytes(DevicePeer) +
      transportBytes(GlobalMpi)
  require(count == ranks, "communication changed the returned value")
  require(comm.reductions == 1 and comm.reductionBytes == sizeof(int),
          "reduction payload")
  # The periodic alias needs a second component at the same source site.
  require(comm.remoteSites == 7*face, "full and projected site count")
  require(comm.haloBytes == face*(3*sizeof(Pair) + 4*sizeof(Real[D])) and
          comm.haloBytes == after - before, "actual halo payload")
  require(comm.exchanges == 2 and comm.messages == 2*ord(ranks > 1),
          "one incoming message per exchange and peer")
  require(comm.boundarySites == 6*face and
          comm.interiorSites == 2*l.localSites - 6*face, "partition sizes")
  discard comm.apply globalSum(2)
  require(comm.reductions == 1 and comm.haloBytes == 0, "report reset")

remix.init()
let grid = newLattice([16*worldSize(), 8], mpi = [worldSize(), 1])
checkCost(grid)
checkCommunication(grid)
remix.finalize()
