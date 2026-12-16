#[
file: tests/comms/tstencilconstruction.nim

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

## A 3D stencil with nearest neighbors, three-link hops, and face diagonals.

import qremix

const Nd = 3

type Offset = array[Nd, int]

func axial(mu, distance: int): Offset =
  result = [0, 0, 0]
  result[mu] = distance

func faceDiagonal(mu, nu, a, b: int): Offset =
  result = axial(mu, a)
  result[nu] = b

proc checkConstruction(grid: Lattice[RemixLanes]) =
  # Physical displacements in flat declaration order. Keep this independent
  # of the constructors so a swapped axis or sign fails the numerical check.
  const
    offsets = [
      [0, 0, 0],
      [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
      [-3, 0, 0], [3, 0, 0], [0, -3, 0], [0, 3, 0], [0, 0, -3], [0, 0, 3],
      [-1, -1, 0], [-1, 1, 0], [1, -1, 0], [1, 1, 0],
      [-1, 0, -1], [-1, 0, 1], [1, 0, -1], [1, 0, 1],
      [0, -1, -1], [0, -1, 1], [0, 1, -1], [0, 1, 1]
    ]
    count = offsets.len
  let
    dims = grid.geometry.globalDims
    stencil = grid.newStencil:
      origin: [0, 0, 0]

      for mu in 0..<Nd:
        forward[mu]: axial(mu, 1)
        backward[mu]: axial(mu, -1)

      for mu in 0..<Nd:
        for sign in [-1, 1]:
          longHop[mu, sign]: axial(mu, 3*sign)

      for mu in 0..<Nd:
        for nu in (mu + 1)..<Nd:
          for a in [-1, 1]:
            for b in [-1, 1]:
              diagonal[mu, nu, a, b]: faceDiagonal(mu, nu, a, b)
  var
    src = grid.newField(Real[D])
    named = grid.newField(Vector[Real[D], count])
    flat = named.newLike()

  require(stencil.points == count, "incorrect number of declared neighbors")
  within Host:
    var p = src.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      p[n] = makeReal[D](grid.globalLinear(n, UnsetParity))

  sequester Halo(stencil):
    src.exchange()
    within Accelerator:
      let
        s = stencil.view(Read)
        p = src.view(Read)
      var
        d = named.view(WriteDiscard)
        f = flat.view(WriteDiscard)

      parallel for n in grid.sites(Packed):
        var k = 1

        d[n][0] = p[n -> s.origin]
        for mu in 0..<Nd:
          d[n][k] = p[n -> s.forward[mu]]
          d[n][k + 1] = p[n -> s.backward[mu]]
          k += 2
        for mu in 0..<Nd:
          for sign in [-1, 1]:
            d[n][k] = p[n -> s.longHop[mu, sign]]
            inc k
        for mu in 0..<Nd:
          for nu in (mu + 1)..<Nd:
            for a in [-1, 1]:
              for b in [-1, 1]:
                d[n][k] = p[n -> s.diagonal[mu, nu, a, b]]
                inc k
        for i in 0..<count: f[n][i] = p[n -> s[i]]

  within Host:
    let
      d = named.view(Read)
      f = flat.view(Read)

    for n in grid.sites(Dense):
      let x = grid.globalCoords(n, UnsetParity)

      for k in 0..<count:
        let
          delta = offsets[k]
          nx = (x[0] + delta[0] + dims[0]) mod dims[0]
          ny = (x[1] + delta[1] + dims[1]) mod dims[1]
          nz = (x[2] + delta[2] + dims[2]) mod dims[2]
          expected = makeReal[D](nx + dims[0]*(ny + dims[1]*nz))

        require(d[n][k] == expected,
                "named stencil entry selected the wrong site")
        require(f[n][k] == expected,
                "flat stencil ordinal selected the wrong site")

remix.init()
let
  ranks = worldSize()
  grid = newLattice([8*RemixLanes*ranks, 9, 10],
                    mpi = [ranks, 1, 1], simd = [RemixLanes, 1, 1])

checkConstruction(grid)
remix.finalize()
