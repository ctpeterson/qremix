#[
file: tests/comms/tstencilpatterns.nim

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

## Patterns of neighbours: the standard ones, and stencils that functions
## return, take and keep.

import qremix

const
  Dims = 3
  Near = axialStencil(Dims)
  Naik = axialStencil(Dims, [1, 3])
  Staples = stapleStencil(Dims)
  Planes = planarStencil(Dims)
  Cube = hypercubicStencil(Dims)

# A stencil kept as part of an object
type Keeper = object
  near: Stencil[Near]

func step(mu, distance: int): array[Dims, int] =
  result = default(array[Dims, int])
  result[mu] = distance

func own(dims, distance: int): StencilPattern =
  ## A pattern with arguments
  stencilPattern:
    here: [0, 0, 0]
    for mu in 0..<dims:
      if mu > 0:
        far[mu]: step(mu, distance)

# After own, which this calls
const Own = own(Dims, 2)

# A stencil as a function's result and as an argument
proc newNear(l: Lattice[RemixLanes]): Stencil[Near] = l.newStencil(Near)

proc difference(
  y: var Field[Real[D]];
  x: Field[Real[D]];
  s: Stencil[Near];
  mu: int
) =
  let l = x.lattice

  sequester Halo(s):
    x.exchange()
    within Accelerator:
      let
        p = x.view(Read)
        h = s.view(Read)
      var q = y.view(WriteDiscard)

      parallel for n in l.sites(Packed):
        q[n] = p[n -> h.forward[mu]] - p[n -> h.backward[mu]]

proc number(l: Lattice[RemixLanes]; x: Coordinates; delta: seq[int]): float64 =
  ## The number of the site at a displacement
  let dims = l.geometry.globalDims
  result = 0.0
  for d in countdown(Dims - 1, 0):
    let at = (x[d] + delta[d] + 4*dims[d]) mod dims[d]
    result = result*float64(dims[d]) + float64(at)

template check(
  l: Lattice[RemixLanes];
  x: Field[Real[D]];
  pattern: untyped,
  h: untyped;
  wanted: openArray[int];
  entry: untyped
) {.untyped.} =
  ## A named entry must read the site at the wanted displacement.
  block:
    let s = l.newStencil(pattern)
    var y = l.newField(Real[D])

    sequester Halo(s):
      x.exchange()
      within Accelerator:
        let
          p = x.view(Read)
          h = s.view(Read)
        var q = y.view(WriteDiscard)

        parallel for n in l.sites(Packed): q[n] = p[n -> entry]
    within Host:
      let seen = y.view(Read)

      for n in l.sites(Dense):
        let at = l.globalCoords(n, UnsetParity)

        require(seen[n].toDouble == number(l, at, @wanted),
                "a pattern's entry read the wrong site")

proc main() =
  let l = newLattice(
    [4*worldSize()*RemixLanes, 6, 8], mpi = [worldSize(), 1, 1],
    simd = [RemixLanes, 1, 1]
  )
  var
    x = l.newField(Real[D])
    y = l.newField(Real[D])

  within Accelerator:
    var p = x.view(WriteDiscard)

    parallel for n in l.sites(Dense):
      p[n] = makeReal[D](l.globalLinear(n, UnsetParity))

  check(l, x, Near, h, [0, 1, 0], h.forward[1])
  check(l, x, Near, h, [-1, 0, 0], h.backward[0])
  check(l, x, Naik, h, [3, 0, 0], h.forward[0, 3])
  check(l, x, Naik, h, [0, 0, -1], h.backward[2, 1])
  check(l, x, Staples, h, [1, 0, -1], h.side[0, 2])
  check(l, x, Staples, h, [-1, 0, 1], h.side[2, 0])
  check(l, x, Planes, h, [-1, 1, 0], h.diagonal[0, 1, -1, 1])
  check(l, x, Cube, h, [1, 0, -1], h.offset[1, 0, -1])
  check(l, x, Own, h, [0, 2, 0], h.far[1])
  check(l, x, forwardStencil(Dims, 2), h, [2, 0, 0], h.forward[0])
  check(l, x, backwardStencil(Dims, [2, 4]), h, [0, 0, -4], h.backward[2, 4])
  check(l, x, hypercubicStencil(Dims, 2), h, [-2, 1, 2], h.offset[-2, 1, 2])

  let keeper = Keeper(near: newNear(l))

  for mu in 0..<Dims:
    difference(y, x, keeper.near, mu)
    require(abs(sum(y).toDouble) == 0.0, "a difference must sum to zero")
  require(keeper.near.points == 2*Dims, "axial stencil")
  require(l.newStencil(Staples).points == 2*Dims + 6, "staple stencil")
  require(l.newStencil(Planes).points == 2*Dims + 12, "planar stencil")
  require(l.newStencil(Cube).points == 27, "hypercubic stencil")

  # A checkerboard's stencil has the parity of its source.
  let
    half = l.newCheckerboardLattice()
    fromOdd = half.newStencil(Odd, Near)
  var
    a = half.newField(Real[D])
    b = half.newField(Real[D])

  pickCheckerboard(Odd, a, x)
  b.setParity(Even)
  sequester Halo(fromOdd):
    a.exchange()
    within Accelerator:
      let
        p = a.view(Read)
        h = fromOdd.view(Read)
      var q = b.view(WriteDiscard)

      parallel for n in half.sites(Packed): q[n] = p[n -> h.forward[1]]
  within Host:
    let q = b.view(Read)

    for n in half.sites(Dense):
      let at = half.globalCoords(n, Even)

      require(q[n].toDouble == number(l, at, @[0, 1, 0]),
              "a pattern read the wrong site of a checkerboard")

remix.init()
main()
remix.finalize()
