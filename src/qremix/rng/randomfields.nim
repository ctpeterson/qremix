#[
file: src/qremix/rng/randomfields.nim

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

## One random stream per global site. The stream advances in component order,
## independently of MPI decomposition and physical storage layout.

import qremix/comms/communicator
import qremix/backend/execution
import random

proc newStreams[R](
  grid: Lattice[RemixLanes];
  algorithm: typedesc[R];
  seed: uint64;
  parity: int;
  target: Location
): Field[R] {.untyped.} =
  var shared = seed

  broadcast(shared)
  result = grid.newField(R, layout = Lexicographic)
  result.setParity(parity)
  atLocation(target):
    var streams = result.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      streams[n] = siteStream(R, shared, uint64(globalLinear(grid, n, parity)))

template newRNGField*[R](
  grid: Lattice[RemixLanes];
  algorithm: typedesc[R];
  seed: uint64 = 410338673'u64;
  parity: int = UnsetParity
): untyped {.untyped.} =
  ## Collective. Rank zero supplies the seed. Select parity on a checkerboard.
  newStreams(grid, R, seed, parity, operationLocation())

func drawInto[T: SomeFloat|Half; R](
  x: var T;
  r: var R;
  normal: bool
) {.untyped.} =
  if normal: x = convertPrecision(T, r.gaussian())
  else: x = convertPrecision(T, r.uniform())

func drawInto[P: static[int]; R](
  x: var Real[P];
  r: var R;
  normal: bool
) {.untyped.} =
  drawInto(x.value, r, normal)

func drawInto[P: static[int]; R](
  x: var Complex[P];
  r: var R;
  normal: bool
) {.untyped.} =
  drawInto(x.re, r, normal)
  drawInto(x.im, r, normal)

func drawInto[T, R; N: static[int]](
  x: var Vector[T, N];
  r: var R;
  normal: bool
) {.untyped.} =
  for i in 0..<N: drawInto(x.data[i], r, normal)

func drawInto[T, R; N: static[int]](
  x: var Matrix[T, N];
  r: var R;
  normal: bool
) {.untyped.} =
  for i in 0..<N:
    for j in 0..<N: drawInto(x.data[i][j], r, normal)

func drawInto[T, R; N: static[int]](
  x: var array[N, T];
  r: var R;
  normal: bool
) {.untyped.} =
  for i in 0..<N: drawInto(x[i], r, normal)

func uniform*[T, R](x: var T; r: var R) {.untyped.} = drawInto(x, r, false)

func gaussian*[T, R](x: var T; r: var R) {.untyped.} = drawInto(x, r, true)

proc fill[T, R; normal: static[bool]](
  dst: var Field[T];
  rng: var Field[R];
  target: Location
) {.untyped.} =
  let grid = dst.lattice
  require(grid.geometry.identity == rng.lattice.geometry.identity,
          "random fields require the same lattice")
  require(dst.parity == rng.parity, "random fields require equal parity")

  atLocation(target):
    var
      streams = rng.view(Write)
      values = dst.view(WriteDiscard)

    parallel for n in grid.sites(Dense):
      var
        state = streams[n]
        value = default(T)

      drawInto(value, state, normal)
      values[n] = value
      streams[n] = state

template uniform*[T, R](dst: var Field[T]; rng: var Field[R]) {.untyped.} =
  ## Fill every tensor component and advance the corresponding site stream.
  fill[T, R, false](dst, rng, operationLocation())

template gaussian*[T, R](dst: var Field[T]; rng: var Field[R]) {.untyped.} =
  ## Fill with independent, unit-variance real and imaginary components.
  fill[T, R, true](dst, rng, operationLocation())
