#[
file: src/qremix/layout/coordinates.nim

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

## Coordinate queries inside scalar and packed numerical kernels. A kernel
## that asks its lattice for coordinates and nothing else asks the
## SiteCoordinates of the lattice instead.

import geometry
import qremix/field/tensors

# Identifies the module of packed coordinate queries to the loop compiler.
type CoordinateLibrary* = object

func globalLinear*[L: static[int]](
  l: Lattice[L];
  n: PackedIndex[L];
  parity: int
): Word[int, L] {.untyped, semantics: "remix.siteCoordinates".} =
  ## The global lexicographic index of the site in each lane of the word
  result = default(Word[int, L])
  for i in unpackSites(shapeOf(l.geometry), n):
    result.data[i.lane] = globalLinear(l, i, parity)

func globalLinear*[L: static[int]](
  c: SiteCoordinates[L];
  n: PackedIndex[L];
  parity: int
): Word[int, L] {.untyped.} =
  ## The global lexicographic index of the site in each lane of a word of
  ## the lattice of c
  result = default(Word[int, L])
  for i in unpackSites(c.shape, n):
    result.data[i.lane] = globalLinear(c, i, parity)

func coordinate*[L: static[int]](
  l: Lattice[L];
  n: PackedIndex[L];
  axis: int,
  parity: int
): Word[int, L] {.untyped, semantics: "remix.siteCoordinates".} =
  ## The global coordinate along the axis of the site in each lane of the
  ## word
  result = default(Word[int, L])
  for i in unpackSites(shapeOf(l.geometry), n):
    result.data[i.lane] = coordinate(l, i, axis, parity)

func coordinate*[L: static[int]](
  c: SiteCoordinates[L];
  n: PackedIndex[L];
  axis: int,
  parity: int
): Word[int, L] {.untyped.} =
  ## The global coordinate along the axis of the site in each lane of a word
  ## of the lattice of c
  result = default(Word[int, L])
  for i in unpackSites(c.shape, n):
    result.data[i.lane] = coordinate(c, i, axis, parity)
