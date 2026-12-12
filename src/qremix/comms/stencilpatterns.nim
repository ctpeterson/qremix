#[
file: src/qremix/comms/stencilpatterns.nim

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

## Patterns of neighbours. A pattern names the entries of a stencil and says
## how far away they are. It is known during compilation, so the functions
## here can be called for constants:
##
##     const Near = axialStencil(4)
##
## `lattice.newStencil(Near)` makes a stencil, of type `Stencil[Near]`.

import std/strutils

type
  StencilPattern* = string
    ## Entries, as in `forward,0:1,0;`

type
  PatternLibrary = object

func addDisplacement*(pattern: var string; delta: openArray[int]) =
  ## Part of stencilPattern.
  pattern.add ":"
  for d in 0..<delta.len:
    if d > 0: pattern.add ","
    pattern.add $delta[d]

func displacements*(pattern: string): seq[seq[int]] =
  ## The displacements of the entries, in their order
  result = @[]
  for entry in pattern.split(';'):
    if entry.len == 0: continue
    var delta: seq[int] = @[]
    for part in entry.split(':')[1].split(','):
      var
        distance = 0
        sign = 1
      for c in part:
        if c == '-': sign = -1
        else: distance = 10*distance + ord(c) - ord('0')
      delta.add sign*distance
    result.add delta

template describedStencil(
  library: typedesc;
  body: untyped
): string {.plugin: "../compiler/stencilsyntax".}

template stencilPattern*(body: untyped): string {.untyped.} =
  ## A pattern with named points and indexed families of them, written as for
  ## newStencil.
  describedStencil(PatternLibrary, body)

func along(dims, mu, distance: int): seq[int] =
  result = newSeq[int](dims)
  result[mu] = distance

func corner(dims, mu, a, nu, b: int): seq[int] =
  result = along(dims, mu, a)
  result[nu] = b

func forwardStencil*(dims: int; length: int = 1): StencilPattern =
  ## The neighbour forward[mu] along each axis
  stencilPattern:
    for mu in 0..<dims: forward[mu]: along(dims, mu, length)

func forwardStencil*(dims: int; lengths: openArray[int]): StencilPattern =
  ## The neighbours forward[mu, length]
  stencilPattern:
    for length in lengths:
      for mu in 0..<dims: forward[mu, length]: along(dims, mu, length)

func backwardStencil*(dims: int; length: int = 1): StencilPattern =
  ## The neighbour backward[mu] along each axis
  stencilPattern:
    for mu in 0..<dims: backward[mu]: along(dims, mu, -length)

func backwardStencil*(dims: int; lengths: openArray[int]): StencilPattern =
  ## The neighbours backward[mu, length]
  stencilPattern:
    for length in lengths:
      for mu in 0..<dims: backward[mu, length]: along(dims, mu, -length)

func axialStencil*(dims: int; length: int = 1): StencilPattern =
  ## The neighbours forward[mu] and backward[mu] along each axis
  forwardStencil(dims, length) & backwardStencil(dims, length)

func axialStencil*(dims: int; lengths: openArray[int]): StencilPattern =
  ## The neighbours forward[mu, length] and backward[mu, length]. Lengths of 1
  ## and 3 are those of the Naik operator.
  forwardStencil(dims, lengths) & backwardStencil(dims, lengths)

func stapleStencil*(dims: int): StencilPattern =
  ## What the staples of a link need: forward[mu], backward[mu], and
  ## side[mu, nu], which is forward along mu and backward along nu.
  let sides = stencilPattern:
    for mu in 0..<dims:
      for nu in 0..<dims:
        if mu != nu: side[mu, nu]: corner(dims, mu, 1, nu, -1)
  axialStencil(dims) & sides

func planarStencil*(dims: int): StencilPattern =
  ## The eight neighbours in each plane: forward[mu], backward[mu], and
  ## diagonal[mu, nu, a, b] with mu < nu, which is a steps along mu and b
  ## along nu, where a and b are 1 or -1.
  let diagonals = stencilPattern:
    for mu in 0..<dims:
      for nu in (mu + 1)..<dims:
        for a in [-1, 1]:
          for b in [-1, 1]:
            diagonal[mu, nu, a, b]: corner(dims, mu, a, nu, b)
  axialStencil(dims) & diagonals

func hypercubicStencil*(dims: int; radius: int = 1): StencilPattern =
  ## Every site up to radius steps away along each axis. offset[0, 1, -1] is
  ## the one at that displacement in three dimensions.
  var
    delta = newSeq[int](dims)
    more = true
  result = ""
  for d in 0..<dims: delta[d] = -radius
  while more:
    result.add "offset"
    for d in 0..<dims:
      result.add ","
      result.add $delta[d]
    result.addDisplacement delta
    result.add ";"
    more = false
    for d in 0..<dims:
      if delta[d] < radius:
        inc delta[d]
        more = true
        break
      delta[d] = -radius
