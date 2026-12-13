#[
file: src/qremix/comms/stencildecls.nim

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

## Stencil declarations and views. This file is included in execution.nim
## so stencil.view(Read) opens in the same execution context as a field view.

import qremix/comms/stencilpatterns
export stencilpatterns

type
  Stencil*[Schema: static[string]] = object
    ## A lattice stencil whose named entries are resolved at compile time.
    ## The type of one that follows a pattern is Stencil[pattern].
    geometry*: StencilGeometry
  NamedStencilView* {.inheritable, pure.} = object
    ## Base for the point and family names exposed by a stencil's read view.
    core*: StencilCore
  StencilFamily[Mapping: static[string]] = object
    # A byte gives this statically dispatched capture the same size in C/C++.
    reserved: uint8

func declaredStencil[Schema: static[string]](
  geometry: StencilGeometry
): Stencil[Schema] =
  Stencil[Schema](geometry: geometry)

template checkedStencilSchema(
  library: typedesc;
  rows: static[string]
): string {.plugin: "../compiler/stencilsyntax".}

template stencilNames(
  library: typedesc;
  rows: static[string]
): untyped {.plugin: "../compiler/stencilsyntax".}

template acquireRead[Schema: static[string]](
  ctx: Context;
  stencil: Stencil[Schema]
): untyped {.untyped.} =
  block:
    var named = stencilNames(StencilCore, Schema)
    named.core = openStencil(ctx, stencil.geometry)
    named

template buildStencil(
  library: typedesc;
  lattice: Lattice[RemixLanes];
  parity: int;
  body: untyped
): untyped {.plugin: "../compiler/stencilsyntax".}

proc patternStencil[Pattern: static[string]](
  l: Lattice[RemixLanes];
  parity: int
): Stencil[Pattern] {.untyped.} =
  const checked = checkedStencilSchema(StencilCore, Pattern)
  result = Stencil[Pattern](geometry: newStencilGeometry(l, parity))
  for delta in displacements(checked):
    discard addStencilEntry(result.geometry, delta)
  finishStencil(result.geometry)

template startStencil(
  l: Lattice[RemixLanes];
  parity: int;
  pattern: string
): untyped {.untyped.} =
  block:
    const known = pattern
    patternStencil[known](l, parity)

template startStencil(
  l: Lattice[RemixLanes];
  unset: int,
  parity: int
): untyped {.untyped.} =
  newStencilGeometry(l, parity)

template newStencil*(
  lattice: Lattice[RemixLanes];
  sourceParity: untyped
): untyped {.untyped.} =
  ## Accept a parity for incremental construction or, on a full lattice, a
  ## pattern or a block of named points and indexed families.
  buildStencil(StencilCore, lattice, UnsetParity, sourceParity)

template newStencil*(
  lattice: Lattice[RemixLanes];
  sourceParity: int;
  body: untyped
): untyped {.untyped.} =
  ## Declare named points and families, or name a pattern, for a checkerboard
  ## source.
  buildStencil(StencilCore, lattice, sourceParity, body)

template stencilFamilyPoint(
  library: typedesc;
  mapping: static[string];
  keys: varargs[untyped]
): untyped {.plugin: "../compiler/stencilsyntax".}

func familyPoint[Mapping: static[string]](
  family: StencilFamily[Mapping];
  ordinal: int
): StencilPoint {.acceleratorInline.} =
  stencilOrdinal(componentIndex(ordinal, high(int)))

# Pack all bracket arguments before substituting the static family mapping.
# Both stages use the imported operator, including under selective imports.
template `[]`*[Mapping: static[string]](
  kind: typedesc[StencilFamily[Mapping]];
  family: StencilFamily[Mapping];
  keys: untyped
): untyped {.untyped.} =
  familyPoint(family, stencilFamilyPoint(StencilCore, Mapping, keys))

template `[]`*[Mapping: static[string]](
  family: StencilFamily[Mapping];
  keys: varargs[int]
): StencilPoint {.plugin: "../compiler/stencilsyntax".}

func `[]`*(
  view: NamedStencilView;
  k: int
): StencilPoint {.acceleratorInline.} = view.core[k]

proc add*[Schema: static[string]](
  stencil: Stencil[Schema];
  delta: openArray[int]
): int {.discardable.} =
  ## Append a displacement accessible by its flat index in the stencil view.
  addStencilEntry(stencil.geometry, delta)

func points*[Schema: static[string]](stencil: Stencil[Schema]): int =
  stencil.geometry.points
