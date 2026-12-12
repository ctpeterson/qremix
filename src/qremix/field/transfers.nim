#[
file: src/qremix/field/transfers.nim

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

## Coordinate-preserving transfers between full and checkerboard fields. The
## layout tells which sites match, and the copies of the halo exchange move
## them in the selected execution context.
##
## Copies are written out: `y := x` copies the values of x into y, and
## `fork y := x` and `stash y := x` declare y, a new field with the values of
## x, as a var or a let. Assigning a field with `=` never copies it.
##
## pickCheckerboard and setCheckerboard come from Grid
## (https://github.com/paboyle/Grid). See ATTRIBUTION.md.

import qremix/backend/execution
import qremix/comms/packets
import qremix/field/private/nativeaccess
import expressions

# Solvers go back and forth between both parities and the full lattice.
const KeptRoutes = 4

type
  KnownRoute = object
    source, target, parity: int
    route: SiteRoute

  RouteCache = ref object
    known: seq[KnownRoute] ## The oldest first

let recent = RouteCache(known: @[])

proc maskRoute(a, b: Lattice[RemixLanes]; parity: int): SiteRoute =
  ## Copy the sites of one parity between a lattice and its checkerboard.
  for known in uncheckedBorrow(recent.known):
    if known.source == a.geometry.identity and
        known.target == b.geometry.identity and known.parity == parity:
      return known.route

  let
    picking = a.geometry.checker < 0
    half = if picking: b else: a
  var
    source = newSlots(a)
    target = newSlots(b)

  for i in 0..<half.localSites:
    let x = half.globalCoords(i, parity)
    add(source, if picking: a.localSlot(x) else: i)
    add(target, if picking: i else: b.localSlot(x))

  result = newLocalRoute(source, target)
  if recent.known.len == KeptRoutes: recent.known.delete 0
  recent.known.add KnownRoute(
    source: a.geometry.identity, target: b.geometry.identity, parity: parity,
    route: result
  )

proc transfer[T](
  dst: var Field[T];
  src: Field[T];
  target: Location
) {.untyped.} =
  let
    inserting = src.lattice.geometry.checker >= 0
    parity = if inserting: src.parity else: dst.parity
    route = maskRoute(src.lattice, dst.lattice, parity)
  atLocation(target):
    let input = src.view(Read)
    var output = fusionWrite(executionContext, dst, inserting)
    apply(
      route, sitesOf(src, input), sitesOf(dst, output), shapeOf(src),
      isDeviceView(input)
    )

proc pickAt[T](
  p: int;
  half: var Field[T];
  full: Field[T];
  target: Location
) {.untyped.} =
  require(p == Even or p == Odd, "pickCheckerboard requires a field parity")
  require(
    full.lattice.geometry.checker < 0 and
      half.lattice.geometry.checker >= 0 and
      half.lattice.geometry.parentIdentity == full.lattice.geometry.identity,
    "checkerboard must belong to the full lattice"
  )

  half.setParity(p)
  transfer(half, full, target)

template pickCheckerboard*[T](
  p: int;
  half: var Field[T];
  full: Field[T]
) {.untyped.} =
  ## Copy sites of parity p into a checkerboard field of the same lattice.
  pickAt(p, half, full, operationLocation())

proc setAt[T](
  full: var Field[T];
  half: Field[T];
  target: Location
) {.untyped.} =
  require(
    full.lattice.geometry.checker < 0 and
      half.lattice.geometry.checker >= 0 and
      full.lattice.geometry.identity == half.lattice.geometry.parentIdentity,
    "checkerboard must belong to the full lattice"
  )
  require(
    half.parity != UnsetParity,
    "setCheckerboard requires a selected source parity"
  )

  transfer(full, half, target)

template setCheckerboard*[T](full: var Field[T]; half: Field[T]) {.untyped.} =
  ## Update the sites selected by the source parity in a full field.
  setAt(full, half, operationLocation())

template copyField*[T](dst: var Field[T]; src: Field[T]) {.untyped.} =
  ## Copy src into dst. A dst without a lattice or parity takes those of src.
  assignFieldAt(dst, src, operationLocation())

template remixCopyField*(dst, src: untyped) {.untyped.} =
  ## What `:=` does with a field
  when compiles(copyField(dst, src)): copyField(dst, src)
  else:
    {.error: "`:=` copies a field of the same type; " &
             "assign an expression with `=`".}

template remixCopyInto*(dst, src: untyped) {.plugin: "../compiler/copies".}

template `:=`*(dst, src: untyped) {.untyped.} =
  ## Copy the values of src, a field of the same type, into dst, which keeps
  ## its storage. A dst without storage gets its own, like that of src. With
  ## `dst := reduce(coarse) for ...`, dst gets the sums of the blocks.
  ##
  ## dst is untyped: `fork name := value` and `stash` have it before name is
  ## declared, and Nimony checks their arguments.
  remixCopyInto(dst, src)

proc remixFieldCopy*[T](src: Field[T]): Field[T] {.untyped.} =
  ## A new field like src, with its values: what `fork` and `stash` declare
  result = src.newLike()
  result.copyField(src)

template fork*(declaration: untyped) {.plugin: "../compiler/copies".}
  ## `fork y := x` declares the var y, a new field with the values of x

template stash*(declaration: untyped) {.plugin: "../compiler/copies".}
  ## `stash y := x` declares the let y, a new field with the values of x

proc convertAt[T](
  src: Field[T];
  layout: FieldLayout;
  target: Location
): Field[T] {.untyped.} =
  result = src.lattice.fieldWithLayout(T, layout)
  assignFieldAt(result, src, target)

template convertLayout*[T](
  src: Field[T];
  layout: FieldLayout
): untyped {.untyped.} =
  ## Copy the source into a new field with the requested storage order.
  convertAt(src, layout, operationLocation())

proc fillAt[T](f: var Field[T]; x: T; target: Location) {.untyped.} =
  let grid = f.lattice

  atLocation(target):
    var v = f.view(WriteDiscard)

    parallel for n in grid.sites(Dense): v[n] = x

template fill*[T](f: var Field[T]; value: T) {.untyped.} =
  ## Set every site of f to value.
  fillAt(f, value, operationLocation())

proc convertAt[T, U](
  dst: var Field[T];
  src: Field[U];
  target: Location
) {.untyped.} =
  let grid = dst.lattice
  require(grid.geometry.identity == src.lattice.geometry.identity,
          "precision conversion requires the same lattice")
  require(dst.parity == src.parity,
          "precision conversion requires equal parity")
  if sameStorage(dst, src): return

  atLocation(target):
    let v = src.view(Read)
    var w = dst.view(WriteDiscard)

    parallel for n in grid.sites(Dense): w[n] = convertPrecision(T, v[n])

template convertField*[T, U](dst: var Field[T]; src: Field[U]) {.untyped.} =
  ## Round each component into the precision of the destination field.
  convertAt(dst, src, operationLocation())
