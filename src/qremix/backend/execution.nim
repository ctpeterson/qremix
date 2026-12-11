#[
file: src/qremix/backend/execution.nim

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

## Lexical execution contexts, owned fields and checked views. A field's type
## parameter is its scalar mathematical site on every storage representation.
##
## Fields are reached through views, opened on the host or the accelerator to
## read, write or overwrite, as in Grid (https://github.com/paboyle/Grid). See
## ATTRIBUTION.md.

import qremix/backend/sequestration
import qremix/backend/session
export sequestration, session

import qremix/backend/target
import qremix/field/private/accesskey
import qremix/field/private/packedcontract
import qremix/layout/geometry
import qremix/field/tensors

export geometry, tensors

type
  Location* = enum Host, Accelerator
  FieldLayout* = enum AoSoA, Lexicographic

  Context* {.plugin: "../compiler/outline".} = object
    handle: pointer
  ParallelRegion = object
  AcceleratorRegion = object

  Read* = object
  Write* = object
  WriteDiscard* = object

  StorageOwner = object
    handle: pointer
  Field*[T] = object
    ## Owns storage for scalar sites of type T in the selected layout.
    owner: StorageOwner
    grid: Lattice[RemixLanes]
    order: FieldLayout
    tag: int

  LeaseHandle = object
    handle: pointer
  Lease = ref LeaseHandle
  FieldView*[T, M] = object
    ## The context retains the storage and revokes this lease on exit.
    lease: Lease
    identity, count, tag: int
    order: FieldLayout
  KernelView[T, M] {.view.} = object
    data, shadow: pointer
    order: FieldLayout

  HostRange = proc(env: pointer; first, past: int) {.cdecl.}

proc launchRange(
  scope: pointer;
  name: cstring;
  env: pointer;
  bytes: int,
  n: int;
  kernel: HostRange
) {.importc: "remix_launch".}

template launch(scope, name, env, bytes, n, body: untyped) {.untyped.} =
  block:
    type Environment = typeof(env)

    proc runRange(
      remixCapturedEnv: Environment;
      remixChunkFirst: int,
      remixChunkPast: int
    ) {.cdecl.} =
      var remixChunkIndex = remixChunkFirst

      while remixChunkIndex < remixChunkPast:
        body(remixCapturedEnv, remixChunkIndex)
        inc remixChunkIndex

    launchRange(scope, name, env, bytes, n, cast[HostRange](runRange))

proc contextOpen(location: int): pointer {.importc: "remix_context_open".}
proc contextClose(scope: pointer) {.importc: "remix_context_close".}

proc bufferNew(bytes: int): pointer {.importc: "remix_buffer_new".}
proc bufferFree(b: pointer) {.importc: "remix_buffer_free".}
proc bufferReady(b: pointer): bool {.importc: "remix_buffer_ready".}
proc bufferClear(b: pointer) {.importc: "remix_buffer_clear".}

proc viewOpen(
  f: pointer,
  scope: pointer;
  mode: int
): pointer {.importc: "remix_view_open".}
proc viewRelease(v: pointer) {.importc: "remix_view_release".}
proc viewData(
  v: pointer;
  hostOnly: bool
): pointer {.importc: "remix_view_data".}
proc viewShadow(handle: pointer): pointer {.importc: "remix_view_shadow".}

proc nativeWrite(handle: pointer) {.importc: "remix_native_write".}
proc shadowAccess(
  map: pointer;
  offset: int,
  bytes: int,
  leaf: int,
  lanes: int,
  lane: int;
  writing: bool
) {.importc: "remix_shadow_access", header: "${path}/remix_device_bounds.hpp".}

proc viewDevice(v: pointer): bool {.importc: "remix_view_device".}

proc captureData(
  v: pointer,
  scope: pointer;
  parity: int
): pointer {.importc: "remix_capture_data".}
proc beginCapture(scope: pointer) {.importc: "remix_begin_capture".}

proc `=destroy`(h: LeaseHandle) = viewRelease(h.handle)
proc `=wasMoved`(h: var LeaseHandle) = h.handle = nil

proc `=destroy`(c: Context) = contextClose(c.handle)
proc `=wasMoved`(c: var Context) = c.handle = nil
proc `=copy`(a: var Context; b: Context) {.error.}
proc `=dup`(a: Context): Context {.error.}

proc `=destroy`(o: StorageOwner) = bufferFree(o.handle)
proc `=wasMoved`(o: var StorageOwner) = o.handle = nil
proc `=copy`(a: var StorageOwner; b: StorageOwner) {.error.}
proc `=dup`(a: StorageOwner): StorageOwner {.error.}

proc capture[T](x: T): T {.untyped.} =
  {.error: "kernel capture contains a pointer or managed value".}

proc capture[T: SomeNumber|bool|enum](x: T): T = x

proc capture[N: static[int]; T](x: array[N, T]): array[N, T] {.untyped.} =
  for item in x: discard capture(item)
  x

proc capture[T: object|tuple](x: T): T {.untyped.} =
  for item in fields(x): discard capture(item)
  x

func lattice*[T](f: Field[T]): Lattice[RemixLanes] = f.grid
func parity*[T](f: Field[T]): int = f.tag
func fieldLayout*[T](f: Field[T]): FieldLayout = f.order

func storageLanes*[T](f: Field[T]): int =
  if f.order == Lexicographic: 1 else: RemixLanes

func sameStorage*[T, U](a: Field[T]; b: Field[U]): bool =
  a.owner.handle == b.owner.handle

proc storageReady*[T](f: Field[T]): bool = bufferReady(f.owner.handle)

func leafBytes[T](value: T): int = sizeof(T)

func leafBytes[P: static[int]](value: Complex[P]): int {.untyped.} =
  sizeof(value.re)

func leafBytes[T; N: static[int]](value: Vector[T, N]): int {.untyped.} =
  leafBytes(value.data[0])

func leafBytes[T; N: static[int]](value: Matrix[T, N]): int {.untyped.} =
  leafBytes(value.data[0][0])

func componentBytes*[T](f: Field[T]): int {.untyped.} = leafBytes(default(T))

proc fieldWithLayout*[T](
  l: Lattice[RemixLanes];
  site: typedesc[T];
  layout: FieldLayout
): Field[T] {.untyped.} =
  discard capture(default(T))
  require(
    l.localSites > 0 and sizeof(T) > 0 and
      l.localSites <= high(int) div sizeof(T),
    "invalid field allocation size"
  )
  require(
    sizeof(packedType(T, RemixLanes)) == sizeof(T)*RemixLanes,
    "incompatible packed site representation"
  )

  Field[T](
    owner: StorageOwner(handle: bufferNew(l.localSites*sizeof(T))),
    grid: l,
    tag: UnsetParity,
    order: layout
  )

proc newField*[T](
  l: Lattice[RemixLanes];
  site: typedesc[T];
  layout: static[FieldLayout] = AoSoA
): Field[T] {.untyped.} =
  fieldWithLayout(l, T, layout)

proc setParity*[T](f: var Field[T]; parity: int) =
  if f.grid.geometry.checker < 0:
    require(parity == UnsetParity, "full fields have no checkerboard parity")
  else:
    require(
      parity == Even or parity == Odd,
      "select Even or Odd checkerboard parity"
    )

  if f.tag != parity:
    bufferClear(f.owner.handle)
    f.tag = parity

proc newLike*[T](f: Field[T]; parity: int): Field[T] {.untyped.} =
  result = f.grid.fieldWithLayout(T, f.order)
  if parity != UnsetParity: result.setParity(parity)

proc newLike*[T](f: Field[T]): Field[T] {.untyped.} = newLike(f, f.tag)

proc newContext(target: Location): Context =
  Context(handle: contextOpen(int(target)))

type ExpressionLibrary* = object

template remixTypedInit(
  library: typedesc;
  rhs: typed
): untyped {.plugin: "../compiler/pointwise".}

template remixTypedAssign(
  library: typedesc;
  dst: typed;
  rhs: typed
) {.plugin: "../compiler/pointwise".}

template remixStatements*(
  library: typedesc;
  body: untyped
) {.plugin: "../compiler/remixstatements".}

template within*(target: untyped; body: untyped) {.untyped.} =
  ## Open a lexical execution context and finish its submitted work on exit.
  block:
    const executionLocation {.inject.} = target
    var executionContext {.inject.} = newContext(target)

    when target == Accelerator:
      let acceleratorRegion = AcceleratorRegion()
      remixStatements(Context, body)
    else:
      remixStatements(Context, body)

template lowerParallel(
  context: typedesc,
  domainKind: typedesc;
  body: untyped
) {.plugin: "../compiler/parallel".}

template parallel*(body: untyped) {.untyped.} =
  block:
    let parallelRegion = ParallelRegion()
    lowerParallel(Context, SiteKind, body)

func contextAddress(context: Context): pointer = context.handle

# Without an accelerator, every parallel loop runs on the host.
const cpuBuild = remixBackend == "cpu"

func packedView[T, M](v: FieldView[T, M]): bool {.untyped.} = v.order == AoSoA

# A dense loop over packed views alone visits each outer site's lanes together.
# In lexicographic order it would reload every packed word once per lane.
proc visitPacked[K; L: static[int]](d: var Domain[K, L]; packed: bool) =
  d.packed = packed

template domainSize(d: untyped): untyped {.untyped.} = loopCount(d)

template domainSite(d, i: untyped): untyped {.untyped.} = siteAt(d, i)

func storageSite[L: static[int]](
  d: Domain[PackedLane, L];
  i: int
): LaneIndex[L] =
  LaneIndex[L](
    outer: i div L, lane: i mod L, identity: d.lattice.geometry.identity
  )

func storageSite[L: static[int]](
  d: Domain[PackedWord, L];
  i: int
): PackedIndex[L] =
  siteAt(d, i)

func storageSite[L: static[int]](
  d: Domain[ScalarSite, L];
  i: int
): LaneIndex[L] =
  siteAt(d, i)

template domainStorageSite(d, i: untyped): untyped {.untyped.} =
  storageSite(d, i)

iterator siteIndices[L: static[int]](d: Domain[PackedWord, L]): PackedIndex[L] =
  for i in 0..<loopCount(d): yield siteAt(d, i)

iterator siteIndices[K: PackedLane|ScalarSite; L: static[int]](
  d: Domain[K, L]
): LaneIndex[L] {.untyped.} =
  for i in 0..<loopCount(d): yield siteAt(d, i)

iterator sites*[L: static[int]](
  l: Lattice[L];
  kind: SiteKind
): LaneIndex[L] {.sideEffect.} =
  require(kind == Dense, "sites(Packed) requires a parallel site loop")
  for i in 0..<l.localSites: yield siteAt(domain(l, ScalarSite), i)

proc open[T, M](
  ctx: Context;
  f: Field[T];
  mode: typedesc[M];
  code: int
): FieldView[T, M] {.untyped.} =
  require(
    f.grid.geometry.checker < 0 or f.tag != UnsetParity,
    "select a checkerboard parity before opening a view"
  )

  FieldView[T, M](
    lease: Lease(handle: viewOpen(f.owner.handle, ctx.handle, code)),
    order: f.order,
    identity: f.grid.geometry.identity,
    tag: f.tag,
    count: f.grid.localSites
  )

proc acquireRead[T](ctx: Context; f: Field[T]): FieldView[T, Read] {.untyped.} =
  open(ctx, f, Read, 0)

proc acquireWrite[T; M: Write|WriteDiscard](
  ctx: Context;
  f: var Field[T];
  mode: typedesc[M]
): FieldView[T, M] {.untyped.} =
  const code = when M is Write: 1 else: 2
  open(ctx, f, mode, code)

proc fusionWrite*[T](
  ctx: Context;
  f: var Field[T];
  preserve: bool
): FieldView[T, Write] {.untyped.} =
  open(ctx, f, Write, if preserve: 1 else: 2)

proc fusionAliasRead*[T](
  v: FieldView[T, Write]
): FieldView[T, Read] {.untyped.} =
  FieldView[T, Read](
    lease: v.lease,
    order: v.order,
    identity: v.identity,
    tag: v.tag,
    count: v.count
  )

proc nativeViewBuffer*[T, M](
  v: FieldView[T, M];
  key: NativeAccessKey
): pointer {.untyped.} =
  when defined(remixCheckDiscard):
    when M is WriteDiscard or M is Write: nativeWrite(v.lease.handle)
  viewData(v.lease.handle, false)

proc isDeviceView*[T, M](v: FieldView[T, M]): bool = viewDevice(v.lease.handle)

proc captureAt[T, D](x: T; ctx: Context; d: D): T {.untyped.} = capture(x)

proc captureAt[T, M, K; L: static[int]](
  v: FieldView[T, M];
  ctx: Context;
  d: Domain[K, L]
): KernelView[T, M] {.untyped, establishesBorrow.} =
  require(
    v.identity == d.lattice.geometry.identity,
    "field and loop lattice identities differ"
  )
  when K is PackedWord or K is PackedLane:
    require(v.order == AoSoA, "sites(Packed) requires a packed field")
  let shadow: pointer =
    when defined(remixCheckDiscard): viewShadow(v.lease.handle)
    else: cast[pointer](0)

  KernelView[T, M](
    data: captureData(v.lease.handle, ctx.handle, v.tag),
    order: v.order,
    shadow: shadow
  )

# These field operations share the private view representation. The compiler
# plugins also resolve their generated calls in this module.
include qremix/field/fieldaccess
include qremix/comms/stencilaccess
include qremix/comms/stencildecls

template view*(f, mode: untyped): untyped {.untyped.} =
  when mode is Read: acquireRead(executionContext, f)
  else: acquireWrite(executionContext, f, mode)

include qremix/field/fieldexpressions
