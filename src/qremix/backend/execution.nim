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

import qremix/backend/bounds
import qremix/backend/kernels
import qremix/backend/memory
import qremix/backend/sequestration
import qremix/backend/session
import qremix/backend/target
from qremix/comms/communicator import globalReduce
import qremix/comms/job
import qremix/comms/packets
import qremix/comms/routes
import qremix/field/analysisfunctors
import qremix/field/private/accesskey
import qremix/field/private/lanes
import qremix/field/private/packedcontract
import qremix/layout/geometry
from qremix/layout/coordinates import CoordinateLibrary
import qremix/field/tensors

export sequestration, session
export geometry, tensors

{.pragma: acceleratorInline, inline.} # qremix/backend/accelerator

const UnsetLoopParity = -2

# Without an accelerator, every parallel loop runs on the host.
const cpuBuild = remixBackend == "cpu"

# The application pragma asks the type system to distinguish a numerical
# parameter from an index, a view or a uniform argument. packedType recurses
# through the elements of vectors and matrices and keeps every matrix tag.
const remixCpu* = cpuBuild

type Site* = LaneIndex[RemixLanes]

template remixWordType*[T](t: typedesc[T]): typedesc {.untyped.} = T

template remixWordType*(t: typedesc[Site]): typedesc {.untyped.} =
  PackedIndex[RemixLanes]

template remixWordType*[T; N: static[int]](
  t: typedesc[Vector[T, N]]
): typedesc {.untyped.} = packedType(Vector[T, N], RemixLanes)

template remixWordType*[T; N: static[int]; G](
  t: typedesc[TaggedMatrix[T, N, G]]
): typedesc {.untyped.} = packedType(TaggedMatrix[T, N, G], RemixLanes)

template remixWordType*[P: static[int]](
  t: typedesc[Complex[P]]
): typedesc {.untyped.} = packedType(Complex[P], RemixLanes)

template remixWordType*[P: static[int]](
  t: typedesc[Real[P]]
): typedesc {.untyped.} = packedType(Real[P], RemixLanes)

template remixSiteBranch*[T](value: T): untyped {.untyped.} = value

template remixSiteBranch*[T; L: static[int]](
  value: Word[T, L]
): untyped {.untyped.} =
  {.error: "a helper that branches on site values takes one site. " &
    "Call it inside for y in n.unpack(): (docs/qremix.md)".}

type
  Location* = enum
    ## Where an execution context runs
    Host, Accelerator
  FieldLayout* = enum
    ## How a field stores its sites. AoSoA interleaves the sites of a packed
    ## word at each numeric component; Lexicographic stores whole sites one
    ## after another.
    AoSoA, Lexicographic

type
  LeaseState = object
    ## A view's hold on a buffer, which ends with its context
    buffer: nil Buffer
    scope: nil Scope
    data: Address
    coverage: Scratch ## Bytes that have been written, if they are checked
    mode: Mode
    onDevice: bool
  Lease = ref LeaseState

  ScopeState = object
    identity, parity: int
    onDevice: bool
    work: Work
    leases: seq[Lease]
  Scope = ref ScopeState

type
  Context* = object
    ## What `within` opens. It holds the buffers of its views until it ends.
    scope: nil Scope
  ParallelRegion = object
  AcceleratorRegion = object

# The modes of views: reading, writing, and writing without the old contents
type
  Read* = object
  Write* = object
  WriteDiscard* = object

type
  StorageOwner = object
    buffer: Buffer
  Field*[T] {.plugin: "../compiler/copydecls".} = object
    ## Owns storage for scalar sites of type T in the selected layout.
    owner: StorageOwner
    grid: Lattice[RemixLanes]
    order: FieldLayout
    tag: int

type
  FieldView*[T, M] = object
    ## The context retains the storage and revokes this lease on exit.
    lease: Lease
    identity, count, tag: int
    order: FieldLayout
  KernelView[T, M] {.view.} = object
    data, shadow: pointer
    order: FieldLayout

# Marks the field operators that whole-field expressions fuse into one loop.
type ExpressionLibrary* = object

# A context holds the buffers that its views have opened, and closes them in
# the end. It need not wait for its kernels. Those of a device run one after
# the other, and the device finishes them before the host or other ranks get
# anything from it.

proc launchRange(
  ctx: Context;
  name: cstring;
  env: pointer;
  n: int;
  body: RangeBody
)

template launch(ctx, name, env, n, body: untyped) {.untyped.} =
  launchRange(ctx, name, env, n, rangeOf(typeof(env[]), body))

proc newContext(target: Location): Context =
  Context(
    scope: Scope(
      identity: newIdentity(),
      parity: UnsetLoopParity,
      onDevice: onGpu and target == Accelerator,
      work: Work(),
      leases: @[]
    )
  )

proc active(ctx: Context): Scope =
  let scope = ctx.scope
  if scope == nil: fail("execution context used after it closed")
  scope

proc checkCoverage(lease: Lease; bytes: int) =
  # The flags of a device lease are copied to the host to be read.
  var written = newScratch(if lease.onDevice: bytes else: 0, false)
  let flags = cast[ptr UncheckedArray[bool]](
    if lease.onDevice: written.data else: lease.coverage.data
  )
  if lease.onDevice: copyBytes(written.data, lease.coverage.data, bytes)
  for i in 0..<bytes:
    if not flags[i]: fail("WriteDiscard closed with uninitialized components")

proc close(scope: Scope) =
  var checked = false
  for i in 0..<scope.leases.len:
    if scope.leases[i].coverage.data != nil: checked = true
  if checked or copies(scope.work): waitWithProgress(scope.work)
  elif progressing(): progressTransfers()

  for i in 0..<scope.leases.len:
    let
      lease = scope.leases[i]
      buffer = lease.buffer
    if buffer == nil: continue
    if lease.coverage.data != nil: checkCoverage(lease, bytes(buffer))
    close(buffer, lease.onDevice, lease.mode)
    lease.buffer = nil
    lease.scope = nil
    lease.coverage = Scratch()
  scope.leases.shrink 0

proc `=destroy`(c: Context) =
  let scope = c.scope
  if scope != nil: close(scope)
  `=destroy`(c.scope)

proc `=wasMoved`(c: var Context) {.nodestroy, inline.} =
  # An assignment would release what was there, which can be nothing yet.
  `=wasMoved`(c.scope)

proc `=copy`(a: var Context; b: Context) {.error.}
proc `=dup`(a: Context): Context {.error.}

proc `=copy`(a: var StorageOwner; b: StorageOwner) {.error.}
proc `=dup`(a: StorageOwner): StorageOwner {.error.}

proc markCoverage(lease: Lease; written: bool) =
  if lease.coverage.data == nil: return
  let
    scope = lease.scope
    buffer = lease.buffer
  if scope == nil or buffer == nil: return
  if lease.onDevice:
    startFill(lease.coverage.data, ord(written), bytes(buffer))
    started(scope.work)
  else: fillBytes(lease.coverage.data, ord(written), bytes(buffer))

proc lend(ctx: Context; buffer: Buffer; mode: Mode): Lease =
  let scope = active(ctx)
  result = Lease(
    buffer: buffer, scope: scope, mode: mode, onDevice: scope.onDevice,
    data: open(buffer, scope.onDevice, mode, scope.work), coverage: Scratch()
  )
  when defined(remixCheckDiscard):
    if mode == Overwriting:
      let size = bytes(buffer)
      result.coverage = newScratch(size, scope.onDevice)
      markCoverage(result, false)
  scope.leases.add result

proc reading(ctx: Context; buffer: Buffer): pointer =
  ## A buffer's contents where the context runs, until it closes
  let scope = active(ctx)
  for i in 0..<scope.leases.len:
    let lease = scope.leases[i]
    if lease.buffer == buffer and lease.mode == Reading:
      return cast[pointer](lease.data)
  cast[pointer](lend(ctx, buffer, Reading).data)

proc live(lease: Lease) {.inline.} =
  if lease.scope == nil: fail("field view used outside its execution context")

proc hostData(lease: Lease): pointer {.inline.} =
  live(lease)
  if lease.onDevice: fail("host dereference of accelerator view")
  cast[pointer](lease.data)

proc streamData(lease: Lease): pointer =
  ## The data. On a device it is for work that follows the main stream.
  live(lease)
  cast[pointer](lease.data)

proc coverageMap(lease: Lease): pointer {.inline.} =
  live(lease)
  cast[pointer](lease.coverage.data)

proc beginCapture(ctx: Context) = active(ctx).parity = UnsetLoopParity

proc requireSame(lease: Lease; ctx: Context) =
  live(lease)
  if lease.scope != ctx.scope:
    fail("captured view belongs to a different execution context")

proc leased(lease: Lease; ctx: Context): Buffer =
  requireSame(lease, ctx)
  let buffer = lease.buffer
  if buffer == nil: fail("field view used outside its execution context")
  buffer

proc captureData(lease: Lease; ctx: Context; parity: int): pointer =
  requireSame(lease, ctx)
  let scope = active(ctx)
  if scope.parity != UnsetLoopParity and scope.parity != parity:
    fail("captured fields have different parity")
  scope.parity = parity
  cast[pointer](lease.data)

proc launchRange(
  ctx: Context;
  name: cstring;
  env: pointer;
  n: int;
  body: RangeBody
) =
  if n == 0: return
  let scope = active(ctx)
  if scope.onDevice:
    launchKernel(mainStream(), name, env, n)
    started(scope.work)
    if progressing(): progressTransfers()
  else: computeWithProgress(n, env, body)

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
  ## Sites in a word of the field's storage
  if f.order == Lexicographic: 1 else: RemixLanes

func sameStorage*[T, U](a: Field[T]; b: Field[U]): bool =
  ## Whether the fields share their storage
  a.owner.buffer == b.owner.buffer

proc storageReady*[T](f: Field[T]): bool =
  ## Whether the field has contents
  ready(f.owner.buffer)

func leafBytes[T](value: T): int {.acceleratorInline.} = sizeof(T)

func leafBytes[P: static[int]](
  value: Complex[P]
): int {.untyped, acceleratorInline.} =
  sizeof(value.re)

func leafBytes[T; N: static[int]](
  value: Vector[T, N]
): int {.untyped, acceleratorInline.} =
  leafBytes(value.data[0])

func leafBytes[T; N: static[int]; G](
  value: TaggedMatrix[T, N, G]
): int {.untyped, acceleratorInline.} =
  leafBytes(value.data[0][0])

func componentBytes*[T](f: Field[T]): int {.untyped.} =
  ## The bytes of one real number of a site
  leafBytes(default(T))

proc fieldWithLayout*[T](
  l: Lattice[RemixLanes];
  site: typedesc[T];
  layout: FieldLayout
): Field[T] {.untyped.} =
  ## A field of sites of type T on the lattice, stored in the layout. It has
  ## no contents until a view writes them, and its parity is unset.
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
    owner: StorageOwner(buffer: newBuffer(l.localSites*sizeof(T))),
    grid: l,
    tag: UnsetParity,
    order: layout
  )

proc newField*[T](
  l: Lattice[RemixLanes];
  site: typedesc[T];
  layout: static[FieldLayout] = AoSoA
): Field[T] {.untyped.} =
  ## A field of sites of type T on the lattice, packed unless the layout says
  ## otherwise. It has no contents until a view writes them, and its parity
  ## is unset.
  fieldWithLayout(l, T, layout)

proc setParity*[T](f: var Field[T]; parity: int) =
  ## Make a field of a checkerboard lattice hold its Even or Odd sites. A
  ## field of a full lattice takes only UnsetParity. A new parity gives up the
  ## contents.
  if f.grid.geometry.checker < 0:
    require(parity == UnsetParity, "full fields have no checkerboard parity")
  else:
    require(
      parity == Even or parity == Odd,
      "select Even or Odd checkerboard parity"
    )

  if f.tag != parity:
    clear(f.owner.buffer)
    f.tag = parity

proc newLike*[T](f: Field[T]; parity: int): Field[T] {.untyped.} =
  ## A field like f, on its lattice and in its layout, with the parity. It
  ## has no contents.
  result = f.grid.fieldWithLayout(T, f.order)
  if parity != UnsetParity: result.setParity(parity)

proc newLike*[T](f: Field[T]): Field[T] {.untyped.} =
  ## The same with the parity of f
  newLike(f, f.tag)

template remixTypedInit(
  library: typedesc;
  rhs: typed
): untyped {.plugin: "../compiler/pointwise".}

template remixTypedAssign(
  library: typedesc;
  dst: typed;
  rhs: typed
) {.plugin: "../compiler/pointwise".}

# The statement pass over a context's body. It sends the assignments and
# initializers that may be whole-field arithmetic to the typed pass,
# remixTypedInit and remixTypedAssign.
template remixStatements*(
  library: typedesc;
  body: untyped
) {.plugin: "../compiler/remixstatements".}

template outlineRegion(
  library, geometry, coordinates: typedesc; body: typed
) {.plugin: "../compiler/outline".}

template within*(target: untyped; body: untyped) {.untyped.} =
  ## Open a lexical execution context and finish its submitted work on exit.
  outlineRegion(Context, PackedLane, CoordinateLibrary):
    block:
      const executionLocation {.inject.} = target
      var executionContext {.inject.} = newContext(target)

      when target == Accelerator:
        let acceleratorRegion = AcceleratorRegion()
        remixStatements(Context, body)
      else: remixStatements(Context, body)

template lowerParallel(
  context: typedesc,
  domainKind: typedesc;
  body: untyped
) {.plugin: "../compiler/parallel".}

template parallel*(body: untyped) {.untyped.} =
  ## A loop over sites on all threads of the rank, or as a kernel of its
  ## device, in a lexical execution context:
  ##
  ##   parallel for n in l.sites(Packed):
  ##     y[n] = u[n]*x[n]
  ##
  ## Sites run in no particular order.
  block:
    let parallelRegion = ParallelRegion()
    lowerParallel(Context, SiteKind, body)

template lowerReduction(
  context: typedesc,
  domainKind: typedesc;
  how: untyped,
  body: untyped
): untyped {.plugin: "../compiler/parallel".}

template reduction(how, body: untyped): untyped {.untyped.} =
  # Nimony also looks at the body of a context before it has made that.
  when declared(executionLocation):
    block:
      let parallelRegion = ParallelRegion()
      lowerReduction(Context, SiteKind, how, body)
  else: {.error: "site loop requires a lexical execution context".}

template reduce*(target, body: untyped) {.untyped.} =
  ## A parallel loop that returns the sum of what its sites return, over all
  ## ranks:
  ##
  ##   var energy: float64
  ##   energy.reduce for n in l.sites(Packed):
  ##     return 0.5*norm2(p[n])
  ##
  ## Sites can return several numbers, (a, b), and can write to views too. All
  ## ranks have to reach the loop. Its order of sums does not depend on
  ## threads, but it does on ranks.
  target = reduction(sum, body)

template remixBlockSum*(coarse, body: untyped): untyped {.untyped.} =
  ## A sum with a newly allocated destination on coarse.
  reduction(coarse, body)

template lowerReductionInto(
  context: typedesc,
  domainKind: typedesc;
  target, how: untyped,
  body: untyped
) {.plugin: "../compiler/parallel".}

template remixReduceInto*(target, how, body: untyped) {.untyped.} =
  ## `target.reduce(coarse) for ...`: the sums of the blocks of coarse
  ## written to target, a field on coarse
  when declared(executionLocation):
    block:
      let parallelRegion = ParallelRegion()
      lowerReductionInto(Context, SiteKind, target, how, body)
  else: {.error: "site loop requires a lexical execution context".}

func packedView[V](v: V): bool {.untyped.} = v.order == AoSoA

# A dense loop over packed views alone visits each outer site's lanes together.
# In lexicographic order it would reload every packed word once per lane.
proc visitPacked[K; L: static[int]](d: var Domain[K, L]; packed: bool) =
  d.packed = packed

template domainSize(d: untyped): untyped {.untyped.} = loopCount(d)

template domainSite(d, i: untyped): untyped {.untyped.} = siteAt(d, i)

template capturedDomain(d: untyped): untyped {.untyped.} =
  ## The domain as a kernel captures it, with only what finding its sites
  ## needs
  kernelDomain(d)

template capturedCoordinates(l: untyped): untyped {.untyped.} =
  ## A lattice as a kernel captures it when the kernel asks it for
  ## coordinates and nothing else
  siteCoordinates(l)

func storageSite[L: static[int]](
  d: KernelDomain[PackedLane, L];
  i: int
): LaneIndex[L] {.acceleratorInline.} =
  ## The word and lane of the site at index i, without its slot
  LaneIndex[L](
    outer: wordOf(i, L), lane: laneOf(i, L), identity: d.shape.identity
  )

func storageSite[L: static[int]](
  d: KernelDomain[PackedWord, L];
  i: int
): PackedIndex[L] =
  siteAt(d, i)

func storageSite[L: static[int]](
  d: KernelDomain[ScalarSite, L];
  i: int
): LaneIndex[L] {.acceleratorInline.} =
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
  ## The sites of this rank one after another, outside a parallel loop. Only
  ## Dense: a loop over sites(Packed) has to be parallel.
  require(kind == Dense, "sites(Packed) requires a parallel site loop")
  for i in 0..<l.localSites: yield siteAt(domain(l, ScalarSite), i)

proc open[T, M](
  ctx: Context;
  f: Field[T];
  mode: typedesc[M];
  how: Mode
): FieldView[T, M] {.untyped.} =
  require(
    f.grid.geometry.checker < 0 or f.tag != UnsetParity,
    "select a checkerboard parity before opening a view"
  )

  recordFieldView(bytes(f.owner.buffer), how != Overwriting, how != Reading)
  FieldView[T, M](
    lease: lend(ctx, f.owner.buffer, how),
    order: f.order,
    identity: f.grid.geometry.identity,
    tag: f.tag,
    count: f.grid.localSites
  )

proc acquireRead[T](ctx: Context; f: Field[T]): FieldView[T, Read] {.untyped.} =
  open(ctx, f, Read, Reading)

proc acquireWrite[T; M: Write|WriteDiscard](
  ctx: Context;
  f: var Field[T];
  mode: typedesc[M]
): FieldView[T, M] {.untyped.} =
  open(ctx, f, mode, when M is Write: Writing else: Overwriting)

proc fusionWrite*[T](
  ctx: Context;
  f: var Field[T];
  preserve: bool
): FieldView[T, Write] {.untyped.} =
  ## A Write view for whole-field arithmetic. It gives up the field's contents
  ## unless preserve is true.
  open(ctx, f, Write, if preserve: Writing else: Overwriting)

proc fusionAliasRead*[T](
  v: FieldView[T, Write]
): FieldView[T, Read] {.untyped.} =
  ## A Read view through the same lease, for an operand that is also the
  ## result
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
  ## The view's data where its context runs, for the library's own operations,
  ## which hold the key.
  # What a library operation writes, it writes whole.
  when defined(remixCheckDiscard):
    when M is WriteDiscard or M is Write: markCoverage(v.lease, true)
  streamData(v.lease)

proc isDeviceView*[T, M](v: FieldView[T, M]): bool =
  ## Whether the view's data is on the device
  live(v.lease)
  v.lease.onDevice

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
    when defined(remixCheckDiscard): coverageMap(v.lease)
    else: cast[pointer](0)

  KernelView[T, M](
    data: captureData(v.lease, ctx, v.tag),
    order: v.order,
    shadow: shadow
  )

func viewIn[T, M, K; L: static[int]](
  v: KernelView[T, M];
  d: KernelDomain[K, L]
): KernelView[T, M] {.untyped, acceleratorInline.} =
  ## A view in a kernel. If the loop is over packed fields, the kernel need not
  ## look for the layout. For two layouts, a GPU would keep two addresses of
  ## every component in registers.
  when K is PackedLane:
    KernelView[T, M](data: v.data, order: AoSoA, shadow: v.shadow)
  else: v

# These field operations share the private view representation. The compiler
# plugins also resolve their generated calls in this module.
include qremix/field/fieldaccess
include qremix/field/mappedsites
include qremix/comms/stencilaccess
include qremix/comms/stencildecls
include qremix/field/private/operationcost
include qremix/field/loopreductions
include qremix/field/blockreductions

template view*[T](
  f: Field[T]; mode: typedesc[Read]
): FieldView[T, Read] {.untyped.} =
  ## Open a read view until the enclosing execution context ends.
  acquireRead(executionContext, f)

template view*[T; M: Write|WriteDiscard](
  f: var Field[T]; mode: typedesc[M]
): FieldView[T, M] {.untyped.} =
  acquireWrite(executionContext, f, mode)

template view*[S: static[string]](
  s: Stencil[S]; mode: typedesc[Read]
): StencilView[S] {.untyped.} =
  acquireRead(executionContext, s)

template view*(
  s: StencilGeometry; mode: typedesc[Read]
): StencilCore {.untyped.} =
  acquireRead(executionContext, s)

include qremix/field/fieldexpressions
