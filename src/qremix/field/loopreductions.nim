#[
file: src/qremix/field/loopreductions.nim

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

## What reduce loops do with the numbers that their sites return.
##
## Sites next to each other form a tile, which one thread of the host or a group
## of threads of a device reduces. The order of sums does not depend on how many
## threads there are.
##
## That a reduction begins with some value, and has a way to join two of them,
## comes from Kokkos (https://github.com/kokkos/kokkos), where the idea that a
## loop returns a result also does. See ATTRIBUTION.md.

const
  TileSites = 256
  MostTiles = 256
  Places = 32 ## Sites of a word times the sums that a tile of the host keeps

type
  TileRun = object
    ## What threads of the host need to reduce tiles
    env, results: pointer
    words, tiles: int
  Slots[W] = array[Places, W]

type
  ReduceSum = object
  ReduceMin = object
  ReduceMax = object

type LaneCount[L: static[int]] = object

# What a site returns becomes 64-bit numbers. On the host, a packed site has
# those of every lane, even if it returns the same for all of them.

func wide(x: bool): int {.acceleratorInline.} = ord(x)
func wide[T: SomeSignedInt](x: T): int {.untyped.} = int(x)
func wide[T: SomeUnsignedInt](x: T): uint {.untyped.} = uint(x)
func wide[T: SomeFloat](
  x: T
): float64 {.untyped, acceleratorInline.} = float64(x)
func wide(x: Half): float64 = float64(toSingle(x))
func wide[P: static[int]](
  x: Real[P]
): float64 {.untyped, acceleratorInline.} = toDouble(x)
func wide[P: static[int]](
  x: Complex[P]
): Complex[D] {.untyped, acceleratorInline.} = widen(x)

func wide[T; N: static[int]](
  x: Vector[T, N]
): Vector[wideType(T), N] {.untyped.} =
  widen(x)

func wide[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): Matrix[wideType(T), N] {.untyped, acceleratorInline.} =
  Matrix[wideType(T), N](data: widen(x).data)

func wide[P, L: static[int]](
  x: PackedComplex[P, L]
): PackedComplex[D, L] {.untyped.} =
  widen(x)

func wide[T: SomeFloat|Half|Real; L: static[int]](
  x: Word[T, L]
): Word[float64, L] {.untyped.} =
  when T is float64: result = x
  elif T is Real[D]:
    result = default(Word[float64, L])
    copyMem(addr result, addr x, sizeof(result))
  else:
    result = default(Word[float64, L])
    for lane in 0..<L: result.data[lane] = wide(x.data[lane])

func wide[T: SomeInteger; L: static[int]](
  x: Word[T, L]
): Word[int, L] {.untyped.} =
  result = default(Word[int, L])
  for lane in 0..<L: result.data[lane] = int(x.data[lane])

func wide[L: static[int]](x: Word[bool, L]): Word[int, L] {.untyped.} =
  ## A mask counts the lanes where it is true.
  result = default(Word[int, L])
  for lane in 0..<L: result.data[lane] = ord(x.data[lane])

func inLanes[T: SomeNumber; L: static[int]](
  x: T;
  lanes: typedesc[LaneCount[L]]
): Word[T, L] {.untyped.} =
  result = default(Word[T, L])
  for lane in 0..<L: result.data[lane] = x

func inLanes[P, L: static[int]](
  x: Complex[P];
  lanes: typedesc[LaneCount[L]]
): PackedComplex[P, L] {.untyped.} =
  result = default(PackedComplex[P, L])
  for lane in 0..<L: putLane(result, lane, x)

func inLanes[T; L: static[int]](
  x: T;
  lanes: typedesc[LaneCount[L]]
): T {.untyped.} =
  x

func inLanes[P, L, N: static[int]](
  x: Vector[Complex[P], N];
  lanes: typedesc[LaneCount[L]]
): Vector[PackedComplex[P, L], N] {.untyped.} =
  result = default(Vector[PackedComplex[P, L], N])
  for i in 0..<N: result.data[i] = inLanes(x.data[i], lanes)

func inLanes[P, L, N: static[int]; G](
  x: TaggedMatrix[Complex[P], N, G];
  lanes: typedesc[LaneCount[L]]
): TaggedMatrix[PackedComplex[P, L], N, G] {.untyped.} =
  result = default(TaggedMatrix[PackedComplex[P, L], N, G])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = inLanes(x.data[i][j], lanes)

template contribution(x: untyped; lanes: static[int]): untyped {.untyped.} =
  ## What a site returns, as it is reduced
  when lanes == 1: wide(loaded(x))
  else: inLanes(wide(loaded(x)), LaneCount[lanes])

func oneLane[T](x: T): T {.untyped.} = x
func oneLane[T; L: static[int]](x: Word[T, L]): T {.untyped.} = x.data[0]

func oneLane[P, L: static[int]](
  x: PackedComplex[P, L]
): Complex[P] {.untyped.} =
  laneValue(x, 0)

func oneLane[T; N: static[int]](
  x: Vector[T, N]
): Vector[laneType(T), N] {.untyped.} =
  result = default(Vector[laneType(T), N])
  for i in 0..<N: result.data[i] = oneLane(x.data[i])

func oneLane[T; N: static[int]; G](
  x: TaggedMatrix[T, N, G]
): TaggedMatrix[laneType(T), N, G] {.untyped.} =
  result = default(TaggedMatrix[laneType(T), N, G])
  for i in 0..<N:
    for j in 0..<N: result.data[i][j] = oneLane(x.data[i][j])

template reducedPart(x: untyped): untyped {.untyped.} =
  ## What a loop returns for what its sites do
  oneLane(x)

func unset[T](t: typedesc[T]): T {.untyped.} = default(T)

proc contribute[T, H, S](
  x: T;
  how: typedesc[H];
  lanes: static[int];
  share: T;
  sum: S
) {.untyped.} =
  ## Stands for the return of a site until kernels are outlined.
  discard

# Reductions start with something, and join two results.

proc start[H; T: SomeNumber](how: typedesc[H]; x: var T) {.untyped.} =
  when H is ReduceSum: x = default(T)
  elif T is SomeFloat: x = T(if H is ReduceMin: Inf else: -Inf)
  elif H is ReduceMin: x = high(T)
  else: x = low(T)

proc start[H; T; L: static[int]](
  how: typedesc[H];
  x: var Word[T, L]
) {.untyped.} =
  for lane in 0..<L: start(how, x.data[lane])

proc start[H; T: Complex|PackedComplex|Vector|TaggedMatrix](
  how: typedesc[H];
  x: var T
) {.untyped.} =
  x = default(T)

proc start[H; T: tuple](how: typedesc[H]; x: var T) {.untyped.} =
  for a, b in fields(x, x): start(how, a)

proc started[H, T](how: typedesc[H]; t: typedesc[T]): T {.untyped.} =
  result = default(T)
  start(how, result)

proc join[H; T: SomeNumber](
  how: typedesc[H];
  a: var T;
  b: T
) {.untyped, acceleratorInline.} =
  # Something that is not a number stays.
  when H is ReduceSum: a = a + b
  elif H is ReduceMin:
    if b < a or b != b: a = b
  else:
    if b > a or b != b: a = b

proc join[H; T; L: static[int]](
  how: typedesc[H];
  a: var Word[T, L];
  b: Word[T, L]
) {.untyped, inline.} =
  when H is ReduceSum: a = a + b
  else:
    for lane in 0..<L: join(how, a.data[lane], b.data[lane])

proc join[H; T: Complex|PackedComplex](
  how: typedesc[H];
  a: var T;
  b: T
) {.untyped, acceleratorInline.} =
  when H isnot ReduceSum:
    {.error: "only real numbers have a smallest or largest".}
  a.re = a.re + b.re
  a.im = a.im + b.im

proc join[H; T; N: static[int]](
  how: typedesc[H];
  a: var Vector[T, N];
  b: Vector[T, N]
) {.untyped, acceleratorInline.} =
  for i in 0..<N: join(how, a.data[i], b.data[i])

proc join[H; T; N: static[int]; G](
  how: typedesc[H];
  a: var TaggedMatrix[T, N, G];
  b: TaggedMatrix[T, N, G]
) {.untyped, acceleratorInline.} =
  for i in 0..<N:
    for j in 0..<N: join(how, a.data[i][j], b.data[i][j])

proc join[H; T: tuple](
  how: typedesc[H];
  a: var T;
  b: T
) {.untyped, acceleratorInline.} =
  for x, y in fields(a, b): join(how, x, y)

template joinSite(how, a, x: untyped) {.untyped.} = join(how, a[], x)

template joinShares(how, a, b: untyped) {.untyped.} = join(how, a[], b[])

# On the host

func tilesOf(words, lanes: int): int =
  ## The tiles that some sites make, where each is of so many lanes
  let most = max(1, TileSites div lanes)
  min((words + most - 1) div most, MostTiles)

proc addSlots[H, W, S](
  how: typedesc[H];
  lanes: int,
  span: int;
  slots: ptr W;
  sum: ptr S
) {.untyped.} =
  ## Join what is in the places of a tile.
  const Number = sizeof(float64)
  let
    values = cast[ptr UncheckedArray[W]](slots)
    count = sizeof(S) div Number
    numbers = cast[pointer](slots)
  var half = span div 2

  while half > 0:
    for i in 0..<half:
      let value = values[half + i]
      join(how, values[i], value)
    half = half div 2

  # What a word has differs from what the loop returns only in the lanes of
  # every number.
  start(how, sum[])
  for lane in 0..<lanes:
    var x = default(S)
    for c in 0..<count:
      copyMem(
        offsetPointer(addr x, c*Number),
        offsetPointer(numbers, (c*lanes + lane)*Number), Number
      )
    join(how, sum[], x)

func placesFor(lanes: int): int =
  ## The words that a tile of the host has sums in
  max(1, Places div lanes)

proc captured(r: ptr TileRun): pointer = r.env

proc openTile(r: ptr TileRun; lanes, tile: int; first, past: var int) =
  ## The words of a tile
  let
    most = max(1, TileSites div lanes)
    blocks = (r.words + most - 1) div most
  first = tile*blocks div r.tiles*most
  past = min(r.words, (tile + 1)*blocks div r.tiles*most)

proc closeTile[H, W, S](
  r: ptr TileRun;
  how: typedesc[H];
  lanes: int,
  tile: int,
  span: int;
  slots: ptr W;
  sum: typedesc[S]
) {.untyped.} =
  let results = cast[ptr UncheckedArray[S]](r.results)
  addSlots(how, lanes, span, slots, addr results[tile])

template tileBody(C, W, S, kernel, how, lanes: untyped): RangeBody {.untyped.} =
  ## A procedure that reduces tiles of what the kernel returns
  block:
    proc reduceTiles(r: ptr TileRun; first, past: int) {.cdecl.} =
      let
        env = cast[ptr C](captured(r))
        span = placesFor(lanes)
      var slots {.noinit, align: 64.}: Slots[W]
      for tile in first..<past:
        var
          word = 0
          stop = 0
        openTile(r, lanes, tile, word, stop)
        for i in 0..<span: start(how, slots[i])
        while word < stop:
          let some = min(span, stop - word)
          for i in 0..<some: kernel(env, word + i, addr slots[i])
          word += some
        closeTile(r, how, lanes, tile, span, addr slots[0], S)
    cast[RangeBody](reduceTiles)

# Everywhere

proc resultSpace(ctx: Context; bytes: int): Scratch =
  newScratch(if active(ctx).onDevice: 0 else: bytes, false)

proc resultsIn(ctx: Context; space: Scratch; bytes: int): pointer =
  ## Where tiles leave what they return. A device writes to the host.
  cast[pointer](
    if active(ctx).onDevice: answerSpace(bytes) else: space.data
  )

proc launchTiles(
  ctx: Context;
  name: cstring;
  env: pointer;
  words: int,
  tiles: int;
  results: pointer,
  start: pointer;
  body: RangeBody
) =
  if words == 0: return
  let scope = active(ctx)
  if scope.onDevice:
    launchReduction(
      mainStream(), name, env, words, tiles, cast[Address](results), start
    )
    started(scope.work)
    if progressing(): progressTransfers()
  else:
    var run = TileRun(env: env, results: results, words: words, tiles: tiles)
    computeWithProgress(tiles, addr run, body, 2)

func wholeNumbers[T](x: T): int {.untyped.} = 0
func wholeNumbers[T: SomeInteger](x: T): int = 1

func wholeNumbers[T: tuple](x: T): int {.untyped.} =
  result = 0
  for a, b in fields(x, x): result += wholeNumbers(a)

func reductionOf[H](how: typedesc[H]): Reduction {.untyped.} =
  when H is ReduceMin: Least
  elif H is ReduceMax: Greatest
  else: Sum

proc joinRanks[T](how: Reduction; x: var T) {.untyped.}

proc joinParts[T](how: Reduction; x: var T) {.untyped.} = discard

proc joinParts[T: tuple](how: Reduction; x: var T) {.untyped.} =
  for a, b in fields(x, x): joinRanks(how, a)

proc joinRanks[T](how: Reduction; x: var T) {.untyped.} =
  let
    count = sizeof(T) div sizeof(float64)
    whole = wholeNumbers(x)
  if whole == 0: globalReduce(cast[ptr float64](addr x), count, how)
  elif whole == count: globalReduce(cast[ptr int](addr x), count, how)
  else: joinParts(how, x)

proc finishTiles[H, S](
  ctx: Context;
  how: typedesc[H];
  results: pointer;
  tiles: int;
  sum: var S
) {.untyped.} =
  let
    scope = active(ctx)
    values = cast[ptr UncheckedArray[S]](results)

  if scope.onDevice:
    if progressing(): waitWithProgress(scope.work)
    else: finish(mainStream())
  start(how, sum)
  for tile in 0..<tiles: join(how, sum, values[tile])
  joinRanks(reductionOf(how), sum)

template launchLoop(
  ctx: untyped,
  name: untyped,
  env: untyped,
  count: untyped,
  body: untyped,
  how: untyped,
  lanes: untyped,
  share: untyped,
  sum: untyped
) {.untyped.} =
  block:
    let
      tiles = tilesOf(count, lanes)
      space = resultSpace(ctx, tiles*sizeof(sum))
      results = resultsIn(ctx, space, tiles*sizeof(sum))
    var begin = started(how, typeof(share))
    launchTiles(
      ctx, name, addr env, count, tiles, results, addr begin,
      tileBody(
        typeof(env), typeof(share), typeof(sum), body, how, lanes
      )
    )
    finishTiles(ctx, how, results, tiles, sum)

template launchStencilLoop(
  ctx: untyped,
  name: untyped,
  env: untyped,
  count: untyped,
  plan: untyped,
  body: untyped,
  bindBoundary: untyped,
  how: untyped,
  lanes: untyped,
  share: untyped,
  sum: untyped
) {.untyped.} =
  block:
    let
      inside = tilesOf(plan.interior, lanes)
      tiles = inside + tilesOf(count - plan.interior, lanes)
      run = tileBody(
        typeof(env), typeof(share), typeof(sum), body, how, lanes
      )
      space = resultSpace(ctx, tiles*sizeof(sum))
      results = resultsIn(ctx, space, tiles*sizeof(sum))
    var begin = started(how, typeof(share))
    launchTiles(
      ctx, name, addr env, plan.interior, inside, results, addr begin, run
    )
    if plan.interior < count:
      finishBoundary(plan)
      bindBoundary
      env.order = boundaryOrder(plan)
      launchTiles(
        ctx, name, addr env, count - plan.interior, tiles - inside,
        offsetPointer(results, inside*sizeof(sum)), addr begin, run
      )
    finishTiles(ctx, how, results, tiles, sum)
