#[
file: src/qremix/field/partialsums.nim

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

## Sums over the sites of a rank. Sites next to each other form a group, and
## each group has 256 partial sums, which are combined in an order that does
## not depend on threads. The host and a device get the same result.
##
## Groups follow each other in memory, as the shares of threads do in loops
## over sites. A thread of the host finds much of its groups in its cache.

import qremix/backend/device
import qremix/backend/kernels
import qremix/backend/memory
import qremix/comms/packets
import qremix/field/private/lanes
import qremix/layout/geometry

const
  BlockSites = 256
  MostBlocks = 256
  Folded = 16 ## Numbers to add at a time in the end
  Batch = 16 ## The most components that the host adds at once
  Together = if Folded mod RemixLanes == 0: RemixLanes else: 1

type
  Summation = object
    values: Address ## 64-bit numbers, the components of sites
    members: Address ## Where the sites of every plane start, then the sites
    partials: Address
    components, sites, planes, blocks: int
    packed: bool

  Folding = object
    partials, sums: Address

func sitesOf(s: ptr Summation; tile: int; first, past: var int) {.inline.} =
  ## Part of a plane, in whole blocks
  var
    start = 0
    stop = s.sites
  if s.members != nil:
    let
      plane = tile div s.blocks
      starts = cast[ptr UncheckedArray[int32]](s.members)
    start = int(starts[plane])
    stop = int(starts[plane + 1])
  let
    all = (stop - start + BlockSites - 1) div BlockSites
    part = tile mod s.blocks
  first = start + part*all div s.blocks*BlockSites
  past = min(stop, start + (part + 1)*all div s.blocks*BlockSites)

func numberAt(s: ptr Summation; member, component: int): int {.inline.} =
  ## Where a site's component is among the values
  let site =
    if s.members == nil: member
    else:
      let members = cast[ptr UncheckedArray[int32]](s.members)
      int(members[s.planes + 1 + member])
  if s.packed:
    (site div RemixLanes*s.components + component)*RemixLanes +
      site mod RemixLanes
  else: site*s.components + component

# A group has one component, the fastest, of a tile. That is a part of one
# plane, of up to `blocks`. Every partial sum takes one site of each block of
# 256, as far as there are sites.

func partialSum[T](s: ptr Summation; group, n: int): T {.untyped.} =
  let
    component = group mod s.components
    tile = group div s.components
  var
    first = 0
    past = 0
  sitesOf(s, tile, first, past)
  result = default(T)
  var i = first + n
  while i < past:
    result += cast[ptr UncheckedArray[T]](s.values)[numberAt(s, i, component)]
    i += BlockSites

proc startSum[T](s: ptr Summation; i: int) {.untyped.} =
  cast[ptr UncheckedArray[T]](s.partials)[i] =
    partialSum[T](s, i div BlockSites, i mod BlockSites)

func foldAll[T](partials: ptr T): T {.untyped.} =
  ## Two folds of the partial sums of a group
  let values = cast[ptr UncheckedArray[T]](partials)
  result = default(T)
  for n in 0..<Folded:
    var total = default(T)
    for m in 0..<BlockSites div Folded: total += values[m*Folded + n]
    result += total

proc fold[T](f: ptr Folding; group: int) {.untyped.} =
  let values = cast[ptr UncheckedArray[T]](f.partials)
  cast[ptr UncheckedArray[T]](f.sums)[group] =
    foldAll[T](addr values[group*BlockSites])

# The host adds several components of a tile at once, as they are next to each
# other. Its sums over blocks have the order of a packed field.

func batches(s: ptr Summation): int {.inline.} =
  (s.components + Batch - 1) div Batch

proc addWord[T](sums, values: ptr T) {.untyped, inline.} =
  when fillsRegisters(Together): addLanes(Together, sums, sums, values)
  else:
    let
      z = cast[ptr UncheckedArray[T]](sums)
      x = cast[ptr UncheckedArray[T]](values)
    for lane in 0..<Together: z[lane] += x[lane]

proc sumGroup[T](s: ptr Summation; group: int) {.untyped.} =
  ## What the kernels do together, for the host
  let
    tile = group div batches(s)
    component = group mod batches(s)*Batch
    count = min(Batch, s.components - component)
    values = cast[ptr UncheckedArray[T]](s.values)
  var
    first = 0
    past = 0
    sums {.noinit.}: array[BlockSites*Batch, T]
  sitesOf(s, tile, first, past)

  # The first fold of a single block is its sites' sum. Either span is a power
  # of two.
  let span = if past - first > BlockSites: BlockSites else: Folded
  fillBytes(addr sums, 0, span*count*sizeof(T))

  if s.members == nil and s.packed and Together == RemixLanes and
      (past - first) mod Together == 0:
    # Consecutive sites of a packed field fill whole words.
    for word in 0..<(past - first) div Together:
      let
        to = (word*Together and (span - 1))*count
        at = (first div Together + word)*s.components + component
      for c in 0..<count:
        addWord[T](addr sums[to + c*Together], addr values[(at + c)*Together])
  else:
    let step = if s.packed: RemixLanes else: 1
    var k = 0
    # Together sites at a time, from a k that is a multiple of Together, whose
    # sums are next to each other: a word of them for each component. Each
    # sum gets the same sites in the same order as one at a time, below.
    when Together > 1:
      while k + Together <= past - first:
        let to = (k and (span - 1))*count
        var at {.noinit.}: array[Together, int]
        for j in 0..<Together: at[j] = numberAt(s, first + k + j, component)
        for c in 0..<count:
          for j in 0..<Together:
            sums[to + c*Together + j] += values[at[j] + c*step]
        k += Together
    while k < past - first:
      let
        n = k and (span - 1)
        to = n div Together*Together*count + n mod Together
        at = numberAt(s, first + k, component)
      for c in 0..<count: sums[to + c*Together] += values[at + c*step]
      inc k

  # As in the kernels, two folds
  for word in Folded div Together..<span div Together:
    for c in 0..<count:
      addWord[T](
        addr sums[(word*Together mod Folded*count) + c*Together],
        addr sums[(word*count + c)*Together]
      )
  for c in 0..<count:
    var total = default(T)
    for n in 0..<Folded:
      total += sums[(n div Together*count + c)*Together + n mod Together]
    cast[ptr UncheckedArray[T]](s.partials)[
      tile*s.components + component + c] = total

proc startSumReal(
  s: ptr Summation;
  i: int
) {.exportc: "remix_device_start_sum_real", cdecl.} = startSum[float64](s, i)

proc startSumWhole(
  s: ptr Summation;
  i: int
) {.exportc: "remix_device_start_sum_whole", cdecl.} = startSum[uint64](s, i)

proc foldReal(
  f: ptr Folding;
  i: int
) {.exportc: "remix_device_fold_real", cdecl.} = fold[float64](f, i)

proc foldWhole(
  f: ptr Folding;
  i: int
) {.exportc: "remix_device_fold_whole", cdecl.} = fold[uint64](f, i)

proc sumGroupReal(s: ptr Summation; i: int) = sumGroup[float64](s, i)
proc sumGroupWhole(s: ptr Summation; i: int) = sumGroup[uint64](s, i)

proc sumOnDevice(s: var Summation; groups: int; whole: bool): Address =
  ## The groups' sums, on the host
  const Number = sizeof(float64)
  let
    stream = mainStream()
    a = newScratch(groups*BlockSites*Number, true)
    start: cstring =
      if whole: "remix_device_start_sum_whole"
      else: "remix_device_start_sum_real"
    folds: cstring =
      if whole: "remix_device_fold_whole" else: "remix_device_fold_real"

  # The partial sums, and then their folds into memory of the host
  s.partials = a.data
  launchKernel(stream, start, addr s, groups*BlockSites)
  var f = Folding(partials: a.data, sums: answerSpace(groups*Number))
  launchKernel(stream, folds, addr f, groups)

  if progressing():
    let work = Work()
    started(work, stream)
    waitWithProgress(work)
  else: finish(stream)
  f.sums

proc total[T](s: Summation; sums: Address; output: pointer) {.untyped.} =
  let
    groups = cast[ptr UncheckedArray[T]](sums)
    totals = cast[ptr UncheckedArray[T]](output)
  for plane in 0..<s.planes:
    for c in 0..<s.components:
      var total = default(T)
      for b in 0..<s.blocks:
        total += groups[(plane*s.blocks + b)*s.components + c]
      totals[plane*s.components + c] = total

proc sumSites*(
  values: SitePlaces;
  sites: int,
  components: int;
  whole: bool,
  onDevice: bool;
  output: pointer;
  planes = 1;
  largest = 0;
  members: Address = nil
) =
  ## Add corresponding components of sites, which are whole numbers or reals.
  ## With planes, `members` has the sites of each one as 32-bit integers,
  ## and `largest` is the most sites in a plane.
  let most = if members == nil: sites else: largest
  var s = Summation(
    values: values.data, members: members, partials: nil,
    components: components, sites: sites, planes: planes,
    blocks: min((most + BlockSites - 1) div BlockSites,
                max(1, MostBlocks div planes)),
    packed: values.packed
  )
  s.blocks = max(1, s.blocks)
  let
    groups = planes*components*s.blocks
    space = newScratch(if onDevice: 0 else: groups*sizeof(float64), false)
  var sums = space.data

  # Sum each group, and then the groups of each plane.
  if onDevice: sums = sumOnDevice(s, groups, whole)
  else:
    s.partials = sums
    let body =
      if whole: rangeOf(Summation, sumGroupWhole)
      else: rangeOf(Summation, sumGroupReal)
    computeWithProgress(planes*s.blocks*batches(addr s), addr s, body, 2)
  if whole: total[uint64](s, sums, output)
  else: total[float64](s, sums, output)
