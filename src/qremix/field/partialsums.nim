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

## Sums over the sites of a rank. Sites are divided into blocks of 256 and
## each block into 256 partial sums, which are combined in an order that does
## not depend on threads. The host and a device get the same result.

import qremix/backend/device
import qremix/backend/kernels
import qremix/backend/memory
import qremix/backend/sitemoves
import qremix/layout/geometry

const
  BlockSites = 256
  MostBlocks = 256
  Folded = 16 ## Numbers to add at a time in the end
  FewGroups = 64 ## Faster to copy from a device than to add up there

type
  Summation = object
    values: Address ## 64-bit numbers, the components of sites
    members: Address ## Where the sites of every plane start, then the sites
    partials: Address
    components, sites, planes, blocks: int
    packed: bool

  Folding = object
    partials, sums: Address

func sitesOf(
  s: ptr Summation;
  plane: int;
  first, past: var int
) {.inline.} =
  if s.members == nil:
    first = 0
    past = s.sites
  else:
    let starts = cast[ptr UncheckedArray[int32]](s.members)
    first = int(starts[plane])
    past = int(starts[plane + 1])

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

# A group is a block of one plane for one component, the fastest. Every
# partial sum takes one site of each block, as far as there are sites.

func partialSum[T](s: ptr Summation; group, n: int): T {.untyped.} =
  let
    component = group mod s.components
    tile = group div s.components
  var
    first = 0
    past = 0
  sitesOf(s, tile div s.blocks, first, past)
  result = default(T)
  var i = first + tile mod s.blocks*BlockSites + n
  while i < past:
    result += cast[ptr UncheckedArray[T]](s.values)[numberAt(s, i, component)]
    i += s.blocks*BlockSites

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

proc sumGroup[T](s: ptr Summation; group: int) {.untyped.} =
  ## What the kernels do together, for the host
  let
    component = group mod s.components
    tile = group div s.components
    values = cast[ptr UncheckedArray[T]](s.values)
  var
    first = 0
    past = 0
    work = default(array[BlockSites, T])
  sitesOf(s, tile div s.blocks, first, past)
  first += tile mod s.blocks*BlockSites
  while first < past:
    let n = min(BlockSites, past - first)
    if s.members == nil and s.packed and n == BlockSites and
        BlockSites mod RemixLanes == 0:
      # Consecutive sites of a packed field fill whole words.
      var at = (first div RemixLanes*s.components + component)*RemixLanes
      var k = 0
      while k < BlockSites:
        for lane in 0..<RemixLanes: work[k + lane] += values[at + lane]
        k += RemixLanes
        at += s.components*RemixLanes
    else:
      for k in 0..<n: work[k] += values[numberAt(s, first + k, component)]
    first += s.blocks*BlockSites

  cast[ptr UncheckedArray[T]](s.partials)[group] = foldAll[T](addr work[0])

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

proc sumOnDevice(s: var Summation; groups: int; whole: bool; sums: Address) =
  const Number = sizeof(float64)
  let
    stream = mainStream()
    a = newScratch(groups*BlockSites*Number, true)
    start: cstring =
      if whole: "remix_device_start_sum_whole"
      else: "remix_device_start_sum_real"
    folds: cstring =
      if whole: "remix_device_fold_whole" else: "remix_device_fold_real"
  s.partials = a.data
  launchKernel(stream, start, addr s, groups*BlockSites)
  if groups <= FewGroups:
    let partials = newScratch(groups*BlockSites*Number, false)
    copyBytes(partials.data, a.data, groups*BlockSites*Number)
    var f = Folding(partials: partials.data, sums: sums)
    for g in 0..<groups:
      if whole: foldWhole(addr f, g) else: foldReal(addr f, g)
  else:
    let totals = newScratch(groups*Number, true)
    var f = Folding(partials: a.data, sums: totals.data)
    launchKernel(stream, folds, addr f, groups)
    copyBytes(sums, totals.data, groups*Number)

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
  sites, components: int;
  whole, onDevice: bool;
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
    sums = newScratch(groups*sizeof(float64), false)
  if onDevice: sumOnDevice(s, groups, whole, sums.data)
  else:
    s.partials = sums.data
    let body =
      if whole: rangeOf(Summation, sumGroupWhole)
      else: rangeOf(Summation, sumGroupReal)
    shareRange(groups, addr s, body, 2)
  if whole: total[uint64](s, sums.data, output)
  else: total[float64](s, sums.data, output)
